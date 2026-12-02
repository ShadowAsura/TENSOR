//! Interned identifiers.
//!
//! Node ids, job ids and GPU type names are interned strings: `Copy`,
//! 4 bytes, compared and hashed as integers. The string is only needed for
//! output and for hashing by name (`NodeId::hash()` is stable per name).
//!
//! Ids a component generates at run time (reservations, requests,
//! handoffs, probes) are [`Tag`]s: `(creating node, counter)`. No string
//! formatting on hot paths.

use serde::de::{Error as _, Unexpected};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;
use std::sync::RwLock;

use crate::util::{hash_str, FxMap};

struct Interner {
    names: Vec<&'static str>,
    hashes: Vec<u64>,
    index: FxMap<&'static str, u32>,
}

static INTERNER: RwLock<Option<Interner>> = RwLock::new(None);

thread_local! {
    /// A per-thread copy of the interner's entries, so lookups by id (hot)
    /// and repeat interning take no shared lock: with many simulation
    /// threads, a shared `RwLock` read is a cache-line ping-pong.
    static LOCAL: std::cell::RefCell<Local> = std::cell::RefCell::new(Local::default());
}

#[derive(Default)]
struct Local {
    names: Vec<&'static str>,
    hashes: Vec<u64>,
    index: FxMap<&'static str, u32>,
}

impl Local {
    fn sync(&mut self) {
        let guard = INTERNER.read().unwrap();
        let shared = guard.as_ref().unwrap();
        for id in self.names.len()..shared.names.len() {
            self.names.push(shared.names[id]);
            self.hashes.push(shared.hashes[id]);
            self.index.insert(shared.names[id], id as u32);
        }
    }
}

fn intern(s: &str) -> u32 {
    if let Some(id) = LOCAL.with(|l| l.borrow().index.get(s).copied()) {
        return id;
    }
    let id = {
        let mut guard = INTERNER.write().unwrap();
        let shared = guard.get_or_insert_with(|| Interner {
            names: Vec::new(),
            hashes: Vec::new(),
            index: FxMap::default(),
        });
        match shared.index.get(s) {
            Some(&id) => id,
            None => {
                let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
                let id = shared.names.len() as u32;
                shared.names.push(leaked);
                shared.hashes.push(hash_str(leaked));
                shared.index.insert(leaked, id);
                id
            }
        }
    };
    LOCAL.with(|l| l.borrow_mut().sync());
    id
}

fn name_of(id: u32) -> &'static str {
    LOCAL.with(|l| {
        if let Some(n) = l.borrow().names.get(id as usize) {
            return *n;
        }
        l.borrow_mut().sync();
        l.borrow().names[id as usize]
    })
}

fn hash_of(id: u32) -> u64 {
    LOCAL.with(|l| {
        if let Some(h) = l.borrow().hashes.get(id as usize) {
            return *h;
        }
        l.borrow_mut().sync();
        l.borrow().hashes[id as usize]
    })
}

macro_rules! sym {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(pub u32);
        impl $name {
            pub fn new(s: &str) -> Self { $name(intern(s)) }
            pub fn name(self) -> &'static str { name_of(self.0) }
            /// Stable hash of the name (independent of interning order).
            pub fn hash(self) -> u64 { hash_of(self.0) }
        }
        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.name()) }
        }
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.name()) }
        }
        impl From<&str> for $name {
            fn from(s: &str) -> Self { $name::new(s) }
        }
        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> { s.serialize_str(self.name()) }
        }
        /// Interns the string (a trusted cluster's ids live for the whole program).
        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
                Ok($name::new(&s))
            }
        }
    };
}

sym!(/** A node's identifier, e.g. "n3" or "coordinator". */ NodeId);
sym!(/** A job's identifier, e.g. "job-7". */ JobId);
sym!(/** A GPU type, e.g. "A100". */ GpuType);

/// A run-time generated identifier: the node that made it plus a counter
/// that node never reuses (within one incarnation; include the incarnation
/// in the counter if a restarted node must not collide, e.g.
/// `(incarnation << 40) | n`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tag {
    pub node: NodeId,
    pub n: u64,
}

impl Tag {
    pub fn new(node: NodeId, n: u64) -> Tag {
        Tag { node, n }
    }
}

impl fmt::Debug for Tag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.node, self.n)
    }
}

impl Serialize for Tag {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        // Components fold the incarnation into the counter's high bits
        // (`(incarnation << 40) | counter`); print them apart, like the
        // Python ids (`node:incarnation:kind-n`), so wire sizes stay realistic.
        s.collect_str(&format_args!("{}:{}:{}", self.node, self.n >> 40, self.n & Tag::COUNTER_MASK))
    }
}

impl Tag {
    /// Largest counter that fits below the incarnation bits.
    const COUNTER_MASK: u64 = (1u64 << 40) - 1;
}

impl<'de> Deserialize<'de> for Tag {
    /// Inverse of `Serialize`: `"{node}:{incarnation}:{counter}"`.
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Tag, D::Error> {
        let s = <std::borrow::Cow<'de, str>>::deserialize(d)?;
        let bad = || D::Error::invalid_value(Unexpected::Str(&s), &"a tag like \"node:1:7\"");
        let mut parts = s.rsplitn(3, ':');
        let counter: u64 = parts.next().and_then(|p| p.parse().ok()).ok_or_else(bad)?;
        let incarnation: u64 = parts.next().and_then(|p| p.parse().ok()).ok_or_else(bad)?;
        let node = parts.next().filter(|n| !n.is_empty()).ok_or_else(bad)?;
        if counter > Tag::COUNTER_MASK || incarnation >= (1 << 24) {
            return Err(bad());
        }
        Ok(Tag::new(NodeId::new(node), (incarnation << 40) | counter))
    }
}

pub type ReservationId = Tag;
pub type RequestId = Tag;
pub type HandoffId = Tag;
/// Position of a GPU group in `NodeSpec::gpus`.
pub type GroupIndex = usize;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interning() {
        let a = NodeId::new("n1");
        let b = NodeId::new("n1");
        let c = NodeId::new("n2");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.name(), "n1");
        assert_eq!(a.hash(), NodeId::new("n1").hash());
    }
}
