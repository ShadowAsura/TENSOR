//! Interned identifiers.
//!
//! Node ids, job ids and GPU type names are interned strings: `Copy`,
//! 4 bytes, compared and hashed as integers. The string is only needed for
//! output and for hashing by name (`NodeId::hash()` is stable per name).
//!
//! Ids a component generates at run time (reservations, requests,
//! handoffs, probes) are [`Tag`]s: `(creating node, counter)`. No string
//! formatting on hot paths.

use serde::{Serialize, Serializer};
use std::fmt;
use std::sync::RwLock;

use crate::util::{hash_str, FxMap};

struct Interner {
    names: Vec<&'static str>,
    hashes: Vec<u64>,
    index: FxMap<&'static str, u32>,
}

static INTERNER: RwLock<Option<Interner>> = RwLock::new(None);

fn intern(s: &str) -> u32 {
    if let Some(i) = INTERNER.read().unwrap().as_ref() {
        if let Some(&id) = i.index.get(s) {
            return id;
        }
    }
    let mut guard = INTERNER.write().unwrap();
    let i = guard.get_or_insert_with(|| Interner {
        names: Vec::new(),
        hashes: Vec::new(),
        index: FxMap::default(),
    });
    if let Some(&id) = i.index.get(s) {
        return id;
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    let id = i.names.len() as u32;
    i.names.push(leaked);
    i.hashes.push(hash_str(leaked));
    i.index.insert(leaked, id);
    id
}

fn name_of(id: u32) -> &'static str {
    INTERNER.read().unwrap().as_ref().unwrap().names[id as usize]
}

fn hash_of(id: u32) -> u64 {
    INTERNER.read().unwrap().as_ref().unwrap().hashes[id as usize]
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
        s.collect_str(&format_args!("{}#{}", self.node, self.n))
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
