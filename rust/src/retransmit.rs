//! Resend a message until it is acknowledged, a bounded number of times
//! (mirrors `torchsched/retransmit.py`).
//!
//! Tracks messages that need an acknowledgement, for one component. `send`
//! sends a message and arms a resend timer. The owning component routes
//! that timer to `timed_out` (use [`RtKey::from_timer`] on every
//! `TimerFired` to detect it), which sends the same message again, up to
//! `max_sends` sends in all, then gives up. Call `acknowledged` when the
//! reply arrives. Resending is only safe when the receiver handles
//! duplicates, e.g. by request id.

use crate::types::events::{Action, TimerKey};
use crate::types::ids::{JobId, NodeId, Tag};
use crate::types::messages::Message;
use crate::util::{ord_map, OrdMap};

/// Timer `kind`s at or above this value are retransmission timers; a
/// component must keep its own timer kinds below it.
pub const RESEND_KIND_BASE: u8 = 128;

/// What an outstanding message is tracked by: a component-chosen `kind`
/// (< 128, e.g. `KIND_RESERVE`) plus an id (`Tag`, `JobId` or raw integer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RtKey {
    pub kind: u8,
    pub a: u64,
    pub b: u64,
}

impl RtKey {
    pub fn new(kind: u8, a: u64, b: u64) -> RtKey {
        debug_assert!(kind < RESEND_KIND_BASE);
        RtKey { kind, a, b }
    }
    pub fn tag(kind: u8, tag: Tag) -> RtKey {
        RtKey::new(kind, tag.node.0 as u64, tag.n)
    }
    pub fn job(kind: u8, job: JobId) -> RtKey {
        RtKey::new(kind, job.0 as u64, 0)
    }
    fn timer(self) -> TimerKey {
        TimerKey::with2(RESEND_KIND_BASE + self.kind, self.a, self.b)
    }
    /// The key of a resend timer, or None for any other timer.
    pub fn from_timer(key: &TimerKey) -> Option<RtKey> {
        (key.kind >= RESEND_KIND_BASE)
            .then(|| RtKey { kind: key.kind - RESEND_KIND_BASE, a: key.a, b: key.b })
    }
}

#[derive(Clone, Debug)]
pub struct Outstanding {
    pub to: NodeId,
    pub msg: Message,
    pub sends: u32,
}

pub struct Retransmitter {
    pub timeout: f64,
    pub max_sends: u32,
    outstanding: OrdMap<RtKey, Outstanding>,
}

impl Retransmitter {
    pub fn new(timeout: f64, max_sends: u32) -> Retransmitter {
        assert!(timeout > 0.0, "timeout must be positive");
        assert!(max_sends >= 1, "max_sends must be at least 1");
        Retransmitter { timeout, max_sends, outstanding: ord_map() }
    }

    pub fn contains(&self, key: &RtKey) -> bool {
        self.outstanding.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.outstanding.len()
    }

    pub fn is_empty(&self) -> bool {
        self.outstanding.is_empty()
    }

    pub fn get(&self, key: &RtKey) -> Option<&Outstanding> {
        self.outstanding.get(key)
    }

    pub fn send(&mut self, key: RtKey, to: NodeId, msg: Message, out: &mut Vec<Action>) {
        out.push(Action::Send { to, msg: msg.clone() });
        out.push(Action::set_timer(key.timer(), self.timeout));
        self.outstanding.insert(key, Outstanding { to, msg, sends: 1 });
    }

    pub fn acknowledged(&mut self, key: &RtKey, out: &mut Vec<Action>) {
        if self.outstanding.shift_remove(key).is_some() {
            out.push(Action::cancel_timer(key.timer()));
        }
    }

    /// Give up at once on every message to a node in `nodes` (e.g. membership
    /// declared them dead). Pushes the timer cancellations and returns the
    /// abandoned entries.
    pub fn drop_to(&mut self, nodes: impl Fn(NodeId) -> bool, out: &mut Vec<Action>) -> Vec<(RtKey, Outstanding)> {
        let keys: Vec<RtKey> =
            self.outstanding.iter().filter(|(_, e)| nodes(e.to)).map(|(k, _)| *k).collect();
        keys.into_iter()
            .map(|k| {
                let e = self.outstanding.shift_remove(&k).unwrap();
                out.push(Action::cancel_timer(k.timer()));
                (k, e)
            })
            .collect()
    }

    /// Resend the message for `key`, or give up on it. After the last send
    /// returns the abandoned entry. Unknown keys do nothing.
    pub fn timed_out(&mut self, key: &RtKey, out: &mut Vec<Action>) -> Option<Outstanding> {
        let entry = self.outstanding.get_mut(key)?;
        if entry.sends >= self.max_sends {
            return self.outstanding.shift_remove(key);
        }
        entry.sends += 1;
        out.push(Action::Send { to: entry.to, msg: entry.msg.clone() });
        out.push(Action::set_timer(key.timer(), self.timeout));
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::messages::{FinishedAck, Message};

    fn msg() -> Message {
        FinishedAck { reservation_id: Tag::new(NodeId::new("a"), 1) }.into()
    }

    #[test]
    fn resends_then_gives_up() {
        let mut r = Retransmitter::new(1.0, 3);
        let key = RtKey::new(1, 5, 6);
        let to = NodeId::new("b");
        let mut out = Vec::new();
        r.send(key, to, msg(), &mut out);
        assert_eq!(out.len(), 2);
        assert!(r.contains(&key));
        for _ in 0..2 {
            out.clear();
            assert!(r.timed_out(&key, &mut out).is_none());
            assert_eq!(out.len(), 2);
        }
        out.clear();
        let abandoned = r.timed_out(&key, &mut out).expect("gives up after max_sends");
        assert_eq!(abandoned.to, to);
        assert!(out.is_empty());
        assert!(!r.contains(&key));
        assert!(r.timed_out(&key, &mut out).is_none());
    }

    #[test]
    fn ack_cancels_and_drop_to_abandons() {
        let mut r = Retransmitter::new(1.0, 3);
        let (k1, k2) = (RtKey::new(1, 1, 0), RtKey::new(1, 2, 0));
        let (b, c) = (NodeId::new("b"), NodeId::new("c"));
        let mut out = Vec::new();
        r.send(k1, b, msg(), &mut out);
        r.send(k2, c, msg(), &mut out);
        out.clear();
        r.acknowledged(&k1, &mut out);
        assert_eq!(out.len(), 1);
        out.clear();
        r.acknowledged(&k1, &mut out);
        assert!(out.is_empty());
        let dropped = r.drop_to(|n| n == c, &mut out);
        assert_eq!(dropped.len(), 1);
        assert_eq!(out.len(), 1);
        assert!(r.is_empty());
    }

    #[test]
    fn timer_roundtrip() {
        let key = RtKey::new(7, 11, 12);
        assert_eq!(RtKey::from_timer(&key.timer()), Some(key));
        assert_eq!(RtKey::from_timer(&TimerKey::local(3)), None);
    }
}
