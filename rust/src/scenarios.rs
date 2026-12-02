//! Fault scenarios (mirrors `torchsched/scenarios.py`).
//!
//! FOUNDATION: only the types `Simulator` needs are here. The scenario
//! agent adds `Scenario`, JSON loading, random-crash resolution and
//! `impl Simulator { pub fn apply(..) }`.

use crate::ids::NodeId;
use crate::util::{FxSet, Rng};

/// Drop network messages sent during `[start, end)` (`end` None: forever)
/// with `probability`. `None` filters match everything.
#[derive(Clone, Debug)]
pub struct MessageLoss {
    pub start: f64,
    pub end: Option<f64>,
    pub probability: f64,
    pub kinds: Option<FxSet<&'static str>>,
    pub senders: Option<FxSet<NodeId>>,
    pub receivers: Option<FxSet<NodeId>>,
}

impl MessageLoss {
    pub fn matches(&self, time: f64, sender: NodeId, receiver: NodeId, kind: &str) -> bool {
        self.start <= time
            && self.end.map_or(true, |e| time < e)
            && self.kinds.as_ref().map_or(true, |k| k.contains(kind))
            && self.senders.as_ref().map_or(true, |s| s.contains(&sender))
            && self.receivers.as_ref().map_or(true, |r| r.contains(&receiver))
    }
}

/// From `at` until `heal_at` (or for good), messages between `nodes` and
/// every other node are lost, in both directions.
#[derive(Clone, Debug)]
pub struct Partition {
    pub nodes: FxSet<NodeId>,
    pub at: f64,
    pub heal_at: Option<f64>,
}

impl Partition {
    pub fn active(&self, time: f64) -> bool {
        self.at <= time && self.heal_at.map_or(true, |h| time < h)
    }
    pub fn cuts(&self, time: f64, sender: NodeId, receiver: NodeId) -> bool {
        self.active(time) && self.nodes.contains(&sender) != self.nodes.contains(&receiver)
    }
}

/// Whether a network message is lost: cut by a partition, or dropped by a
/// loss. Only losses with probability below 1 draw from `rng`.
pub fn is_dropped(
    losses: &[MessageLoss],
    partitions: &[Partition],
    rng: &mut Rng,
    time: f64,
    sender: NodeId,
    receiver: NodeId,
    kind: &str,
) -> bool {
    if partitions.iter().any(|p| p.cuts(time, sender, receiver)) {
        return true;
    }
    losses
        .iter()
        .any(|l| l.matches(time, sender, receiver, kind) && (l.probability >= 1.0 || rng.f64() < l.probability))
}
