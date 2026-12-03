//! Pure decision functions that components call: no I/O, no clock, no state
//! beyond what a policy owns (a seeded RNG, say), so each can be unit-tested alone.

use std::sync::Arc;

use super::component::NodeSet;
use crate::types::ids::NodeId;
use crate::types::{Assignment, Job, Status};

/// Decide which pending jobs to try on which GPU groups. Assignments are
/// tried in order and must not commit more than a group's free GPUs.
pub trait PlacementPolicy {
    fn name(&self) -> &'static str;
    fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], now: f64) -> Vec<Assignment>;
    /// How many times `plan` examined a candidate since the last call, for the
    /// simulator's cost of planning. A policy that does not count costs nothing.
    fn take_checks(&mut self) -> u64 {
        0
    }
}

/// Choose the next scheduler for a job this node cannot place. `visited`
/// ends with this node. `None` ends the lap.
pub trait ForwardingPolicy {
    fn name(&self) -> &'static str;
    fn next_hop(
        &mut self,
        job: &Job,
        visited: &[NodeId],
        neighbors: &NodeSet,
        live: &NodeSet,
        links: &NodeSet,
    ) -> Option<NodeId>;
    /// Seconds a node keeps a job it cannot place before forwarding it.
    fn hold(&mut self, _job: &Job) -> f64 {
        0.0
    }
}

/// Choose a node's neighbors from the live member set. Every node applies
/// the same policy to its own view; under churn change as few links as possible.
pub trait TopologyPolicy {
    fn name(&self) -> &'static str;
    fn neighbors(&self, node_id: NodeId, live: &NodeSet) -> NodeSet;
}
