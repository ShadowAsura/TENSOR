//! The component interface and the four roles a node is built from
//! (mirrors `torchsched/interfaces/`).
//!
//! Every component is a sans-I/O state machine: `handle` gets an event and
//! the current time and pushes the actions it wants onto `out`. A component
//! may *read* other components of its node through [`Ctx`], but may only
//! *change* them by sending a message (to its own node, if need be).

use std::sync::Arc;

use crate::events::{Action, Event, EventKind};
use crate::ids::{GroupIndex, JobId, NodeId};
use crate::types::{Assignment, Job, Member, NodeSpec, Status};
use crate::util::OrdSet;

/// A node-set returned by membership: deterministic insertion order.
pub type NodeSet = OrdSet<NodeId>;

pub trait Component {
    /// Event kinds `Node` routes here. Every component also receives `Boot`
    /// and `Leave`, and `TimerFired` for timers it armed.
    fn accepts(&self) -> &'static [EventKind];
    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>);
}

/// Owns this node's GPU groups: reservations, leases, executions.
pub trait WorkerRole: Component {
    fn status(&self, now: f64) -> Arc<Status>;
}

/// Tracks which nodes are members and this node's neighborhood.
pub trait MembershipRole: Component {
    /// Number of records held (including dead and departed nodes).
    fn view_len(&self) -> usize;
    fn member(&self, id: NodeId) -> Option<&Member>;
    /// Increases whenever the view changes.
    fn view_version(&self) -> u64;
    /// Members that are alive or suspected, this node included.
    fn live(&self) -> &NodeSet;
    /// The nodes this one shares state with. Failure detection, status
    /// dissemination and sampling work over these.
    fn neighbors(&self) -> &NodeSet;
    /// Contacts outside the neighborhood, used only for forwarding jobs.
    /// Empty when the cluster is a single neighborhood.
    fn links(&self) -> &NodeSet;
    /// Records in the join directory (nodes of other cells), if any.
    fn directory_len(&self) -> usize {
        0
    }
    /// Every record held, in insertion order (including dead and departed nodes).
    fn members(&self) -> Vec<&Member> {
        Vec::new()
    }
    /// The address a contact outside the view advertised, if any.
    fn link_address(&self, _id: NodeId) -> Option<&str> {
        None
    }
    /// Nodes besides the links whose addresses this node needs to be given
    /// up front (a runtime's `needed_addresses`): static members,
    /// introducers and entry points, or the coordinator.
    fn address_hints(&self) -> Vec<NodeId> {
        Vec::new()
    }
}

/// Keeps a view of peers' state and answers `LookupRequest`.
pub trait DisseminationRole: Component {
    /// Number of peer status records held (0 if no standing view).
    fn view_len(&self) -> usize {
        0
    }
}

/// Owns submitted jobs: queues, places, forwards, retries, and reports.
pub trait SchedulerRole: Component {
    /// Jobs this scheduler is responsible for and has not finished.
    fn owned_jobs(&self) -> Vec<JobId>;
}

/// Read-only facts and queries available while a component handles an
/// event. `membership` is `None` while membership itself is handling,
/// `worker` is `None` while the worker is (or the node has none).
pub struct Ctx<'a> {
    pub spec: &'a NodeSpec,
    pub incarnation: u64,
    pub seed: u64,
    pub address: Option<&'a str>,
    pub membership: Option<&'a dyn MembershipRole>,
    pub worker: Option<&'a dyn WorkerRole>,
}

impl<'a> Ctx<'a> {
    pub fn node_id(&self) -> NodeId {
        self.spec.node_id
    }
    fn m(&self) -> &'a dyn MembershipRole {
        self.membership.expect("membership is not readable from membership itself")
    }
    pub fn neighbors(&self) -> &'a NodeSet {
        self.m().neighbors()
    }
    pub fn links(&self) -> &'a NodeSet {
        self.m().links()
    }
    pub fn live(&self) -> &'a NodeSet {
        self.m().live()
    }
    /// This node's own worker status, or None for a scheduler-only node.
    pub fn local_status(&self, now: f64) -> Option<Arc<Status>> {
        self.worker.map(|w| w.status(now))
    }
}

// ---- Pure decision policies (no I/O, no clock) ---------------------------

/// Decide which pending jobs to try on which GPU groups. Assignments are
/// tried in order and must not commit more than a group's free GPUs.
pub trait PlacementPolicy {
    fn name(&self) -> &'static str;
    fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], now: f64) -> Vec<Assignment>;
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

pub type GroupChoice = GroupIndex;
