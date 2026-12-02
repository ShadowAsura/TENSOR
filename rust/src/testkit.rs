//! Helpers for unit-testing one component in isolation.

use crate::interfaces::{Component, Ctx, MembershipRole, NodeSet};
use crate::types::events::{Action, Event, EventKind};
use crate::types::ids::NodeId;
use crate::node::NodeInfo;
use crate::types::{Member, NodeSpec};
use crate::util::ord_set;

/// A membership with fixed neighborhoods, for testing the components that
/// read membership through `Ctx`.
pub struct StubMembership {
    pub live: NodeSet,
    pub neighbors: NodeSet,
    pub links: NodeSet,
}

impl StubMembership {
    /// Everyone live; `neighbors` is the given subset; no links.
    pub fn new(live: &[NodeId], neighbors: &[NodeId]) -> StubMembership {
        let mut l = ord_set();
        l.extend(live.iter().copied());
        let mut n = ord_set();
        n.extend(neighbors.iter().copied());
        StubMembership { live: l, neighbors: n, links: ord_set() }
    }
}

impl Component for StubMembership {
    fn accepts(&self) -> &'static [EventKind] {
        &[]
    }
    fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
}

impl MembershipRole for StubMembership {
    fn view_len(&self) -> usize {
        self.live.len()
    }
    fn member(&self, _: NodeId) -> Option<&Member> {
        None
    }
    fn view_version(&self) -> u64 {
        0
    }
    fn live(&self) -> &NodeSet {
        &self.live
    }
    fn neighbors(&self) -> &NodeSet {
        &self.neighbors
    }
    fn links(&self) -> &NodeSet {
        &self.links
    }
}

pub fn info(spec: NodeSpec) -> NodeInfo {
    NodeInfo { spec, incarnation: 0, seed: 0, address: None }
}
