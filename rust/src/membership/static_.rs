//! Membership from a fixed list (mirrors `torchsched/membership/static.py`).

use crate::interfaces::{Component, Ctx, MembershipRole, NodeSet};
use crate::types::events::{Action, Event, EventKind};
use crate::types::ids::NodeId;
use crate::types::Member;
use crate::util::{ord_map, ord_set, OrdMap};

/// A fixed neighborhood that never changes.
///
/// `members` lists every node of the cluster (default: the neighbors). They
/// all count as alive forever, at boot 0, since nothing is learned about
/// them. `links` are fixed contacts in other neighborhoods.
pub struct StaticMembership {
    members: NodeSet,
    neighbors: NodeSet,
    links: NodeSet,
    view: OrdMap<NodeId, Member>,
}

impl StaticMembership {
    /// A neighborhood of `neighbors`; every member is a neighbor, no links.
    pub fn new(neighbors: impl IntoIterator<Item = NodeId>) -> StaticMembership {
        let mut n = ord_set();
        n.extend(neighbors);
        StaticMembership::build(n.clone(), n, ord_set())
    }

    /// Full form: `members` is every node of the cluster (those counted as
    /// live; `None` means the neighbors), `links` are contacts outside the
    /// neighborhood.
    pub fn with(
        neighbors: impl IntoIterator<Item = NodeId>,
        members: Option<impl IntoIterator<Item = NodeId>>,
        links: impl IntoIterator<Item = NodeId>,
    ) -> StaticMembership {
        let mut n = ord_set();
        n.extend(neighbors);
        let m = match members {
            Some(m) => {
                let mut s = ord_set();
                s.extend(m);
                s
            }
            None => n.clone(),
        };
        let mut l = ord_set();
        l.extend(links);
        StaticMembership::build(m, n, l)
    }

    fn build(members: NodeSet, neighbors: NodeSet, links: NodeSet) -> StaticMembership {
        let mut sorted: Vec<NodeId> = members.iter().copied().collect();
        sorted.sort_by_key(|n| n.name());
        let mut view = ord_map();
        for id in sorted {
            view.insert(id, Member::new(id, 0));
        }
        StaticMembership { members, neighbors, links, view }
    }
}

impl Component for StaticMembership {
    fn accepts(&self) -> &'static [EventKind] {
        &[]
    }
    fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
}

impl MembershipRole for StaticMembership {
    fn view_len(&self) -> usize {
        self.view.len()
    }
    fn member(&self, id: NodeId) -> Option<&Member> {
        self.view.get(&id)
    }
    fn view_version(&self) -> u64 {
        0
    }
    fn live(&self) -> &NodeSet {
        &self.members
    }
    fn neighbors(&self) -> &NodeSet {
        &self.neighbors
    }
    fn links(&self) -> &NodeSet {
        &self.links
    }
    fn members(&self) -> Vec<&Member> {
        self.view.values().collect()
    }
    fn address_hints(&self) -> Vec<NodeId> {
        self.view.keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(s: &str) -> NodeId {
        NodeId::new(s)
    }

    #[test]
    fn neighbors_are_members_with_no_links() {
        let m = StaticMembership::new([id("a"), id("b")]);
        assert_eq!(m.links().len(), 0);
        assert_eq!(m.live(), m.neighbors());
        assert_eq!(m.view_len(), 2);
        assert_eq!(m.member(id("a")), Some(&Member::new(id("a"), 0)));
        assert_eq!(m.view_version(), 0);
    }

    #[test]
    fn members_and_links_are_separate() {
        let none: Option<[NodeId; 0]> = None;
        let m = StaticMembership::with([id("a")], none, [id("z")]);
        assert_eq!(m.live().len(), 1);
        assert!(m.links().contains(&id("z")));
        let m = StaticMembership::with([id("a")], Some([id("a"), id("b"), id("c")]), []);
        assert_eq!(m.live().len(), 3);
        assert_eq!(m.neighbors().len(), 1);
    }
}
