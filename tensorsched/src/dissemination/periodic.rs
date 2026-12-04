//! Periodic dissemination: every node pushes its own status to all neighbors.

use super::gossip::{GossipDissemination, Spread};
use crate::interfaces::{Component, Ctx, DisseminationRole};
use crate::types::events::{Action, Event, EventKind};
use crate::node::NodeInfo;

/// Navigator-style bounded staleness: every `interval` seconds, send this
/// node's own status, and nothing else, to every neighbor: on a full mesh,
/// the whole cluster or cell. Records are never relayed. The view, lookups
/// and capacity notices are those of [`GossipDissemination`], which this wraps.
pub struct PeriodicDissemination(GossipDissemination);

impl PeriodicDissemination {
    /// `interval` > 0 seconds between pushes; records older than
    /// `max_staleness` (>= 0) are ignored. Panics on invalid arguments.
    pub fn new(info: &NodeInfo, interval: f64, max_staleness: f64) -> Self {
        assert!(interval > 0.0, "interval must be positive");
        assert!(max_staleness >= 0.0, "max_staleness must be nonnegative");
        let spread = Spread::Periodic { interval, max_staleness };
        PeriodicDissemination(GossipDissemination::with_spread(info, spread))
    }
}

impl Component for PeriodicDissemination {
    fn accepts(&self) -> &'static [EventKind] {
        self.0.accepts()
    }
    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.0.handle(event, now, ctx, out)
    }
}

impl DisseminationRole for PeriodicDissemination {
    fn view_len(&self) -> usize {
        self.0.view_len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::gossip::KIND_TICK;
    use super::super::test_support::*;
    use super::*;
    use crate::types::events::TimerKey;
    use crate::types::ids::{NodeId, Tag};
    use crate::types::messages::{LookupRequest, Message, StatusPush};
    use crate::testkit::{info, StubMembership};
    use crate::types::Status;
    use std::sync::Arc;

    fn nid(s: &str) -> NodeId {
        NodeId::new(s)
    }

    struct Rig {
        info: NodeInfo,
        mem: StubMembership,
        worker: StubWorker,
        d: PeriodicDissemination,
    }
    impl Rig {
        fn new(neighbors: &[&str]) -> Rig {
            let mut inf = info(spec("a"));
            inf.incarnation = 1;
            let ns: Vec<NodeId> = neighbors.iter().map(|n| nid(n)).collect();
            Rig {
                d: PeriodicDissemination::new(&inf, 0.5, 3.0),
                mem: StubMembership::new(&ns, &ns),
                worker: StubWorker(Status {
                    spec: spec("a"),
                    free_gpus: vec![2],
                    incarnation: 1,
                    version: 1,
                    observed_at: 0.0,
                }),
                info: inf,
            }
        }
        fn send(&mut self, ev: Event, now: f64, worker: bool) -> Vec<Action> {
            let mut out = Vec::new();
            let w: Option<&dyn crate::interfaces::WorkerRole> = if worker { Some(&self.worker) } else { None };
            let ctx = self.info.ctx(Some(&self.mem), w);
            self.d.handle(&ev, now, &ctx, &mut out);
            out
        }
        fn recv(&mut self, from: &str, msg: impl Into<Message>, now: f64) -> Vec<Action> {
            self.send(Event::Received { sender: nid(from), msg: msg.into() }, now, true)
        }
    }

    fn pushes(a: &[Action]) -> Vec<(NodeId, Vec<Arc<Status>>)> {
        a.iter()
            .filter_map(|x| match x {
                Action::Send { to, msg: Message::StatusPush(p) } => Some((*to, p.statuses.clone())),
                _ => None,
            })
            .collect()
    }
    fn lookup(r: &mut Rig, now: f64) -> Vec<&'static str> {
        let out = r.recv("a", LookupRequest { lookup_id: Tag::new(nid("a"), 1) }, now);
        match &out[..] {
            [Action::Send { msg: Message::LookupReply(l), .. }] => {
                l.candidates.iter().map(|s| s.node_id().name()).collect()
            }
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn each_interval_pushes_only_own_status_to_every_neighbor() {
        let mut r = Rig::new(&["b", "c", "d"]);
        let out = r.send(Event::Boot, 0.0, true);
        assert!(matches!(out[0], Action::SetTimer { delay, .. } if delay == 0.5));
        let p = pushes(&out);
        let mut to: Vec<_> = p.iter().map(|x| x.0.name()).collect();
        to.sort();
        assert_eq!(to, ["b", "c", "d"]);
        r.recv("b", StatusPush { statuses: vec![record("b", 1, 2, 0.2, 1)] }, 0.2);
        let p = pushes(&r.send(Event::TimerFired(TimerKey::local(KIND_TICK)), 0.5, true));
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|x| x.1.len() == 1 && x.1[0].node_id() == nid("a")));
    }

    #[test]
    fn received_records_are_used_until_stale() {
        let mut r = Rig::new(&["b", "c", "d"]);
        r.send(Event::Boot, 0.0, true);
        r.recv("b", StatusPush { statuses: vec![record("b", 1, 2, 1.0, 1)] }, 1.0);
        r.recv("c", StatusPush { statuses: vec![record("c", 1, 2, 0.5, 1)] }, 1.0);
        let mut all = lookup(&mut r, 2.0);
        all.sort();
        assert_eq!(all, ["a", "b", "c"]);
        assert_eq!(lookup(&mut r, 3.75), ["a", "b"]);
    }

    #[test]
    fn nodes_without_a_worker_or_neighbors_only_rearm() {
        let mut r = Rig::new(&["b", "c", "d"]);
        assert_eq!(r.send(Event::Boot, 0.0, false).len(), 1);
        let mut r = Rig::new(&[]);
        assert_eq!(r.send(Event::Boot, 0.0, true).len(), 1);
    }
}
