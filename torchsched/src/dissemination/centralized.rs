//! Centralized dissemination: every worker reports to one coordinator.

use std::sync::Arc;

use super::gained_capacity;
use crate::interfaces::{Component, Ctx, DisseminationRole};
use crate::topology::stable_hash;
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::NodeId;
use crate::types::messages::{CapacityAvailable, LookupReply, Message, MsgKind, ReportStatus, StatusPush};
use crate::types::Status;
use crate::util::{ord_map, OrdMap};

const KIND_ASK: u8 = 0;
/// Seconds the coordinator waits before asking for reports it never got.
const ASK_AFTER: f64 = 1.0;

/// Workers push their status to `coordinator` on boot and on every change.
///
/// The coordinator keeps the latest record per node and answers lookups with
/// all of those for live members, in a hashed order of node ids. Placement
/// takes the first node with room, so an order that follows how the cluster
/// was listed or started would favor whichever GPU type came first. Every
/// other node only forwards its own changes (and re-reports on
/// `ReportStatus`).
///
/// A worker whose first report is lost would otherwise stay unknown until its
/// GPUs changed, which without any job never happens. So while the
/// coordinator lacks a record of a live member, it sends that member
/// `ReportStatus` every `ASK_AFTER` seconds.
pub struct CentralizedDissemination {
    coordinator: NodeId,
    view: OrdMap<NodeId, Arc<Status>>,
    seed: u64,
    /// The nodes in `view`, in the order lookups list them.
    order: Vec<NodeId>,
}

impl CentralizedDissemination {
    /// `coordinator` is the node that holds the view (it may be this node);
    /// `seed` picks the order, as for [`crate::topology::ring_order`].
    pub fn new(coordinator: NodeId, seed: u64) -> Self {
        CentralizedDissemination { coordinator, view: ord_map(), seed, order: Vec::new() }
    }

    fn report(&mut self, status: Arc<Status>, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if ctx.node_id() == self.coordinator {
            self.store(std::slice::from_ref(&status), ctx, out);
        } else {
            out.push(Action::send(self.coordinator, StatusPush { statuses: vec![status] }));
        }
    }

    /// The live members, other than this node, that have never reported.
    fn unheard<'a>(&'a self, ctx: &Ctx<'a>) -> impl Iterator<Item = NodeId> + 'a {
        let me = ctx.node_id();
        ctx.live().iter().copied().filter(move |id| *id != me && !self.view.contains_key(id))
    }

    fn store(&mut self, statuses: &[Arc<Status>], ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let mut gained = false;
        for status in statuses {
            let id = status.node_id();
            let old = self.view.get(&id);
            if let Some(old) = old {
                if status.order_key() <= old.order_key() {
                    continue;
                }
            }
            gained = gained_capacity(old.map(|o| &**o), status) || gained;
            if self.view.insert(id, status.clone()).is_none() {
                let key = |n: NodeId| (stable_hash(self.seed, n), n.name());
                let at = self.order.partition_point(|&n| key(n) < key(id));
                self.order.insert(at, id);
            }
        }
        if gained {
            out.push(Action::send(ctx.node_id(), CapacityAvailable {}));
        }
    }
}

impl Component for CentralizedDissemination {
    fn accepts(&self) -> &'static [EventKind] {
        &[
            EventKind::Msg(MsgKind::StatusChanged),
            EventKind::Msg(MsgKind::StatusPush),
            EventKind::Msg(MsgKind::LookupRequest),
            EventKind::Msg(MsgKind::ReportStatus),
        ]
    }

    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        match event {
            Event::Boot | Event::Received { msg: Message::ReportStatus(_), .. } => {
                if let Some(status) = ctx.local_status(now) {
                    self.report(status, ctx, out);
                }
                // Also after a restart, which empties the view.
                if matches!(event, Event::Boot) && ctx.node_id() == self.coordinator && self.unheard(ctx).next().is_some() {
                    out.push(Action::set_timer(TimerKey::local(KIND_ASK), ASK_AFTER));
                }
            }
            Event::TimerFired(key) if key.kind == KIND_ASK => {
                let before = out.len();
                out.extend(self.unheard(ctx).map(|id| Action::send(id, ReportStatus {})));
                if out.len() > before {
                    out.push(Action::set_timer(TimerKey::local(KIND_ASK), ASK_AFTER));
                }
            }
            Event::Received { msg: Message::StatusChanged(m), .. } => self.report(m.status.clone(), ctx, out),
            Event::Received { msg: Message::StatusPush(m), .. } => self.store(&m.statuses, ctx, out),
            Event::Received { sender, msg: Message::LookupRequest(m) } => {
                let live = ctx.live();
                let candidates: Vec<Arc<Status>> =
                    self.order.iter().filter(|id| live.contains(*id)).map(|id| self.view[id].clone()).collect();
                out.push(Action::send(*sender, LookupReply { lookup_id: m.lookup_id, candidates }));
            }
            _ => {}
        }
    }
}

impl DisseminationRole for CentralizedDissemination {
    fn view_len(&self) -> usize {
        self.view.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::types::ids::Tag;
    use crate::types::messages::{LookupRequest, ReportStatus};
    use crate::testkit::{info, StubMembership};

    fn nid(s: &str) -> NodeId {
        NodeId::new(s)
    }

    struct Rig {
        info: NodeInfo,
        mem: StubMembership,
        worker: StubWorker,
        d: CentralizedDissemination,
    }
    use crate::node::NodeInfo;

    fn rig(me: &str, live: &[&str]) -> Rig {
        let inf = info(spec(me));
        let ns: Vec<NodeId> = live.iter().map(|n| nid(n)).collect();
        Rig {
            d: CentralizedDissemination::new(nid("coord"), 0),
            mem: StubMembership::new(&ns, &ns),
            worker: StubWorker(Status { spec: spec(me), free_gpus: vec![2], incarnation: 1, version: 1, observed_at: 0.0 }),
            info: inf,
        }
    }
    impl Rig {
        fn send(&mut self, ev: Event, now: f64) -> Vec<Action> {
            let mut out = Vec::new();
            let ctx = self.info.ctx(Some(&self.mem), Some(&self.worker));
            self.d.handle(&ev, now, &ctx, &mut out);
            out
        }
        fn recv(&mut self, from: &str, msg: impl Into<Message>) -> Vec<Action> {
            self.send(Event::Received { sender: nid(from), msg: msg.into() }, 0.0)
        }
    }

    #[test]
    fn worker_reports_to_coordinator_on_boot_and_report_status() {
        let mut r = rig("w1", &["coord", "w1"]);
        for ev in [Event::Boot, Event::Received { sender: nid("w1"), msg: ReportStatus {}.into() }] {
            let out = r.send(ev, 1.0);
            match &out[..] {
                [Action::Send { to, msg: Message::StatusPush(p) }] => {
                    assert_eq!(*to, nid("coord"));
                    assert_eq!(p.statuses.len(), 1);
                }
                o => panic!("{o:?}"),
            }
        }
    }

    #[test]
    fn coordinator_keeps_newest_filters_live_and_notifies() {
        let mut r = rig("coord", &["coord", "w1", "w2"]);
        let cap = |a: &[Action]| a.iter().any(|x| matches!(x, Action::Send { msg: Message::CapacityAvailable(_), .. }));
        let push = |ss: Vec<Arc<Status>>| StatusPush { statuses: ss };
        assert!(cap(&r.recv("w2", push(vec![record("w2", 1, 0, 0.0, 1)]))));
        assert!(cap(&r.recv("w1", push(vec![record("w1", 1, 1, 0.0, 1), record("w3", 1, 1, 0.0, 1)]))));
        // Older or equal versions are ignored; fewer free GPUs give no notice.
        assert!(!cap(&r.recv("w1", push(vec![record("w1", 1, 2, 0.0, 1)]))));
        assert!(!cap(&r.recv("w1", push(vec![record("w1", 2, 0, 0.0, 1)]))));
        assert!(cap(&r.recv("w1", push(vec![record("w1", 3, 2, 0.0, 1)]))));
        assert_eq!(r.d.view_len(), 3);
        let out = r.recv("sched", LookupRequest { lookup_id: Tag::new(nid("sched"), 1) });
        match &out[..] {
            [Action::Send { msg: Message::LookupReply(l), .. }] => {
                // w3 is not live.
                let mut ids: Vec<_> = l.candidates.iter().map(|s| s.node_id()).collect();
                ids.sort_by_key(|n| n.name());
                assert_eq!(ids, [nid("w1"), nid("w2")]);
            }
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn lookups_list_nodes_in_a_hashed_order() {
        let names: Vec<String> = (0..12).map(|i| format!("w{i:02}")).collect();
        let mut live: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        live.push("coord");
        let listed = |reports: Vec<&str>| {
            let mut r = rig("coord", &live);
            for name in reports {
                r.recv(name, StatusPush { statuses: vec![record(name, 1, 1, 0.0, 1)] });
            }
            let out = r.recv("sched", LookupRequest { lookup_id: Tag::new(nid("sched"), 1) });
            let [Action::Send { msg: Message::LookupReply(l), .. }] = &out[..] else { panic!("{out:?}") };
            l.candidates.iter().map(|s| s.node_id()).collect::<Vec<_>>()
        };
        let forward: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        let backward: Vec<&str> = forward.iter().rev().copied().collect();
        let order = listed(forward.clone());
        assert_eq!(order, listed(backward));
        assert_eq!(order, crate::topology::ring_order(forward.iter().map(|n| nid(n)), 0));
        assert_ne!(order, forward.iter().map(|n| nid(n)).collect::<Vec<_>>());
    }

    #[test]
    fn coordinator_asks_unheard_members_until_all_have_reported() {
        let mut r = rig("coord", &["coord", "w1", "w2"]);
        let asked = |a: &[Action]| {
            let mut to: Vec<&str> = a
                .iter()
                .filter_map(|x| match x {
                    Action::Send { to, msg: Message::ReportStatus(_) } => Some(to.name()),
                    _ => None,
                })
                .collect();
            to.sort_unstable();
            to
        };
        let armed = |a: &[Action]| a.iter().any(|x| matches!(x, Action::SetTimer { delay, .. } if *delay == ASK_AFTER));
        let tick = Event::TimerFired(TimerKey::local(KIND_ASK));
        assert!(armed(&r.send(Event::Boot, 0.0)));
        r.recv("w1", StatusPush { statuses: vec![record("w1", 1, 0, 0.0, 1)] });
        let out = r.send(tick.clone(), 1.0);
        assert_eq!(asked(&out), ["w2"]);
        assert!(armed(&out));
        r.recv("w2", StatusPush { statuses: vec![record("w2", 1, 0, 0.0, 1)] });
        assert!(r.send(tick, 2.0).is_empty());
    }

    #[test]
    fn coordinator_stores_its_own_status() {
        let mut r = rig("coord", &["coord"]);
        let out = r.send(Event::Boot, 0.0);
        assert!(matches!(&out[..], [Action::Send { msg: Message::CapacityAvailable(_), .. }]));
        assert_eq!(r.d.view_len(), 1);
    }
}
