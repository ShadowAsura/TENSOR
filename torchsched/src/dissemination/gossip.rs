//! Gossip dissemination: nodes periodically share what they know with a peer.

use std::sync::Arc;

use super::gained_capacity;
use crate::interfaces::{Component, Ctx, DisseminationRole};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::NodeId;
use crate::types::messages::{CapacityAvailable, LookupReply, Message, MsgKind, StatusPush};
use crate::node::NodeInfo;
use crate::topology::stable_hash;
use crate::types::Status;
use crate::util::{ord_map, OrdMap, Rng};

pub(crate) const KIND_TICK: u8 = 0;

/// How a tick pushes (the one thing `PeriodicDissemination` changes).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PushMode {
    /// Own status plus fresh records to one random neighbor.
    Gossip,
    /// Own status only, to every neighbor.
    Periodic,
}

/// Every `interval` seconds, send this node's status plus every fresh record
/// it knows to one random neighbor. Records are kept only for neighbors (the
/// newest per node) and records older than `max_staleness` (by the origin's
/// `observed_at`) count as unknown. Lookups return this node's own status
/// first, then fresh neighbor records in a hashed order of node ids: placement
/// takes the first node with room, and names would sort one GPU type first.
pub struct GossipDissemination {
    interval: f64,
    max_staleness: f64,
    mode: PushMode,
    view: OrdMap<NodeId, Arc<Status>>,
    own: Option<Arc<Status>>,
    rng: Rng,
    seed: u64,
    scratch: Vec<NodeId>,
}

impl GossipDissemination {
    /// `interval` seconds between pushes (must be > 0); records older than
    /// `max_staleness` (>= 0) are ignored. Panics on invalid arguments.
    pub fn new(info: &NodeInfo, interval: f64, max_staleness: f64) -> Self {
        Self::with_mode(info, interval, max_staleness, PushMode::Gossip)
    }

    pub(crate) fn with_mode(info: &NodeInfo, interval: f64, max_staleness: f64, mode: PushMode) -> Self {
        assert!(interval > 0.0, "interval must be positive");
        assert!(max_staleness >= 0.0, "max_staleness must be nonnegative");
        GossipDissemination {
            interval,
            max_staleness,
            mode,
            view: ord_map(),
            own: None,
            seed: info.seed,
            rng: Rng::seeded(info.seed, &[info.spec.node_id.hash(), info.incarnation], "gossip-peer"),
            scratch: Vec::new(),
        }
    }

    /// The stored record for a node, if any.
    pub fn get(&self, id: NodeId) -> Option<&Arc<Status>> {
        self.view.get(&id)
    }

    fn is_stale(&self, s: &Status, now: f64) -> bool {
        now - s.observed_at > self.max_staleness
    }

    fn tick(&mut self, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        out.push(Action::set_timer(TimerKey::local(KIND_TICK), self.interval));
        let neighbors = ctx.neighbors();
        if neighbors.is_empty() {
            return;
        }
        let Some(own) = ctx.local_status(now) else { return };
        match self.mode {
            PushMode::Gossip => {
                // A uniform choice over the (deterministic) insertion order.
                let target = *neighbors.get_index(self.rng.below(neighbors.len())).unwrap();
                let mut statuses = Vec::with_capacity(1 + self.view.len());
                statuses.push(own);
                self.fresh_into(now, ctx, &mut statuses);
                out.push(Action::send(target, StatusPush { statuses }));
            }
            PushMode::Periodic => {
                let msg: Message = StatusPush { statuses: vec![own] }.into();
                for &peer in neighbors {
                    out.push(Action::Send { to: peer, msg: msg.clone() });
                }
            }
        }
    }

    /// Fresh records of current neighbors, in hashed order.
    fn fresh_into(&mut self, now: f64, ctx: &Ctx<'_>, dst: &mut Vec<Arc<Status>>) {
        let neighbors = ctx.neighbors();
        let mut ids = std::mem::take(&mut self.scratch);
        ids.clear();
        ids.extend(
            self.view
                .iter()
                .filter(|(id, s)| neighbors.contains(*id) && !self.is_stale(s, now))
                .map(|(id, _)| *id),
        );
        ids.sort_unstable_by_key(|&id| (stable_hash(self.seed, id), id.name()));
        dst.extend(ids.iter().map(|id| self.view[id].clone()));
        self.scratch = ids;
    }

    fn store(&mut self, statuses: &[Arc<Status>], now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let neighbors = ctx.neighbors();
        let mut gained = false;
        for status in statuses {
            let id = status.node_id();
            if !neighbors.contains(&id) || self.is_stale(status, now) {
                continue;
            }
            let old = self.view.get(&id);
            // Same version but observed later still counts as newer: an idle
            // node's record must stay fresh, or it drops out of the view.
            if let Some(old) = old {
                let (nk, ok) = (status.order_key(), old.order_key());
                if nk < ok || (nk == ok && status.observed_at <= old.observed_at) {
                    continue;
                }
            }
            gained = gained_capacity(old.map(|o| &**o), status) || gained;
            self.view.insert(id, status.clone());
        }
        if gained {
            out.push(Action::send(ctx.node_id(), CapacityAvailable {}));
        }
    }
}

impl Component for GossipDissemination {
    fn accepts(&self) -> &'static [EventKind] {
        &[
            EventKind::Msg(MsgKind::StatusChanged),
            EventKind::Msg(MsgKind::StatusPush),
            EventKind::Msg(MsgKind::LookupRequest),
        ]
    }

    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        match event {
            Event::Boot => {
                self.own = ctx.local_status(now);
                self.tick(now, ctx, out);
            }
            Event::TimerFired(key) if key.kind == KIND_TICK => self.tick(now, ctx, out),
            Event::Received { msg: Message::StatusChanged(m), .. } => {
                let gained = gained_capacity(self.own.as_deref(), &m.status);
                self.own = Some(m.status.clone());
                if gained {
                    out.push(Action::send(ctx.node_id(), CapacityAvailable {}));
                }
            }
            Event::Received { msg: Message::StatusPush(m), .. } => self.store(&m.statuses, now, ctx, out),
            Event::Received { sender, msg: Message::LookupRequest(m) } => {
                let mut candidates = Vec::with_capacity(1 + self.view.len());
                if let Some(own) = ctx.local_status(now) {
                    candidates.push(own);
                }
                self.fresh_into(now, ctx, &mut candidates);
                out.push(Action::send(*sender, LookupReply { lookup_id: m.lookup_id, candidates }));
            }
            _ => {}
        }
    }
}

impl DisseminationRole for GossipDissemination {
    fn view_len(&self) -> usize {
        self.view.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::types::ids::Tag;
    use crate::types::messages::StatusChanged;
    use crate::testkit::{info, StubMembership};

    fn nid(s: &str) -> NodeId {
        NodeId::new(s)
    }

    struct Rig {
        info: NodeInfo,
        mem: StubMembership,
        worker: StubWorker,
        d: GossipDissemination,
    }

    fn rig(neighbors: &[&str], staleness: f64, seed: u64) -> Rig {
        let mut inf = info(spec("a"));
        inf.seed = seed;
        inf.incarnation = 1;
        let ns: Vec<NodeId> = neighbors.iter().map(|n| nid(n)).collect();
        let mut live = ns.clone();
        live.push(nid("a"));
        Rig {
            d: GossipDissemination::new(&inf, 0.5, staleness),
            mem: StubMembership::new(&live, &ns),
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

    impl Rig {
        fn send(&mut self, ev: Event, now: f64) -> Vec<Action> {
            let mut out = Vec::new();
            let ctx = self.info.ctx(Some(&self.mem), Some(&self.worker));
            self.d.handle(&ev, now, &ctx, &mut out);
            out
        }
        fn recv(&mut self, from: &str, msg: impl Into<Message>, now: f64) -> Vec<Action> {
            self.send(Event::Received { sender: nid(from), msg: msg.into() }, now)
        }
        fn tick(&mut self, now: f64) -> Vec<Action> {
            self.send(Event::TimerFired(TimerKey::local(KIND_TICK)), now)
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
    fn has_capacity(a: &[Action]) -> bool {
        a.iter().any(|x| matches!(x, Action::Send { msg: Message::CapacityAvailable(_), .. }))
    }
    fn names(v: &[Arc<Status>]) -> Vec<&'static str> {
        v.iter().map(|s| s.node_id().name()).collect()
    }
    fn lookup(r: &mut Rig, now: f64) -> Vec<Arc<Status>> {
        let out = r.recv("a", crate::types::messages::LookupRequest { lookup_id: Tag::new(nid("a"), 1) }, now);
        match &out[..] {
            [Action::Send { msg: Message::LookupReply(l), .. }] => l.candidates.clone(),
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn each_round_pushes_own_status_to_one_neighbor_and_rearms() {
        let mut r = rig(&["b", "c"], 3.0, 0);
        let out = r.send(Event::Boot, 0.0);
        assert!(matches!(out[0], Action::SetTimer { delay, .. } if delay == 0.5));
        let p = pushes(&out);
        assert_eq!(p.len(), 1);
        assert_eq!(names(&p[0].1), ["a"]);
        let mut targets = std::collections::BTreeSet::new();
        for t in 1..20 {
            targets.insert(pushes(&r.tick(t as f64 / 2.0))[0].0.name());
        }
        assert_eq!(targets, ["b", "c"].into_iter().collect());
    }

    #[test]
    fn peer_choice_is_deterministic_per_seed() {
        let run = |seed| {
            let mut r = rig(&["b", "c", "d", "e"], 3.0, seed);
            r.send(Event::Boot, 0.0);
            (0..10).map(|t| pushes(&r.tick(t as f64))[0].0).collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }

    #[test]
    fn push_carries_fresh_records_only() {
        let mut r = rig(&["b", "c"], 3.0, 0);
        r.send(Event::Boot, 0.0);
        r.recv("b", StatusPush { statuses: vec![record("b", 1, 2, 0.0, 1), record("c", 1, 2, 2.0, 1)] }, 2.0);
        let p = pushes(&r.tick(4.0));
        assert_eq!(names(&p[0].1), ["a", "c"]);
    }

    #[test]
    fn received_records_are_filtered_and_ordered() {
        let mut r = rig(&["b", "c"], 3.0, 0);
        r.send(Event::Boot, 0.0);
        r.recv(
            "b",
            StatusPush {
                statuses: vec![
                    record("b", 5, 2, 0.0, 1),
                    record("z", 1, 2, 0.0, 1),
                    record("a", 9, 2, 0.0, 1),
                    record("c", 1, 2, -10.0, 1),
                ],
            },
            0.0,
        );
        assert_eq!(r.d.view_len(), 1);
        assert!(r.d.get(nid("b")).is_some());
        r.recv("c", StatusPush { statuses: vec![record("b", 3, 0, 0.0, 1)] }, 0.0);
        assert_eq!(r.d.get(nid("b")).unwrap().version, 5);
        r.recv("c", StatusPush { statuses: vec![record("b", 0, 2, 0.0, 2)] }, 0.0);
        assert_eq!(r.d.get(nid("b")).unwrap().incarnation, 2);
    }

    #[test]
    fn capacity_notices_only_when_capacity_appears() {
        let mut r = rig(&["b", "c"], 3.0, 0);
        r.send(Event::Boot, 0.0);
        let push = |v, free| StatusPush { statuses: vec![record("b", v, free, 0.0, 1)] };
        assert!(has_capacity(&r.recv("b", push(1, 0), 0.0)));
        assert!(!has_capacity(&r.recv("b", push(2, 0), 0.0)));
        assert!(has_capacity(&r.recv("b", push(3, 2), 0.0)));
        let sc = |v, free, at| StatusChanged { status: record("a", v, free, at, 1) };
        assert!(!has_capacity(&r.recv("a", sc(1, 0, 1.0), 1.0)));
        assert!(has_capacity(&r.recv("a", sc(2, 2, 2.0), 2.0)));
    }

    #[test]
    fn lookup_returns_own_status_then_fresh_neighbors() {
        let mut r = rig(&["b", "c"], 3.0, 0);
        r.send(Event::Boot, 0.0);
        r.recv("c", StatusPush { statuses: vec![record("c", 1, 2, 1.0, 1), record("b", 1, 2, 0.5, 1)] }, 1.0);
        assert_eq!(names(&lookup(&mut r, 2.0)), ["a", "b", "c"]);
        assert_eq!(names(&lookup(&mut r, 3.75)), ["a", "c"]);
    }

    #[test]
    fn lookup_lists_neighbors_in_a_hashed_order_not_by_name() {
        let names_: Vec<String> = (0..12).map(|i| format!("n{i:02}")).collect();
        let peers: Vec<&str> = names_.iter().map(|s| s.as_str()).collect();
        let mut r = rig(&peers, 3.0, 5);
        r.send(Event::Boot, 0.0);
        r.recv("n00", StatusPush { statuses: peers.iter().map(|p| record(p, 1, 2, 0.0, 1)).collect() }, 0.0);
        let listed: Vec<NodeId> = lookup(&mut r, 1.0).iter().skip(1).map(|s| s.node_id()).collect();
        assert_eq!(listed, crate::topology::ring_order(peers.iter().map(|p| nid(p)), 5));
        assert_ne!(listed, peers.iter().map(|p| nid(p)).collect::<Vec<_>>());
    }

    #[test]
    fn idle_node_stays_in_the_view() {
        let mut r = rig(&["b", "c"], 3.0, 0);
        r.send(Event::Boot, 0.0);
        r.recv("b", StatusPush { statuses: vec![record("b", 1, 2, 0.0, 1)] }, 0.0);
        r.recv("b", StatusPush { statuses: vec![record("b", 1, 2, 3.0, 1)] }, 3.0);
        let c = lookup(&mut r, 5.0);
        assert_eq!(names(&c), ["a", "b"]);
        assert_eq!(c[1].observed_at, 3.0);
    }

    #[test]
    fn node_without_neighbors_only_rearms() {
        let mut r = rig(&[], 3.0, 0);
        let out = r.send(Event::Boot, 0.0);
        assert_eq!(out.len(), 1);
        assert!(matches!(out[0], Action::SetTimer { .. }));
    }
}
