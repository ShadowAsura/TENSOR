//! Status dissemination with a full view: gossip (rumors), and the shared
//! view that periodic dissemination also uses.
//!
//! A node keeps a record of every member of its cluster, or of its cell
//! (`Ctx::live`). It sends to its neighbors (`Ctx::neighbors`): everyone
//! (full mesh, the default) or a few of them (a ring, which only changes the
//! path news takes).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::gained_capacity;
use crate::interfaces::{Component, Ctx, DisseminationRole};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::NodeId;
use crate::types::messages::{CapacityAvailable, LookupReply, Message, MsgKind, StatusPush};
use crate::node::NodeInfo;
use crate::topology::stable_hash;
use crate::types::Status;
use crate::util::{hash_combine, Rng};

/// Periodic: send own status. Gossip: pull once, then full-view syncs.
pub(crate) const KIND_TICK: u8 = 0;
/// Gossip: send the news gathered since the first of it arrived.
pub(crate) const KIND_FLUSH: u8 = 1;

/// How gossip spreads news.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RumorOptions {
    /// Random neighbors each batch of news goes to.
    pub fanout: usize,
    /// Seconds news is gathered before it is passed on.
    pub delay: f64,
    /// Seconds between sends of the whole view to one random neighbor, which
    /// repairs what the rumors missed.
    pub sync_interval: f64,
}

impl Default for RumorOptions {
    fn default() -> Self {
        RumorOptions { fanout: 3, delay: 0.01, sync_interval: 30.0 }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Spread {
    Rumor(RumorOptions),
    /// Own status to every neighbor each `interval`; records older than
    /// `max_staleness` (by the origin's `observed_at`) count as unknown.
    Periodic { interval: f64, max_staleness: f64 },
}

/// A record's place in this node's view: a hash private to the node, so that
/// nodes with the same records do not all pick the same candidate first.
type Key = (u64, NodeId);

/// Gossip: whenever this node learns of a change (its own, or a newer record
/// from a peer), it passes it on to `fanout` random neighbors. Records never
/// expire; those of nodes that membership dropped are not used. A new or
/// restarted node asks a neighbor for its view with an empty `StatusPush`.
pub struct GossipDissemination {
    spread: Spread,
    view: BTreeMap<Key, Arc<Status>>,
    own: Option<Arc<Status>>,
    news: BTreeSet<Key>,
    flush_armed: bool,
    pulled: bool,
    rng: Rng,
    order_seed: u64,
}

impl GossipDissemination {
    /// Panics on invalid options.
    pub fn new(info: &NodeInfo, options: RumorOptions) -> Self {
        assert!(options.fanout >= 1, "fanout must be positive");
        assert!(options.delay >= 0.0, "delay must be nonnegative");
        assert!(options.sync_interval > 0.0, "sync_interval must be positive");
        Self::with_spread(info, Spread::Rumor(options))
    }

    pub(crate) fn with_spread(info: &NodeInfo, spread: Spread) -> Self {
        GossipDissemination {
            spread,
            view: BTreeMap::new(),
            own: None,
            news: BTreeSet::new(),
            flush_armed: false,
            pulled: false,
            rng: Rng::seeded(info.seed, &[info.spec.node_id.hash(), info.incarnation], "gossip-peer"),
            order_seed: hash_combine(info.seed, info.spec.node_id.hash()),
        }
    }

    fn key(&self, id: NodeId) -> Key {
        (stable_hash(self.order_seed, id), id)
    }

    /// The stored record for a node, if any.
    pub fn get(&self, id: NodeId) -> Option<&Arc<Status>> {
        self.view.get(&self.key(id))
    }

    fn is_stale(&self, s: &Status, now: f64) -> bool {
        match self.spread {
            Spread::Periodic { max_staleness, .. } => now - s.observed_at > max_staleness,
            Spread::Rumor(_) => false,
        }
    }

    /// The usable records of current members, in this node's order.
    fn known_into(&self, now: f64, ctx: &Ctx<'_>, dst: &mut Vec<Arc<Status>>) {
        let live = ctx.live();
        dst.extend(
            self.view
                .iter()
                .filter(|((_, id), s)| live.contains(id) && !self.is_stale(s, now))
                .map(|(_, s)| s.clone()),
        );
    }

    fn random_neighbor(&mut self, ctx: &Ctx<'_>) -> Option<NodeId> {
        let neighbors = ctx.neighbors();
        if neighbors.is_empty() {
            return None;
        }
        neighbors.get_index(self.rng.below(neighbors.len())).copied()
    }

    /// Remember that a record is news, and see that it is sent.
    fn spread_news(&mut self, key: Key, out: &mut Vec<Action>) {
        let Spread::Rumor(options) = self.spread else { return };
        self.news.insert(key);
        if !self.flush_armed {
            self.flush_armed = true;
            out.push(Action::set_timer(TimerKey::local(KIND_FLUSH), options.delay));
        }
    }

    fn flush(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.flush_armed = false;
        let Spread::Rumor(options) = self.spread else { return };
        let neighbors = ctx.neighbors();
        if neighbors.is_empty() {
            // Nobody to tell yet (still joining): the next sync covers it.
            return;
        }
        let me = ctx.node_id();
        let statuses: Vec<Arc<Status>> = std::mem::take(&mut self.news)
            .into_iter()
            .filter_map(|key| if key.1 == me { self.own.clone() } else { self.view.get(&key).cloned() })
            .collect();
        if statuses.is_empty() {
            return;
        }
        let count = options.fanout.min(neighbors.len());
        let mut chosen: Vec<usize> = Vec::with_capacity(count);
        while chosen.len() < count {
            let i = self.rng.below(neighbors.len());
            if !chosen.contains(&i) {
                chosen.push(i);
            }
        }
        let msg: Message = StatusPush { statuses }.into();
        for i in chosen {
            out.push(Action::Send { to: *neighbors.get_index(i).unwrap(), msg: msg.clone() });
        }
    }

    /// This node's status and everything it knows.
    fn everything(&mut self, now: f64, ctx: &Ctx<'_>) -> Vec<Arc<Status>> {
        let mut statuses: Vec<Arc<Status>> = ctx.local_status(now).into_iter().collect();
        self.known_into(now, ctx, &mut statuses);
        statuses
    }

    fn tick(&mut self, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        match self.spread {
            Spread::Periodic { interval, .. } => {
                out.push(Action::set_timer(TimerKey::local(KIND_TICK), interval));
                let neighbors = ctx.neighbors();
                let Some(own) = ctx.local_status(now) else { return };
                let msg: Message = StatusPush { statuses: vec![own] }.into();
                for &peer in neighbors {
                    out.push(Action::Send { to: peer, msg: msg.clone() });
                }
            }
            Spread::Rumor(options) => {
                // Members that are gone take no space.
                let live = ctx.live();
                self.view.retain(|(_, id), _| live.contains(id));
                let Some(peer) = self.random_neighbor(ctx) else {
                    out.push(Action::set_timer(TimerKey::local(KIND_TICK), 1.0));
                    return;
                };
                let statuses = if self.pulled { self.everything(now, ctx) } else { Vec::new() };
                self.pulled = true;
                out.push(Action::send(peer, StatusPush { statuses }));
                // Spread out, so a cluster that started together does not sync at once.
                let next = options.sync_interval * (0.5 + self.rng.below(1000) as f64 / 1000.0);
                out.push(Action::set_timer(TimerKey::local(KIND_TICK), next));
            }
        }
    }

    fn store(&mut self, statuses: &[Arc<Status>], now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let me = ctx.node_id();
        let rumor = matches!(self.spread, Spread::Rumor(_));
        let mut gained = false;
        for status in statuses {
            let id = status.node_id();
            if id == me || self.is_stale(status, now) {
                continue;
            }
            let key = self.key(id);
            let old = self.view.get(&key);
            if let Some(old) = old {
                let (nk, ok) = (status.order_key(), old.order_key());
                // Periodic: the same version observed later still counts, since
                // an idle node's record must stay fresh. A rumor must be a
                // newer version, or news would circulate for ever.
                if nk < ok || (nk == ok && (rumor || status.observed_at <= old.observed_at)) {
                    continue;
                }
            }
            gained = gained_capacity(old.map(|o| &**o), status) || gained;
            self.view.insert(key, status.clone());
            self.spread_news(key, out);
        }
        if gained {
            out.push(Action::send(me, CapacityAvailable {}));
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
                match self.spread {
                    Spread::Periodic { .. } => self.tick(now, ctx, out),
                    Spread::Rumor(_) => {
                        if self.own.is_some() {
                            let key = self.key(ctx.node_id());
                            self.spread_news(key, out);
                        }
                        let first = 0.5 + self.rng.below(1000) as f64 / 1000.0;
                        out.push(Action::set_timer(TimerKey::local(KIND_TICK), first));
                    }
                }
            }
            Event::TimerFired(key) if key.kind == KIND_TICK => self.tick(now, ctx, out),
            Event::TimerFired(key) if key.kind == KIND_FLUSH => self.flush(ctx, out),
            Event::Received { msg: Message::StatusChanged(m), .. } => {
                let gained = gained_capacity(self.own.as_deref(), &m.status);
                self.own = Some(m.status.clone());
                let key = self.key(ctx.node_id());
                self.spread_news(key, out);
                if gained {
                    out.push(Action::send(ctx.node_id(), CapacityAvailable {}));
                }
            }
            Event::Received { sender, msg: Message::StatusPush(m) } => {
                if m.statuses.is_empty() {
                    let statuses = self.everything(now, ctx);
                    if !statuses.is_empty() {
                        out.push(Action::send(*sender, StatusPush { statuses }));
                    }
                } else {
                    self.store(&m.statuses, now, ctx, out);
                }
            }
            Event::Received { sender, msg: Message::LookupRequest(m) } => {
                let mut candidates = Vec::with_capacity(1 + self.view.len());
                if let Some(own) = ctx.local_status(now) {
                    candidates.push(own);
                }
                self.known_into(now, ctx, &mut candidates);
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

    fn rig(live: &[&str], neighbors: &[&str]) -> Rig {
        let mut inf = info(spec("a"));
        inf.incarnation = 1;
        let ids = |names: &[&str]| names.iter().map(|n| nid(n)).collect::<Vec<_>>();
        let mut live = ids(live);
        live.push(nid("a"));
        Rig {
            d: GossipDissemination::new(&inf, RumorOptions { fanout: 2, delay: 0.01, sync_interval: 30.0 }),
            mem: StubMembership::new(&live, &ids(neighbors)),
            worker: StubWorker(Status { spec: spec("a"), free_gpus: vec![2], incarnation: 1, version: 1, observed_at: 0.0 }),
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
        fn fire(&mut self, kind: u8, now: f64) -> Vec<Action> {
            self.send(Event::TimerFired(TimerKey::local(kind)), now)
        }
        fn lookup(&mut self, now: f64) -> Vec<&'static str> {
            let out = self.recv("a", crate::types::messages::LookupRequest { lookup_id: Tag::new(nid("a"), 1) }, now);
            match &out[..] {
                [Action::Send { msg: Message::LookupReply(l), .. }] => {
                    l.candidates.iter().map(|s| s.node_id().name()).collect()
                }
                o => panic!("{o:?}"),
            }
        }
    }

    fn pushes(actions: &[Action]) -> Vec<(NodeId, Vec<&'static str>)> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { to, msg: Message::StatusPush(p) } => {
                    Some((*to, p.statuses.iter().map(|s| s.node_id().name()).collect()))
                }
                _ => None,
            })
            .collect()
    }

    fn arms_flush(actions: &[Action]) -> bool {
        actions.iter().any(|a| matches!(a, Action::SetTimer { key, .. } if key.kind == KIND_FLUSH))
    }

    fn push(records: Vec<Arc<Status>>) -> StatusPush {
        StatusPush { statuses: records }
    }

    #[test]
    fn news_is_batched_and_passed_to_fanout_neighbors_once() {
        let mut r = rig(&["b", "c", "d", "e"], &["b", "c", "d", "e"]);
        assert!(arms_flush(&r.send(Event::Boot, 0.0)));
        r.fire(KIND_FLUSH, 0.01);
        let first = r.recv("b", push(vec![record("b", 1, 2, 0.0, 1)]), 0.1);
        assert!(arms_flush(&first));
        assert!(!arms_flush(&r.recv("c", push(vec![record("c", 1, 2, 0.0, 1)]), 0.1)));
        let sent = pushes(&r.fire(KIND_FLUSH, 0.11));
        assert_eq!(sent.len(), 2);
        assert_ne!(sent[0].0, sent[1].0);
        let mut names = sent[0].1.clone();
        names.sort();
        assert_eq!(names, ["b", "c"]);
        // The same version again, even seen later, is not news.
        assert!(!arms_flush(&r.recv("d", push(vec![record("b", 1, 2, 5.0, 1)]), 5.0)));
        assert!(arms_flush(&r.recv("d", push(vec![record("b", 2, 0, 5.0, 1)]), 5.0)));
    }

    #[test]
    fn own_changes_are_news() {
        let mut r = rig(&["b"], &["b"]);
        let out = r.recv("a", StatusChanged { status: record("a", 2, 0, 1.0, 1) }, 1.0);
        assert!(arms_flush(&out));
        assert_eq!(pushes(&r.fire(KIND_FLUSH, 1.01)), [(nid("b"), vec!["a"])]);
    }

    #[test]
    fn records_never_expire_and_only_members_are_used() {
        // z is not a member; d is one but not a neighbor, as with a ring.
        let mut r = rig(&["b", "c", "d"], &["b", "c"]);
        let records = ["b", "d", "z"].map(|n| record(n, 1, 2, 0.0, 1)).to_vec();
        r.recv("b", push(records), 0.0);
        let mut listed = r.lookup(1000.0);
        assert_eq!(listed[0], "a");
        listed.sort();
        assert_eq!(listed, ["a", "b", "d"]);
        r.fire(KIND_TICK, 1.0);
        assert_eq!(r.d.view_len(), 2);
    }

    #[test]
    fn a_new_node_pulls_once_and_then_sends_its_whole_view() {
        let mut r = rig(&["b"], &["b"]);
        r.send(Event::Boot, 0.0);
        assert_eq!(pushes(&r.fire(KIND_TICK, 1.0)), [(nid("b"), vec![])]);
        r.recv("b", push(vec![record("b", 1, 2, 0.0, 1)]), 1.1);
        assert_eq!(pushes(&r.fire(KIND_TICK, 31.0)), [(nid("b"), vec!["a", "b"])]);
        assert_eq!(pushes(&r.recv("b", push(vec![]), 32.0)), [(nid("b"), vec!["a", "b"])]);
    }

    #[test]
    fn newer_versions_and_incarnations_replace_records() {
        let mut r = rig(&["b"], &["b"]);
        r.recv("b", push(vec![record("b", 5, 2, 0.0, 1), record("a", 9, 2, 0.0, 1)]), 0.0);
        assert_eq!(r.d.view_len(), 1);
        r.recv("b", push(vec![record("b", 3, 0, 0.0, 1)]), 0.0);
        assert_eq!(r.d.get(nid("b")).unwrap().version, 5);
        r.recv("b", push(vec![record("b", 0, 2, 0.0, 2)]), 0.0);
        assert_eq!(r.d.get(nid("b")).unwrap().incarnation, 2);
    }

    #[test]
    fn capacity_notices_only_when_capacity_appears() {
        let mut r = rig(&["b"], &["b"]);
        let has_capacity = |a: &[Action]| a.iter().any(|x| matches!(x, Action::Send { msg: Message::CapacityAvailable(_), .. }));
        let of = |v, free| push(vec![record("b", v, free, 0.0, 1)]);
        assert!(has_capacity(&r.recv("b", of(1, 0), 0.0)));
        assert!(!has_capacity(&r.recv("b", of(2, 0), 0.0)));
        assert!(has_capacity(&r.recv("b", of(3, 2), 0.0)));
    }

    #[test]
    fn nodes_list_the_same_records_in_their_own_order() {
        let names: Vec<String> = (0..12).map(|i| format!("n{i:02}")).collect();
        let peers: Vec<&str> = names.iter().map(String::as_str).collect();
        let order = |node: &str| {
            let mut inf = info(spec(node));
            inf.incarnation = 1;
            let d = GossipDissemination::new(&inf, RumorOptions::default());
            let mut keys: Vec<Key> = peers.iter().map(|p| d.key(nid(p))).collect();
            keys.sort();
            keys.into_iter().map(|k| k.1).collect::<Vec<_>>()
        };
        assert_ne!(order("a"), order("b"));
        assert_eq!(order("a"), order("a"));
    }
}
