//! Membership for the centralized design: a registry at the coordinator
//! (mirrors `torchsched/membership/coordinator.py`).
//!
//! Only the coordinator needs to know the cluster, so workers simply
//! register with it. There is no gossip.
//!
//! A worker sends `Join` on boot, every `join_retry` seconds until the
//! coordinator replies, then renews its lease with `Alive` every
//! `renew_every` seconds. On `Leave` it sends `Alive` with state `Left`.
//! The coordinator declares a worker dead when its lease runs out, and
//! answers a `Join` (or an `Alive` from a node it does not hold as alive)
//! with `JoinReply`, on which the worker asks its dissemination to report
//! its status again. Departed workers are forgotten at once, dead ones
//! after `dead_ttl`.

use std::sync::Arc;

use crate::interfaces::{Component, Ctx, MembershipRole, NodeSet};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::NodeId;
use crate::types::messages::{Alive, Join, JoinReply, MembershipChanged, Message, MsgKind, ReportStatus};
use crate::node::NodeInfo;
use crate::types::{Member, MemberState};
use crate::util::{ord_map, ord_set, OrdMap};

const JOIN: u8 = 1;
const RENEW: u8 = 2;
const LEASE: u8 = 3;
const FORGET: u8 = 4;

/// Timing parameters of [`CoordinatorMembership`] (seconds).
#[derive(Clone, Debug)]
pub struct CoordinatorConfig {
    /// A worker is declared dead this long after its last `Alive`.
    pub lease: f64,
    /// Worker renewal period; must be in `(0, lease)`.
    pub renew_every: f64,
    /// Worker `Join` retry period until answered; must be positive.
    pub join_retry: f64,
    /// How long a dead record is kept; must be positive.
    pub dead_ttl: f64,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        CoordinatorConfig { lease: 3.0, renew_every: 1.0, join_retry: 1.0, dead_ttl: 300.0 }
    }
}

pub struct CoordinatorMembership {
    me: NodeId,
    coordinator: NodeId,
    cfg: CoordinatorConfig,
    members: OrdMap<NodeId, Member>,
    live: NodeSet,
    neighbors: NodeSet,
    links: NodeSet,
    version: u64,
    joined: bool,
    leaving: bool,
}

impl CoordinatorMembership {
    /// Registry membership for the node described by `info`. The node whose
    /// id equals `coordinator` holds the registry; every other node is a
    /// worker that registers with it. Panics if `cfg.renew_every` is not in
    /// `(0, cfg.lease)` or `join_retry`/`dead_ttl` are not positive.
    pub fn new(info: &NodeInfo, coordinator: NodeId, cfg: CoordinatorConfig) -> CoordinatorMembership {
        assert!(
            0.0 < cfg.renew_every && cfg.renew_every < cfg.lease,
            "renew_every must be positive and shorter than lease"
        );
        assert!(cfg.join_retry > 0.0 && cfg.dead_ttl > 0.0, "join_retry and dead_ttl must be positive");
        let me = info.spec.node_id;
        let mut m = CoordinatorMembership {
            me,
            coordinator,
            cfg,
            members: ord_map(),
            live: ord_set(),
            neighbors: ord_set(),
            links: ord_set(),
            version: 0,
            joined: false,
            leaving: false,
        };
        let mut mine = Member::new(me, info.incarnation);
        mine.address = info.address.as_deref().map(Arc::from);
        m.put(mine);
        if !m.is_coordinator() {
            m.put(Member::new(coordinator, 0));
        }
        m
    }

    pub fn is_coordinator(&self) -> bool {
        self.me == self.coordinator
    }

    /// Store a record and keep the cached sets in step.
    fn put(&mut self, member: Member) {
        let id = member.node_id;
        if member.live() {
            self.live.insert(id);
            if id != self.me {
                self.neighbors.insert(id);
            }
        } else {
            self.live.swap_remove(&id);
            self.neighbors.swap_remove(&id);
        }
        self.members.insert(id, member);
    }

    fn remove(&mut self, id: NodeId) {
        self.members.swap_remove(&id);
        self.live.swap_remove(&id);
        self.neighbors.swap_remove(&id);
    }

    fn mine(&self) -> Member {
        self.members[&self.me].clone()
    }

    fn timer(kind: u8, node: NodeId) -> TimerKey {
        TimerKey::with(kind, node.0 as u64)
    }

    fn worker(&mut self, event: &Event, out: &mut Vec<Action>) {
        match event {
            Event::Boot if !self.joined => self.send_join(out),
            Event::TimerFired(k) if k.kind == JOIN && !self.joined => self.send_join(out),
            Event::Received { msg: Message::JoinReply(_), .. } => {
                out.push(Action::send(self.me, ReportStatus {}));
                if !self.joined && !self.leaving {
                    self.joined = true;
                    out.push(Action::cancel_timer(TimerKey::local(JOIN)));
                    out.push(Action::set_timer(TimerKey::local(RENEW), self.cfg.renew_every));
                }
            }
            Event::TimerFired(k) if k.kind == RENEW && !self.leaving => {
                out.push(Action::send(self.coordinator, Alive { member: self.mine() }));
                out.push(Action::send(self.me, ReportStatus {}));
                out.push(Action::set_timer(TimerKey::local(RENEW), self.cfg.renew_every));
            }
            Event::Leave if !self.leaving => {
                self.leaving = true;
                let mut left = self.mine();
                left.state = MemberState::Left;
                self.put(left.clone());
                self.version += 1;
                out.push(Action::send(self.coordinator, Alive { member: left }));
                out.push(Action::cancel_timer(TimerKey::local(RENEW)));
                out.push(Action::cancel_timer(TimerKey::local(JOIN)));
            }
            _ => {}
        }
    }

    fn send_join(&self, out: &mut Vec<Action>) {
        out.push(Action::send(self.coordinator, Join { member: self.mine() }));
        out.push(Action::set_timer(TimerKey::local(JOIN), self.cfg.join_retry));
    }

    fn coordinator_side(&mut self, event: &Event, out: &mut Vec<Action>) {
        match event {
            Event::Received { sender, msg: Message::Join(Join { member }) } if member.node_id == *sender => {
                self.register(member, out);
                self.reply(*sender, out);
            }
            Event::Received { sender, msg: Message::Alive(Alive { member }) } if member.node_id == *sender => {
                let old = self.members.get(sender).cloned();
                if member.state == MemberState::Left {
                    if matches!(&old, Some(o) if o.boot > member.boot) {
                        return; // about an earlier life
                    }
                    out.push(Action::cancel_timer(Self::timer(LEASE, *sender)));
                    self.change(member.clone(), out);
                    return;
                }
                self.register(member, out);
                if old.as_ref().map_or(true, |o| !o.live() || member.boot > o.boot) {
                    self.reply(*sender, out);
                }
            }
            Event::TimerFired(k) if k.kind == LEASE => {
                let id = NodeId(k.a as u32);
                if let Some(m) = self.members.get(&id) {
                    if m.live() {
                        let mut dead = m.clone();
                        dead.state = MemberState::Dead;
                        self.change(dead, out);
                    }
                }
            }
            Event::TimerFired(k) if k.kind == FORGET => {
                let id = NodeId(k.a as u32);
                if matches!(self.members.get(&id), Some(m) if m.state == MemberState::Dead) {
                    self.remove(id);
                    self.version += 1;
                }
            }
            _ => {}
        }
    }

    /// Record that `member` is alive and (re)start its lease.
    fn register(&mut self, member: &Member, out: &mut Vec<Action>) {
        let old = self.members.get(&member.node_id).cloned();
        if matches!(&old, Some(o) if o.boot > member.boot) {
            return; // a delayed message from before a restart
        }
        out.push(Action::set_timer(Self::timer(LEASE, member.node_id), self.cfg.lease));
        match old {
            None => self.change_alive(member, out),
            Some(o) if member.boot > o.boot => self.change_alive(member, out),
            Some(o) if !o.live() => {
                // The registry is the only view, so it can simply take a node
                // it wrongly thought dead back, at a higher refute number.
                let mut back = o;
                back.refute += 1;
                back.state = MemberState::Alive;
                self.change(back, out);
            }
            Some(_) => {}
        }
    }

    fn change_alive(&mut self, member: &Member, out: &mut Vec<Action>) {
        let mut m = member.clone();
        m.state = MemberState::Alive;
        self.change(m, out);
    }

    fn change(&mut self, member: Member, out: &mut Vec<Action>) {
        let id = member.node_id;
        let state = member.state;
        self.put(member.clone());
        self.version += 1;
        out.push(Action::send(self.me, MembershipChanged { changes: vec![member] }));
        match state {
            MemberState::Left => {
                self.remove(id);
                out.push(Action::cancel_timer(Self::timer(FORGET, id)));
            }
            MemberState::Dead => out.push(Action::set_timer(Self::timer(FORGET, id), self.cfg.dead_ttl)),
            _ => out.push(Action::cancel_timer(Self::timer(FORGET, id))),
        }
    }

    fn reply(&self, to: NodeId, out: &mut Vec<Action>) {
        out.push(Action::send(to, JoinReply { members: vec![self.mine()] }));
    }
}

impl Component for CoordinatorMembership {
    fn accepts(&self) -> &'static [EventKind] {
        &[
            EventKind::Msg(MsgKind::Join),
            EventKind::Msg(MsgKind::JoinReply),
            EventKind::Msg(MsgKind::Alive),
        ]
    }

    fn handle(&mut self, event: &Event, _now: f64, _ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if self.is_coordinator() {
            self.coordinator_side(event, out);
        } else {
            self.worker(event, out);
        }
    }
}

impl MembershipRole for CoordinatorMembership {
    fn view_len(&self) -> usize {
        self.members.len()
    }
    fn member(&self, id: NodeId) -> Option<&Member> {
        self.members.get(&id)
    }
    fn view_version(&self) -> u64 {
        self.version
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
    fn members(&self) -> Vec<&Member> {
        self.members.values().collect()
    }
    fn address_hints(&self) -> Vec<NodeId> {
        vec![self.coordinator]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::info;
    use crate::types::NodeSpec;

    fn id(s: &str) -> NodeId {
        NodeId::new(s)
    }

    fn registry(node: &str, incarnation: u64, cfg: CoordinatorConfig) -> (CoordinatorMembership, NodeInfo) {
        let mut i = info(NodeSpec::new(id(node), vec![]));
        i.incarnation = incarnation;
        (CoordinatorMembership::new(&i, id("coord"), cfg), i)
    }

    fn feed(m: &mut CoordinatorMembership, i: &NodeInfo, e: Event) -> Vec<Action> {
        let mut out = Vec::new();
        m.handle(&e, 0.0, &i.ctx(None, None), &mut out);
        out
    }

    fn recv(sender: &str, msg: impl Into<Message>) -> Event {
        Event::Received { sender: id(sender), msg: msg.into() }
    }

    fn mem(node: &str, boot: u64) -> Member {
        Member::new(id(node), boot)
    }

    fn mem_state(node: &str, boot: u64, state: MemberState) -> Member {
        Member { state, ..mem(node, boot) }
    }

    fn sent(actions: &[Action], kind: MsgKind) -> Vec<(NodeId, Message)> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { to, msg } if msg.kind() == kind => Some((*to, msg.clone())),
                _ => None,
            })
            .collect()
    }

    fn has_timer(actions: &[Action], key: TimerKey, delay: f64) -> bool {
        actions.iter().any(|a| matches!(a, Action::SetTimer { key: k, delay: d } if *k == key && *d == delay))
    }

    fn live_names(m: &CoordinatorMembership) -> Vec<&'static str> {
        let mut v: Vec<_> = m.live().iter().map(|n| n.name()).collect();
        v.sort();
        v
    }

    fn timer(kind: u8, node: &str) -> TimerKey {
        TimerKey::with(kind, id(node).0 as u64)
    }

    #[test]
    fn worker_joins_until_answered_then_renews_and_reports() {
        let (mut w, i) = registry("w", 1, CoordinatorConfig::default());
        let a = feed(&mut w, &i, Event::Boot);
        let joins = sent(&a, MsgKind::Join);
        assert_eq!(joins.len(), 1);
        assert_eq!(joins[0].0, id("coord"));
        match &joins[0].1 {
            Message::Join(j) => assert_eq!(j.member, mem("w", 1)),
            _ => unreachable!(),
        }
        let a = feed(&mut w, &i, Event::TimerFired(TimerKey::local(JOIN)));
        assert_eq!(sent(&a, MsgKind::Join).len(), 1);
        let a = feed(&mut w, &i, recv("coord", JoinReply { members: vec![mem("coord", 1)] }));
        assert_eq!(sent(&a, MsgKind::ReportStatus).len(), 1);
        assert!(has_timer(&a, TimerKey::local(RENEW), 1.0));
        assert!(feed(&mut w, &i, Event::TimerFired(TimerKey::local(JOIN))).is_empty());
        let a = feed(&mut w, &i, Event::TimerFired(TimerKey::local(RENEW)));
        match &sent(&a, MsgKind::Alive)[..] {
            [(_, Message::Alive(al))] => assert_eq!(al.member, mem("w", 1)),
            _ => panic!("expected one Alive"),
        }
        assert_eq!(sent(&a, MsgKind::ReportStatus).len(), 1);
        let a = feed(&mut w, &i, Event::Leave);
        match &sent(&a, MsgKind::Alive)[..] {
            [(_, Message::Alive(al))] => assert_eq!(al.member.state, MemberState::Left),
            _ => panic!("expected one Alive"),
        }
        assert!(feed(&mut w, &i, Event::TimerFired(TimerKey::local(RENEW))).is_empty());
        assert!(!w.live().contains(&id("w")));
        assert_eq!(w.neighbors().len(), 1);
    }

    #[test]
    fn worker_view_holds_itself_and_the_coordinator() {
        let (w, _) = registry("w", 1, CoordinatorConfig::default());
        assert_eq!(w.view_len(), 2);
        assert_eq!(live_names(&w), vec!["coord", "w"]);
        assert_eq!(w.neighbors().iter().copied().collect::<Vec<_>>(), vec![id("coord")]);
        assert!(w.links().is_empty());
    }

    #[test]
    fn coordinator_registers_expires_and_takes_back() {
        let (mut c, i) = registry("coord", 1, CoordinatorConfig::default());
        feed(&mut c, &i, Event::Boot);
        let a = feed(&mut c, &i, recv("w", Join { member: mem("w", 1) }));
        assert_eq!(sent(&a, MsgKind::JoinReply).len(), 1);
        assert!(has_timer(&a, timer(LEASE, "w"), 3.0));
        assert_eq!(live_names(&c), vec!["coord", "w"]);
        // Renewals restart the lease without a reply.
        let a = feed(&mut c, &i, recv("w", Alive { member: mem("w", 1) }));
        assert!(sent(&a, MsgKind::JoinReply).is_empty());
        let a = feed(&mut c, &i, Event::TimerFired(timer(LEASE, "w")));
        match &sent(&a, MsgKind::MembershipChanged)[..] {
            [(to, Message::MembershipChanged(mc))] => {
                assert_eq!(*to, id("coord"));
                assert_eq!(mc.changes[0].state, MemberState::Dead);
            }
            _ => panic!("expected MembershipChanged"),
        }
        assert!(has_timer(&a, timer(FORGET, "w"), 300.0));
        assert_eq!(live_names(&c), vec!["coord"]);
        // A late renewal brings it back, and it is asked to report again.
        let a = feed(&mut c, &i, recv("w", Alive { member: mem("w", 1) }));
        assert_eq!(sent(&a, MsgKind::JoinReply).len(), 1);
        assert_eq!(c.member(id("w")), Some(&Member { refute: 1, ..mem("w", 1) }));
        // A restart, then a delayed message from the earlier life.
        feed(&mut c, &i, recv("w", Alive { member: mem("w", 2) }));
        feed(&mut c, &i, recv("w", Alive { member: mem_state("w", 1, MemberState::Left) }));
        let w = c.member(id("w")).unwrap();
        assert!(w.boot == 2 && w.live());
        feed(&mut c, &i, recv("w", Alive { member: mem_state("w", 2, MemberState::Left) }));
        assert_eq!(live_names(&c), vec!["coord"]);
        // Records about other nodes are ignored.
        assert!(feed(&mut c, &i, recv("x", Join { member: mem("w", 9) })).is_empty());
    }

    #[test]
    fn coordinator_forgets_departed_workers_at_once_and_dead_ones_later() {
        let cfg = CoordinatorConfig { dead_ttl: 60.0, ..Default::default() };
        let (mut c, i) = registry("coord", 1, cfg);
        feed(&mut c, &i, Event::Boot);
        for w in ["a", "b"] {
            feed(&mut c, &i, recv(w, Join { member: mem(w, 1) }));
        }
        // A departure still reaches the scheduler, but leaves no record.
        let a = feed(&mut c, &i, recv("a", Alive { member: mem_state("a", 1, MemberState::Left) }));
        match &sent(&a, MsgKind::MembershipChanged)[..] {
            [(_, Message::MembershipChanged(mc))] => assert_eq!(mc.changes[0].state, MemberState::Left),
            _ => panic!("expected MembershipChanged"),
        }
        assert!(c.member(id("a")).is_none());
        // A death is kept for dead_ttl, then forgotten.
        let a = feed(&mut c, &i, Event::TimerFired(timer(LEASE, "b")));
        assert!(has_timer(&a, timer(FORGET, "b"), 60.0));
        feed(&mut c, &i, Event::TimerFired(timer(FORGET, "b")));
        assert_eq!(c.view_len(), 1);
        assert!(c.member(id("coord")).is_some());
        // A forgotten worker that returns registers again.
        let a = feed(&mut c, &i, recv("b", Alive { member: mem("b", 1) }));
        assert_eq!(sent(&a, MsgKind::JoinReply).len(), 1);
        assert_eq!(live_names(&c), vec!["b", "coord"]);
        // A forget timer for a record that came back is ignored.
        feed(&mut c, &i, Event::TimerFired(timer(FORGET, "b")));
        assert!(c.member(id("b")).is_some());
    }

    #[test]
    fn view_version_increases_on_change() {
        let (mut c, i) = registry("coord", 1, CoordinatorConfig::default());
        let v0 = c.view_version();
        feed(&mut c, &i, recv("w", Join { member: mem("w", 1) }));
        assert!(c.view_version() > v0);
    }

    #[test]
    #[should_panic]
    fn renew_must_be_shorter_than_lease() {
        let cfg = CoordinatorConfig { renew_every: 3.0, ..Default::default() };
        registry("w", 1, cfg);
    }
}
