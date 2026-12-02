//! Sampling dissemination: probe a few random neighbors when asked, keep no
//! view (mirrors `torchsched/dissemination/sampling.py`).

use std::sync::Arc;

use super::gained_capacity;
use crate::interfaces::{Component, Ctx, DisseminationRole};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::{NodeId, RequestId, Tag};
use crate::types::messages::{CapacityAvailable, LookupReply, Message, MsgKind, ProbeReply, ProbeRequest};
use crate::node::NodeInfo;
use crate::types::Status;
use crate::util::{FxMap, Rng};

const KIND_PROBE_TIMEOUT: u8 = 0;

struct Probe {
    id: RequestId,
    peer: NodeId,
    pending: bool,
    reply: Option<Arc<Status>>,
}

struct Lookup {
    requester: NodeId,
    /// In sampled order.
    probes: Vec<Probe>,
    waiting: usize,
}

/// Sparrow-style discovery: no standing view of other nodes.
///
/// For each lookup, probe `sample_size - 1` neighbors chosen at random (all
/// of them if there are fewer), and answer with this node's own status
/// followed by the probe replies in sampled order. The answer goes out when
/// every probe has replied, or after `probe_timeout` seconds with whatever
/// has arrived. Probes from other nodes are answered with this node's worker
/// status. A node's own freed GPUs trigger `CapacityAvailable`.
pub struct SamplingDissemination {
    sample_size: usize,
    probe_timeout: f64,
    incarnation: u64,
    node: NodeId,
    lookups: FxMap<RequestId, Lookup>,
    /// probe id -> (lookup id, index into the lookup's probes)
    probe_owner: FxMap<RequestId, (RequestId, usize)>,
    own: Option<Arc<Status>>,
    rng: Rng,
    next_id: u64,
    scratch: Vec<NodeId>,
}

impl SamplingDissemination {
    /// `sample_size` (>= 1) counts this node itself, so `sample_size - 1`
    /// neighbors are probed per lookup; `probe_timeout` (> 0, Python default
    /// 1.0) seconds bounds the wait. Panics on invalid arguments.
    pub fn new(info: &NodeInfo, sample_size: usize, probe_timeout: f64) -> Self {
        assert!(sample_size >= 1, "sample_size must be at least 1 (this node itself)");
        assert!(probe_timeout > 0.0, "probe_timeout must be positive");
        SamplingDissemination {
            sample_size,
            probe_timeout,
            incarnation: info.incarnation,
            node: info.spec.node_id,
            lookups: FxMap::default(),
            probe_owner: FxMap::default(),
            own: None,
            rng: Rng::seeded(info.seed, &[info.spec.node_id.hash(), info.incarnation], "sample"),
            next_id: 0,
            scratch: Vec::new(),
        }
    }

    fn timer(lookup_id: RequestId) -> TimerKey {
        TimerKey::with2(KIND_PROBE_TIMEOUT, lookup_id.node.0 as u64, lookup_id.n)
    }

    fn start_lookup(&mut self, requester: NodeId, lookup_id: RequestId, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let neighbors = ctx.neighbors();
        let k = (self.sample_size - 1).min(neighbors.len());
        let mut pool = std::mem::take(&mut self.scratch);
        pool.clear();
        pool.extend(neighbors.iter().copied());
        // Partial Fisher-Yates: the first k entries are a uniform sample.
        for i in 0..k {
            let j = i + self.rng.below(pool.len() - i);
            pool.swap(i, j);
        }
        let mut probes = Vec::with_capacity(k);
        for (idx, &peer) in pool[..k].iter().enumerate() {
            self.next_id += 1;
            let id = Tag::new(self.node, (self.incarnation << 40) | self.next_id);
            self.probe_owner.insert(id, (lookup_id, idx));
            probes.push(Probe { id, peer, pending: true, reply: None });
        }
        self.scratch = pool;
        if k == 0 {
            self.lookups.insert(lookup_id, Lookup { requester, probes, waiting: 0 });
            self.finish(lookup_id, now, ctx, out);
            return;
        }
        out.push(Action::set_timer(Self::timer(lookup_id), self.probe_timeout));
        for p in &probes {
            out.push(Action::send(p.peer, ProbeRequest { request_id: p.id }));
        }
        let waiting = probes.len();
        self.lookups.insert(lookup_id, Lookup { requester, probes, waiting });
    }

    fn probe_replied(&mut self, request_id: RequestId, status: &Arc<Status>, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        // Late reply for a lookup that already finished: ignore.
        let Some((lookup_id, idx)) = self.probe_owner.remove(&request_id) else { return };
        let Some(lookup) = self.lookups.get_mut(&lookup_id) else { return };
        let probe = &mut lookup.probes[idx];
        probe.pending = false;
        if status.node_id() == probe.peer {
            probe.reply = Some(status.clone());
        }
        lookup.waiting -= 1;
        if lookup.waiting == 0 {
            out.push(Action::cancel_timer(Self::timer(lookup_id)));
            self.finish(lookup_id, now, ctx, out);
        }
    }

    fn finish(&mut self, lookup_id: RequestId, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let Some(lookup) = self.lookups.remove(&lookup_id) else { return };
        let mut candidates = Vec::with_capacity(1 + lookup.probes.len());
        if let Some(own) = ctx.local_status(now) {
            candidates.push(own);
        }
        for p in lookup.probes {
            if p.pending {
                self.probe_owner.remove(&p.id);
            }
            if let Some(s) = p.reply {
                candidates.push(s);
            }
        }
        out.push(Action::send(lookup.requester, LookupReply { lookup_id, candidates }));
    }
}

impl Component for SamplingDissemination {
    fn accepts(&self) -> &'static [EventKind] {
        &[
            EventKind::Msg(MsgKind::LookupRequest),
            EventKind::Msg(MsgKind::ProbeRequest),
            EventKind::Msg(MsgKind::ProbeReply),
            EventKind::Msg(MsgKind::StatusChanged),
        ]
    }

    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        match event {
            Event::Boot => self.own = ctx.local_status(now),
            Event::Received { sender, msg } => match msg {
                Message::LookupRequest(m) => self.start_lookup(*sender, m.lookup_id, now, ctx, out),
                Message::ProbeRequest(m) => {
                    if let Some(status) = ctx.local_status(now) {
                        out.push(Action::send(*sender, ProbeReply { request_id: m.request_id, status }));
                    }
                }
                Message::ProbeReply(m) => self.probe_replied(m.request_id, &m.status, now, ctx, out),
                Message::StatusChanged(m) => {
                    let gained = gained_capacity(self.own.as_deref(), &m.status);
                    self.own = Some(m.status.clone());
                    if gained {
                        out.push(Action::send(ctx.node_id(), CapacityAvailable {}));
                    }
                }
                _ => {}
            },
            Event::TimerFired(key) if key.kind == KIND_PROBE_TIMEOUT => {
                self.finish(Tag::new(NodeId(key.a as u32), key.b), now, ctx, out)
            }
            _ => {}
        }
    }
}

impl DisseminationRole for SamplingDissemination {}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::types::messages::{LookupRequest, StatusChanged};
    use crate::testkit::{info, StubMembership};

    fn nid(s: &str) -> NodeId {
        NodeId::new(s)
    }

    struct Rig {
        info: NodeInfo,
        mem: StubMembership,
        worker: StubWorker,
        d: SamplingDissemination,
    }

    fn rig(neighbors: &[&str], sample_size: usize, seed: u64) -> Rig {
        let mut inf = info(spec("a"));
        inf.seed = seed;
        inf.incarnation = 1;
        let ns: Vec<NodeId> = neighbors.iter().map(|n| nid(n)).collect();
        let mut r = Rig {
            d: SamplingDissemination::new(&inf, sample_size, 0.5),
            mem: StubMembership::new(&ns, &ns),
            worker: StubWorker(Status {
                spec: spec("a"),
                free_gpus: vec![2],
                incarnation: 1,
                version: 1,
                observed_at: 0.0,
            }),
            info: inf,
        };
        r.send(Event::Boot, 0.0);
        r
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
        fn lookup(&mut self, n: u64, now: f64) -> Vec<Action> {
            self.recv("a", LookupRequest { lookup_id: Tag::new(nid("a"), n) }, now)
        }
    }

    fn probes(a: &[Action]) -> Vec<(NodeId, RequestId)> {
        a.iter()
            .filter_map(|x| match x {
                Action::Send { to, msg: Message::ProbeRequest(p) } => Some((*to, p.request_id)),
                _ => None,
            })
            .collect()
    }
    fn replies(a: &[Action]) -> Vec<Vec<Arc<Status>>> {
        a.iter()
            .filter_map(|x| match x {
                Action::Send { msg: Message::LookupReply(l), .. } => Some(l.candidates.clone()),
                _ => None,
            })
            .collect()
    }
    fn names(v: &[Arc<Status>]) -> Vec<NodeId> {
        v.iter().map(|s| s.node_id()).collect()
    }
    fn probe_reply(id: RequestId, s: Arc<Status>) -> ProbeReply {
        ProbeReply { request_id: id, status: s }
    }

    #[test]
    fn lookup_probes_a_sample_and_answers_when_all_reply() {
        let mut r = rig(&["b", "c", "d"], 3, 0);
        let actions = r.lookup(1, 0.0);
        let sent = probes(&actions);
        assert_eq!(sent.len(), 2);
        assert_ne!(sent[0].0, sent[1].0);
        assert!(actions.iter().any(|a| matches!(a, Action::SetTimer { delay, .. } if *delay == 0.5)));
        assert!(replies(&actions).is_empty());
        let (first, second) = (sent[0], sent[1]);
        let out = r.recv(first.0.name(), probe_reply(first.1, record(first.0.name(), 1, 2, 0.0, 1)), 0.1);
        assert!(out.is_empty());
        let out = r.recv(second.0.name(), probe_reply(second.1, record(second.0.name(), 1, 0, 0.0, 1)), 0.1);
        let rs = replies(&out);
        assert_eq!(rs.len(), 1);
        assert!(out.iter().any(|a| matches!(a, Action::CancelTimer { .. })));
        assert_eq!(names(&rs[0]), [nid("a"), first.0, second.0]);
        assert_eq!(rs[0][2].free_gpus, [0]);
    }

    #[test]
    fn sample_is_seeded_and_varies_between_lookups() {
        let sampled = |seed| {
            let mut r = rig(&["b", "c", "d", "e", "f", "g"], 2, seed);
            (0..12).map(|i| probes(&r.lookup(i, 0.0))[0].0).collect::<Vec<_>>()
        };
        assert_eq!(sampled(1), sampled(1));
        let s = sampled(1);
        assert!(s.iter().any(|x| *x != s[0]));
    }

    #[test]
    fn timeout_answers_with_the_replies_that_arrived() {
        let mut r = rig(&["b", "c", "d"], 3, 0);
        let sent = probes(&r.lookup(1, 0.0));
        let (first, second) = (sent[0], sent[1]);
        r.recv(first.0.name(), probe_reply(first.1, record(first.0.name(), 1, 2, 0.0, 1)), 0.1);
        let out = r.send(Event::TimerFired(SamplingDissemination::timer(Tag::new(nid("a"), 1))), 0.5);
        let rs = replies(&out);
        assert_eq!(names(&rs[0]), [nid("a"), first.0]);
        let late = r.recv(second.0.name(), probe_reply(second.1, record(second.0.name(), 1, 2, 0.0, 1)), 0.6);
        assert!(late.is_empty());
    }

    #[test]
    fn reply_about_a_different_node_is_not_used() {
        let mut r = rig(&["b", "c", "d"], 2, 0);
        let sent = probes(&r.lookup(1, 0.0));
        assert_eq!(sent.len(), 1);
        let out = r.recv(sent[0].0.name(), probe_reply(sent[0].1, record("zz", 1, 2, 0.0, 1)), 0.1);
        assert_eq!(names(&replies(&out)[0]), [nid("a")]);
    }

    #[test]
    fn no_peers_to_probe_answers_immediately_with_own_status() {
        for mut r in [rig(&[], 3, 0), rig(&["b", "c", "d"], 1, 0)] {
            let out = r.lookup(1, 0.0);
            assert!(probes(&out).is_empty());
            assert_eq!(names(&replies(&out)[0]), [nid("a")]);
        }
    }

    #[test]
    fn probes_are_answered_with_this_workers_status() {
        let mut r = rig(&["b", "c", "d"], 3, 0);
        let id = Tag::new(nid("b"), 9);
        let out = r.recv("b", ProbeRequest { request_id: id }, 2.0);
        match &out[..] {
            [Action::Send { to, msg: Message::ProbeReply(p) }] => {
                assert_eq!(*to, nid("b"));
                assert_eq!(p.request_id, id);
                assert_eq!(p.status.observed_at, 2.0);
                assert_eq!(p.status.node_id(), nid("a"));
            }
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn own_freed_gpus_notify_the_scheduler() {
        let mut r = rig(&["b", "c", "d"], 3, 0);
        let cap = |a: &[Action]| a.iter().any(|x| matches!(x, Action::Send { msg: Message::CapacityAvailable(_), .. }));
        assert!(!cap(&r.recv("a", StatusChanged { status: record("a", 2, 0, 1.0, 1) }, 1.0)));
        assert!(cap(&r.recv("a", StatusChanged { status: record("a", 3, 2, 2.0, 1) }, 2.0)));
    }
}
