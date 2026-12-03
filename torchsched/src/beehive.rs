//! Beehive's local-first, reservation-probing scheduling strategy.
//!
//! One placement attempt at a time. The attempt first reserves on the local
//! worker; if that is rejected it asks `probe_count` random neighbors for a
//! temporary grant, waits for all answers or `probe_timeout`, keeps the
//! first grant (in probe order) and releases the others. A job nobody could
//! take waits `route_wait` seconds since it arrived, then is forwarded to a
//! random unvisited neighbor ([`BeeForwarding`]) or, with cells, across
//! cells ([`BeeCellForwarding`]).
//!
//! # Constructing
//!
//! ```ignore
//! let sched = BeehiveScheduler::new(&info, BeehiveConfig { probe_count: 2, ..Default::default() })?;
//! node.scheduler = Some(Box::new(sched));
//! ```
//!
//! `new` fails on invalid settings. `cells: None` selects plain
//! [`BeeForwarding`]; `cell_hops: None` walks a cell until it is used up
//! (`clusters` supplies `Some(2)` by default). The placement policy is
//! `FirstFit::new(false)`.
//!
//! Node wiring: the scheduler claims everything `Scheduler` does plus
//! `ReleaseReply`, and sends `ReserveRequest` to its own node (so the node
//! needs a worker to answer the local attempt) and `ReleaseRequest` to
//! neighbors. It never sends `LookupRequest`. Timer kinds: 4 (probe
//! timeout, arg = job id) and 5 (route wait, arg = job id); retransmit kind
//! `RT_RELEASE`.

use std::sync::Arc;

use crate::interfaces::{Component, Ctx, ForwardingPolicy, NodeSet, SchedulerRole};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::{JobId, NodeId, RequestId, ReservationId};
use crate::types::messages::*;
use crate::types::metrics::Metric;
use crate::node::NodeInfo;
use crate::placement::first_fit::FirstFit;
use crate::retransmit::RtKey;
use crate::scheduler::{
    Hooks, Phase, Scheduler, SchedulerConfig, State, RT_FORWARD, RT_RELEASE,
};
use crate::forwarding::cells::CellCrossing;
use crate::types::Job;
use crate::util::{ord_map, ord_set, FxMap, FxSet, OrdMap, OrdSet, Rng};

pub const T_BEE_PROBE: u8 = 4;
pub const T_BEE_ROUTE: u8 = 5;

// ==================================================
// Forwarding
// ==================================================

/// A random unvisited live neighbor, until `max_hops` hops in all.
pub struct BeeForwarding {
    rng: Rng,
    pub max_hops: usize,
}

impl BeeForwarding {
    pub fn new(rng: Rng, max_hops: usize) -> BeeForwarding {
        BeeForwarding { rng, max_hops }
    }

    fn pick(&mut self, visited: &[NodeId], neighbors: &NodeSet, live: &NodeSet) -> Option<NodeId> {
        if visited.len() - 1 >= self.max_hops {
            return None;
        }
        let mut choices: Vec<NodeId> =
            neighbors.iter().copied().filter(|n| live.contains(n) && !visited.contains(n)).collect();
        choices.sort_by(|a, b| a.name().cmp(b.name()));
        if choices.is_empty() {
            None
        } else {
            Some(*self.rng.choice(&choices))
        }
    }
}

impl ForwardingPolicy for BeeForwarding {
    fn name(&self) -> &'static str {
        "beehive"
    }
    fn next_hop(
        &mut self,
        _job: &Job,
        visited: &[NodeId],
        neighbors: &NodeSet,
        live: &NodeSet,
        _links: &NodeSet,
    ) -> Option<NodeId> {
        self.pick(visited, neighbors, live)
    }
}

/// `BeeForwarding` within a cell, for at most `within_hops` hops in each
/// cell (`None`: until the job has tried everyone there). Then the job goes
/// to a random contact in a linked cell it has not visited, until
/// `max_hops` in all.
pub struct BeeCellForwarding {
    base: BeeForwarding,
    pub within_hops: Option<usize>,
    crossing: CellCrossing,
}

impl BeeCellForwarding {
    /// `cells` must be positive (`Err` otherwise).
    pub fn new(
        rng: Rng,
        max_hops: usize,
        cells: usize,
        seed: u64,
        within_hops: Option<usize>,
    ) -> Result<BeeCellForwarding, String> {
        if cells < 1 {
            return Err("cells must be positive".into());
        }
        Ok(BeeCellForwarding {
            base: BeeForwarding::new(rng, max_hops),
            within_hops,
            crossing: CellCrossing::new(cells, seed),
        })
    }
}

impl ForwardingPolicy for BeeCellForwarding {
    fn name(&self) -> &'static str {
        "beehive-cells"
    }
    fn next_hop(
        &mut self,
        _job: &Job,
        visited: &[NodeId],
        neighbors: &NodeSet,
        live: &NodeSet,
        links: &NodeSet,
    ) -> Option<NodeId> {
        if visited.len() - 1 >= self.base.max_hops {
            return None;
        }
        let allowed = match self.within_hops {
            None => true,
            Some(limit) => self.crossing.hops_in_cell(visited) < limit,
        };
        if allowed {
            if let Some(hop) = self.base.pick(visited, neighbors, live) {
                return Some(hop);
            }
        }
        self.crossing.next_hop(visited, links)
    }
}

// ==================================================
// Scheduler
// ==================================================

/// One placement attempt: the local reservation, then the neighbor probes.
struct Attempt {
    job_id: JobId,
    /// Requests still unanswered, and who they went to.
    requests: OrdMap<RequestId, NodeId>,
    /// Grants received, in arrival order: (request, (sender, reply)).
    grants: Vec<(RequestId, (NodeId, ReserveReply))>,
    peers: Vec<NodeId>,
    local: bool,
}

/// Beehive state living beside the base `State`.
pub struct BeeHooks {
    probe_count: usize,
    probe_timeout: f64,
    route_wait: f64,
    rng: Rng,
    attempt: Option<Attempt>,
    request_jobs: FxMap<RequestId, JobId>,
    blocked: OrdSet<JobId>,
    route_pending: OrdSet<JobId>,
    arrived: FxMap<JobId, f64>,
}

fn probe_key(job_id: JobId) -> TimerKey {
    TimerKey::with(T_BEE_PROBE, job_id.0 as u64)
}
fn route_key(job_id: JobId) -> TimerKey {
    TimerKey::with(T_BEE_ROUTE, job_id.0 as u64)
}

/// Ask `sender` to drop an unselected grant (resent until acknowledged).
fn release_grant(st: &mut State, sender: NodeId, reservation_id: ReservationId, out: &mut Vec<Action>) {
    let key = RtKey::tag(RT_RELEASE, reservation_id);
    if st.outbox.contains(&key) {
        return;
    }
    st.outbox.send(key, sender, ReleaseRequest { reservation_id }.into(), out);
}

impl BeeHooks {
    fn cancel_attempt(&mut self, st: &mut State, out: &mut Vec<Action>) {
        let Some(attempt) = self.attempt.take() else { return };
        self.request_jobs.clear();
        out.push(Action::cancel_timer(probe_key(attempt.job_id)));
        for (_, (sender, reply)) in &attempt.grants {
            if let Some(r) = reply.reservation_id {
                release_grant(st, *sender, r, out);
            }
        }
    }
}

impl Hooks for BeeHooks {
    const RETRY_STEPS: bool = true;

    fn round_active(&self, _st: &State) -> bool {
        self.attempt.is_some()
    }

    fn maybe_start_round(&mut self, st: &mut State, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if st.leaving {
            st.hand_off_pending(ctx, out);
            return;
        }
        if self.attempt.is_some() || !st.dirty {
            return;
        }
        let first = st.pending_ids().into_iter().find(|id| !self.blocked.contains(id));
        let Some(job_id) = first else {
            st.dirty = false;
            return;
        };
        st.dirty = false;
        let mut attempt = Attempt { job_id, requests: ord_map(), grants: Vec::new(), peers: Vec::new(), local: true };
        st.set_phase(job_id, Phase::Reserving);
        let request_id = st.new_id();
        attempt.requests.insert(request_id, st.me);
        self.request_jobs.insert(request_id, job_id);
        self.attempt = Some(attempt);
        let job = st.jobs[&job_id].job.clone();
        out.push(Action::send(st.me, ReserveRequest { request_id, job, group: None }));
    }

    fn on_track(&mut self, st: &mut State, job_id: JobId) {
        self.arrived.insert(job_id, st.now);
        self.blocked.shift_remove(&job_id);
    }

    fn retry_job(&mut self, st: &mut State, job_id: JobId) -> bool {
        if self.route_pending.contains(&job_id) {
            return false;
        }
        self.blocked.shift_remove(&job_id);
        self.arrived.insert(job_id, st.now);
        true
    }

    fn on_job_removed(&mut self, _st: &mut State, job_id: JobId, out: &mut Vec<Action>) {
        self.arrived.remove(&job_id);
        self.blocked.shift_remove(&job_id);
        if self.route_pending.shift_remove(&job_id) {
            out.push(Action::cancel_timer(route_key(job_id)));
        }
    }

    fn stop_in_flight(&mut self, st: &mut State, job_id: JobId, out: &mut Vec<Action>) {
        if self.attempt.as_ref().map_or(false, |a| a.job_id == job_id) {
            self.cancel_attempt(st, out);
        }
    }
}

/// Construction parameters of a [`BeehiveScheduler`].
#[derive(Clone, Debug)]
pub struct BeehiveConfig {
    /// Neighbors asked for a grant (>= 1).
    pub probe_count: usize,
    /// Seconds to wait for the probe answers (> 0).
    pub probe_timeout: f64,
    /// Seconds after a job arrived before it may be forwarded (>= 0).
    pub route_wait: f64,
    /// Hop limit of the forwarding policy (>= 1).
    pub max_hops: usize,
    /// Retry timer while jobs wait (> 0).
    pub retry_interval: f64,
    /// `None` leaves lost-worker detection to membership.
    pub heartbeat_timeout: Option<f64>,
    /// Resend interval and send count of reserve/start/forward/release.
    pub request_timeout: f64,
    pub max_sends: u32,
    /// Number of cells; `Some` selects [`BeeCellForwarding`].
    pub cells: Option<usize>,
    pub cell_seed: u64,
    pub cell_hops: Option<usize>,
}

impl Default for BeehiveConfig {
    fn default() -> Self {
        BeehiveConfig {
            probe_count: 2,
            probe_timeout: 1.0,
            route_wait: 0.005,
            max_hops: 20,
            retry_interval: 0.25,
            heartbeat_timeout: Some(3.0),
            request_timeout: 1.0,
            max_sends: 5,
            cells: None,
            cell_seed: 0,
            cell_hops: None,
        }
    }
}

/// One placement attempt at a time, with temporary neighbor grants.
pub struct BeehiveScheduler {
    inner: Scheduler<BeeHooks>,
}

const ACCEPTS: &[EventKind] = &[
    EventKind::JobSubmitted,
    EventKind::Msg(MsgKind::ForwardJob),
    EventKind::Msg(MsgKind::CapacityAvailable),
    EventKind::Msg(MsgKind::LookupReply),
    EventKind::Msg(MsgKind::ReserveReply),
    EventKind::Msg(MsgKind::StartReply),
    EventKind::Msg(MsgKind::JobFinished),
    EventKind::Msg(MsgKind::ForwardAck),
    EventKind::Msg(MsgKind::Heartbeat),
    EventKind::Msg(MsgKind::MembershipChanged),
    EventKind::Msg(MsgKind::ReleaseReply),
];

impl BeehiveScheduler {
    /// See the module docs. `Err` when `probe_count < 1`,
    /// `probe_timeout <= 0`, `route_wait < 0`, `max_hops < 1`, or the
    /// retry/heartbeat/request timeouts or `cells` are not positive.
    pub fn new(info: &NodeInfo, cfg: BeehiveConfig) -> Result<BeehiveScheduler, String> {
        if cfg.probe_count < 1 || cfg.probe_timeout <= 0.0 || cfg.route_wait < 0.0 || cfg.max_hops < 1 {
            return Err("invalid Beehive probe or routing settings".into());
        }
        if cfg.retry_interval <= 0.0
            || cfg.request_timeout <= 0.0
            || cfg.max_sends < 1
            || cfg.heartbeat_timeout.map_or(false, |h| h <= 0.0)
        {
            return Err("invalid Beehive timeout settings".into());
        }
        let me = info.spec.node_id;
        let parts = [me.hash(), info.incarnation];
        let route_rng = Rng::seeded(info.seed, &parts, "beehive-route");
        let forwarding: Box<dyn ForwardingPolicy> = match cfg.cells {
            None => Box::new(BeeForwarding::new(route_rng, cfg.max_hops)),
            Some(cells) => {
                Box::new(BeeCellForwarding::new(route_rng, cfg.max_hops, cells, cfg.cell_seed, cfg.cell_hops)?)
            }
        };
        let hooks = BeeHooks {
            probe_count: cfg.probe_count,
            probe_timeout: cfg.probe_timeout,
            route_wait: cfg.route_wait,
            rng: Rng::seeded(info.seed, &parts, "beehive-probe"),
            attempt: None,
            request_jobs: FxMap::default(),
            blocked: ord_set(),
            route_pending: ord_set(),
            arrived: FxMap::default(),
        };
        let config = SchedulerConfig {
            retry_interval: Some(cfg.retry_interval),
            request_timeout: cfg.request_timeout,
            max_sends: cfg.max_sends,
            heartbeat_timeout: cfg.heartbeat_timeout,
        };
        Ok(BeehiveScheduler {
            inner: Scheduler::with_hooks(info, Box::new(FirstFit::new(false)), Some(forwarding), config, hooks),
        })
    }

    /// The job table, for tests and metrics.
    pub fn jobs(&self) -> &OrdMap<JobId, crate::scheduler::Tracked> {
        self.inner.jobs()
    }

    fn bee_reply(&mut self, sender: NodeId, reply: &ReserveReply, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let (me, inc) = (self.inner.st.me, self.inner.st.incarnation);
        // Only answers to our own Beehive requests (see `State::new_id`).
        // The incarnation fills the high 24 bits of the counter; a runtime that
        // uses boot milliseconds as the incarnation keeps only its low 24 bits.
        if reply.request_id.node != me || (reply.request_id.n >> 40) != (inc & 0xFF_FFFF) {
            return;
        }
        let rid = reply.request_id;
        let hooks = &mut self.inner.hooks;
        if hooks.attempt.as_ref().map_or(false, |a| a.grants.iter().any(|(r, _)| *r == rid)) {
            return;
        }
        let known = hooks.attempt.as_ref().map_or(false, |a| a.requests.get(&rid) == Some(&sender));
        if !known {
            if let Some(res) = reply.reservation_id {
                if reply.granted && !self.inner.st.by_reservation.contains_key(&res) {
                    release_grant(&mut self.inner.st, sender, res, out);
                }
            }
            return;
        }
        let attempt = hooks.attempt.as_mut().unwrap();
        attempt.requests.shift_remove(&rid);
        let job_id = attempt.job_id;
        let rejected = |reply: &ReserveReply| {
            Action::Observe(Metric::ReservationRejected {
                job_id,
                worker: sender,
                reason: reply.reason.unwrap_or("reservation rejected").into(),
            })
        };
        if attempt.local {
            if reply.granted && reply.reservation_id.is_some() {
                hooks.attempt = None;
                self.select(sender, reply, ctx, out);
                return;
            }
            out.push(rejected(reply));
            self.probe_neighbors(ctx, out);
            return;
        }
        if !reply.granted {
            out.push(rejected(reply));
        }
        if reply.granted && reply.reservation_id.is_some() {
            attempt.grants.push((rid, (sender, reply.clone())));
        }
        if attempt.requests.is_empty() {
            out.push(Action::cancel_timer(probe_key(job_id)));
            self.finish_probe(ctx, out);
        }
    }

    fn probe_neighbors(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let Scheduler { st, hooks } = &mut self.inner;
        let attempt = hooks.attempt.as_mut().expect("probing without an attempt");
        attempt.local = false;
        let mut candidates: Vec<NodeId> =
            ctx.neighbors().iter().copied().filter(|n| ctx.live().contains(n)).collect();
        candidates.sort_by(|a, b| a.name().cmp(b.name()));
        let k = hooks.probe_count.min(candidates.len());
        attempt.peers = hooks.rng.sample(&candidates, k);
        if attempt.peers.is_empty() {
            self.finish_probe(ctx, out);
            return;
        }
        let job = st.jobs[&attempt.job_id].job.clone();
        out.push(Action::set_timer(probe_key(attempt.job_id), hooks.probe_timeout));
        for peer in attempt.peers.clone() {
            let request_id = st.new_id();
            attempt.requests.insert(request_id, peer);
            hooks.request_jobs.insert(request_id, job.job_id);
            out.push(Action::send(peer, ReserveRequest { request_id, job: job.clone(), group: None }));
        }
    }

    fn finish_probe(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let Some(attempt) = self.inner.hooks.attempt.take() else { return };
        let Attempt { job_id, mut grants, peers, .. } = attempt;
        grants.sort_by_key(|(_, (peer, _))| peers.iter().position(|p| p == peer));
        if !grants.is_empty() {
            let mut it = grants.into_iter();
            let (_, (sender, chosen)) = it.next().unwrap();
            for (_, (peer, reply)) in it {
                if let Some(r) = reply.reservation_id {
                    release_grant(&mut self.inner.st, peer, r, out);
                }
            }
            self.select(sender, &chosen, ctx, out);
            return;
        }
        let Scheduler { st, hooks } = &mut self.inner;
        hooks.request_jobs.clear();
        if st.jobs.get(&job_id).map_or(false, |t| t.phase == Phase::Reserving) {
            st.set_phase(job_id, Phase::Pending);
            hooks.blocked.insert(job_id);
            let arrived = hooks.arrived.get(&job_id).copied().unwrap_or(st.now);
            let delay = (arrived + hooks.route_wait - st.now).max(0.0);
            hooks.route_pending.insert(job_id);
            out.push(Action::set_timer(route_key(job_id), delay));
        }
        st.dirty = true;
        self.inner.round_step_done(ctx, out);
    }

    fn select(&mut self, sender: NodeId, reply: &ReserveReply, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let Scheduler { st, hooks } = &mut self.inner;
        let job_id = *hooks.request_jobs.get(&reply.request_id).expect("grant for an unknown request");
        let usable = match (st.jobs.contains_key(&job_id), &reply.status, reply.group) {
            (true, Some(_), Some(_)) => true,
            _ => false,
        };
        if !usable {
            if let Some(r) = reply.reservation_id {
                release_grant(st, sender, r, out);
            }
            return;
        }
        hooks.request_jobs.clear();
        let group = reply.group.unwrap();
        let t = st.jobs.get_mut(&job_id).unwrap();
        t.worker = Some(sender);
        t.group = Some(group);
        t.gpu_type = Some(reply.status.as_ref().unwrap().spec.gpus[group].gpu_type);
        st.reserving.insert(reply.request_id, job_id);
        st.dirty = true;
        self.inner.reserved(sender, reply, ctx, out);
    }

    fn route(&mut self, job_id: JobId, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let Scheduler { st, hooks } = &mut self.inner;
        hooks.route_pending.shift_remove(&job_id);
        let ok = st.jobs.get(&job_id).map_or(false, |t| t.phase == Phase::Pending);
        if !hooks.blocked.contains(&job_id) || !ok {
            return;
        }
        let hop = {
            let t = &st.jobs[&job_id];
            st.forwarding.as_mut().expect("beehive always forwards").next_hop(
                &t.job,
                &t.visited,
                ctx.neighbors(),
                ctx.live(),
                ctx.links(),
            )
        };
        let Some(hop) = hop else {
            st.jobs.get_mut(&job_id).expect("checked above").lap_over = true;
            return;
        };
        hooks.blocked.shift_remove(&job_id);
        st.set_phase(job_id, Phase::Forwarding);
        let handoff = st.new_id();
        let t = st.jobs.get_mut(&job_id).unwrap();
        t.handoff_id = Some(handoff);
        let msg = ForwardJob { job: t.job.clone(), visited: t.visited.clone(), handoff_id: handoff };
        st.outbox.send(RtKey::tag(RT_FORWARD, handoff), hop, msg.into(), out);
        out.push(Action::Observe(Metric::JobForwarded { job_id, to: hop }));
    }
}

impl Component for BeehiveScheduler {
    fn accepts(&self) -> &'static [EventKind] {
        ACCEPTS
    }

    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.inner.st.now = now;
        match event {
            Event::Received { sender, msg: Message::ReserveReply(r) } => {
                self.bee_reply(*sender, r, ctx, out);
                return;
            }
            Event::Received { msg: Message::ReleaseReply(r), .. } => {
                self.inner.st.outbox.acknowledged(&RtKey::tag(RT_RELEASE, r.reservation_id), out);
                return;
            }
            Event::TimerFired(key) if key.kind == T_BEE_PROBE => {
                let job_id = JobId(key.a as u32);
                if self.inner.hooks.attempt.as_ref().map_or(false, |a| a.job_id == job_id && !a.local) {
                    self.finish_probe(ctx, out);
                }
                return;
            }
            Event::TimerFired(key) if key.kind == T_BEE_ROUTE => {
                self.route(JobId(key.a as u32), ctx, out);
                return;
            }
            Event::Leave => {
                let Scheduler { st, hooks } = &mut self.inner;
                hooks.cancel_attempt(st, out);
            }
            _ => {}
        }
        self.inner.handle(event, now, ctx, out);
    }
}

impl SchedulerRole for BeehiveScheduler {
    fn owned_jobs(&self) -> Vec<JobId> {
        self.inner.owned_jobs()
    }
}

#[allow(dead_code)]
fn _unused(_: Arc<Job>, _: FxSet<u8>) {
    let _ = ord_set::<u8>;
}

// ==================================================
// Tests
// ==================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interfaces::{DisseminationRole, WorkerRole};
    use crate::forwarding::cells::DEFAULT_CELL_HOPS;
    use crate::types::ids::GpuType;
    use crate::membership::static_::StaticMembership;
    use crate::node::Node;
    use crate::scenarios::MessageLoss;
    use crate::runtime::sim::Simulator;
    use crate::testkit::{info, StubMembership};
    use crate::topology::cell_of;
    use crate::types::{GpuGroup, NodeSpec};
    use crate::worker::{Worker, WorkerConfig};
    use std::collections::BTreeMap;

    fn n(s: &str) -> NodeId {
        NodeId::new(s)
    }
    fn spec(node: &str, kind: &str) -> NodeSpec {
        let vram = if kind == "A100" { 80.0 } else { 48.0 };
        NodeSpec::new(n(node), vec![GpuGroup { gpu_type: GpuType::new(kind), count: 2, vram_gb: vram }])
    }
    fn job(id: &str, vram: f64, rt: f64) -> Arc<Job> {
        Arc::new(Job { job_id: JobId::new(id), gpu_count: 1, min_vram_gb: vram, runtime_by_gpu: vec![(GpuType::new("A100"), rt)], gpus_by_type: Vec::new() })
    }

    /// A node's scheduler and worker, driven by hand (what `Node` routes).
    struct Peer {
        info: NodeInfo,
        mem: StubMembership,
        sched: BeehiveScheduler,
        worker: Worker,
    }

    impl Peer {
        fn new(spec: NodeSpec, live: &[&str], neighbors: &[&str], cfg: BeehiveConfig) -> Peer {
            let info = info(spec);
            let live: Vec<NodeId> = live.iter().map(|s| n(s)).collect();
            let nb: Vec<NodeId> = neighbors.iter().map(|s| n(s)).collect();
            Peer {
                mem: StubMembership::new(&live, &nb),
                sched: BeehiveScheduler::new(&info, cfg).unwrap(),
                worker: Worker::new(&info, WorkerConfig::default()).unwrap(),
                info,
            }
        }
        fn handle(&mut self, ev: Event, now: f64) -> Vec<Action> {
            let mut out = Vec::new();
            let ctx = self.info.ctx(Some(&self.mem), None);
            let to_worker = match &ev {
                Event::Received { msg, .. } => matches!(
                    msg.kind(),
                    MsgKind::ReserveRequest | MsgKind::ReleaseRequest | MsgKind::StartRequest | MsgKind::FinishedAck
                ),
                _ => false,
            };
            if to_worker {
                self.worker.handle(&ev, now, &ctx, &mut out);
            } else {
                self.sched.handle(&ev, now, &ctx, &mut out);
            }
            out
        }
        fn boot(&mut self) {
            let mut out = Vec::new();
            let ctx = self.info.ctx(Some(&self.mem), None);
            self.worker.handle(&Event::Boot, 0.0, &ctx, &mut out);
            self.sched.handle(&Event::Boot, 0.0, &ctx, &mut out);
        }
        fn recv(&mut self, from: &str, msg: Message, now: f64) -> Vec<Action> {
            self.handle(Event::Received { sender: n(from), msg }, now)
        }
        fn free(&self, now: f64) -> Vec<u32> {
            self.worker.status(now).free_gpus.clone()
        }
    }

    fn sends<'a>(actions: &'a [Action], kind: MsgKind) -> Vec<(NodeId, &'a Message)> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { to, msg } if msg.kind() == kind => Some((*to, msg)),
                _ => None,
            })
            .collect()
    }

    fn mesh(cfg: BeehiveConfig) -> (Peer, Peer, Peer) {
        let all = ["a", "b", "c"];
        let mut a = Peer::new(spec("a", "L40"), &all, &["b", "c"], cfg.clone());
        let mut b = Peer::new(spec("b", "A100"), &all, &["a", "c"], cfg.clone());
        let mut c = Peer::new(spec("c", "A100"), &all, &["a", "b"], cfg);
        for p in [&mut a, &mut b, &mut c] {
            p.boot();
        }
        (a, b, c)
    }

    /// Submit "j" at `a`, answer the local attempt, return the probes.
    fn rejected_locally(a: &mut Peer, jb: Arc<Job>) -> Vec<(NodeId, Message)> {
        let acts = a.handle(Event::JobSubmitted(jb), 0.0);
        let local = sends(&acts, MsgKind::ReserveRequest);
        assert_eq!(local.len(), 1);
        assert_eq!(local[0].0, n("a"));
        let acts2 = a.recv("a", local[0].1.clone(), 0.0);
        let reply = sends(&acts2, MsgKind::ReserveReply);
        assert_eq!(reply.len(), 1);
        let probes = a.recv("a", reply[0].1.clone(), 0.0);
        sends(&probes, MsgKind::ReserveRequest).into_iter().map(|(t, m)| (t, m.clone())).collect()
    }

    #[test]
    fn local_first_and_unused_reservations_are_released() {
        let (mut a, mut b, mut c) = mesh(BeehiveConfig::default());
        let probes = rejected_locally(&mut a, job("j", 80.0, 1.0));
        let targets: Vec<NodeId> = probes.iter().map(|(t, _)| *t).collect();
        assert_eq!(probes.len(), 2);
        assert!(targets.contains(&n("b")) && targets.contains(&n("c")));
        let mut grants = Vec::new();
        for (to, msg) in &probes {
            let w = if *to == n("b") { &mut b } else { &mut c };
            let acts2 = w.recv("a", msg.clone(), 0.01);
            let g = sends(&acts2, MsgKind::ReserveReply);
            assert_eq!(g.len(), 1);
            grants.push((*to, g[0].1.clone()));
        }
        // A duplicate reply while the probe is open must not release its grant.
        for _ in 0..2 {
            let acts = a.recv(grants[0].0.name(), grants[0].1.clone(), 0.02);
            assert!(sends(&acts, MsgKind::ReleaseRequest).is_empty());
        }
        let acts = a.recv(grants[1].0.name(), grants[1].1.clone(), 0.02);
        let rel = sends(&acts, MsgKind::ReleaseRequest);
        assert_eq!(rel.len(), 1);
        let losing = if rel[0].0 == n("b") { &mut b } else { &mut c };
        losing.recv("a", rel[0].1.clone(), 0.02);
        assert_eq!(losing.free(0.02), vec![2]);
    }

    #[test]
    fn late_grant_after_timeout_is_released() {
        let (mut a, mut b, _c) = mesh(BeehiveConfig::default());
        let probes = rejected_locally(&mut a, job("j", 80.0, 1.0));
        let (_, probe) = probes.iter().find(|(t, _)| *t == n("b")).unwrap();
        let grant = sends(&b.recv("a", probe.clone(), 0.01), MsgKind::ReserveReply)[0].1.clone();
        a.handle(Event::TimerFired(probe_key(JobId::new("j"))), 1.0);
        let acts = a.recv("b", grant, 1.01);
        let rel = sends(&acts, MsgKind::ReleaseRequest);
        assert_eq!(rel.len(), 1);
        b.recv("a", rel[0].1.clone(), 1.02);
        assert_eq!(b.free(1.02), vec![2]);
    }

    #[test]
    fn routing_wait_survives_retry_and_hop_limit() {
        let cfg = BeehiveConfig { route_wait: 2.0, retry_interval: 0.25, max_hops: 1, ..Default::default() };
        let all = ["a", "b", "c"];
        let mut a = Peer::new(spec("a", "L40"), &all, &["b"], cfg.clone());
        let mut b = Peer::new(spec("b", "L40"), &all, &["a", "c"], cfg.clone());
        a.boot();
        b.boot();
        let probes = rejected_locally(&mut a, job("j", 80.0, 1.0));
        assert_eq!(probes.len(), 1);
        let denied = sends(&b.recv("a", probes[0].1.clone(), 0.0), MsgKind::ReserveReply)[0].1.clone();
        let acts = a.recv("b", denied, 0.0);
        assert!(acts.iter().any(|x| matches!(x,
            Action::SetTimer { key, delay } if *key == route_key(JobId::new("j")) && *delay == 2.0)));
        a.handle(Event::TimerFired(TimerKey::local(crate::scheduler::T_RETRY)), 0.25);
        let acts = a.handle(Event::TimerFired(route_key(JobId::new("j"))), 2.0);
        let fwd = sends(&acts, MsgKind::ForwardJob);
        assert_eq!(fwd.len(), 1);
        assert_eq!(fwd[0].0, n("b"));
        let mut policy = BeeForwarding::new(Rng::new(0), 1);
        let jb = job("j", 80.0, 1.0);
        let set = |v: &[&str]| -> NodeSet {
            let mut s = ord_set();
            s.extend(v.iter().map(|x| n(x)));
            s
        };
        assert!(policy
            .next_hop(&jb, &[n("a"), n("b")], &set(&["c"]), &set(&["a", "b", "c"]), &set(&[]))
            .is_none());
    }

    /// Hand node "b" the job `id`, already tried by "a".
    fn forwarded_from_a(b: &mut Peer, id: &str) -> Vec<Action> {
        let handoff = crate::types::ids::Tag::new(n("a"), id.len() as u64);
        let msg = ForwardJob { job: job(id, 80.0, 1.0), visited: vec![n("a")], handoff_id: handoff };
        b.recv("a", msg.into(), 0.0)
    }
    fn retry_timer() -> Event {
        Event::TimerFired(TimerKey::local(crate::scheduler::T_RETRY))
    }

    #[test]
    fn retry_timer_keeps_the_history_of_a_job_waiting_its_turn() {
        let mut b = Peer::new(spec("b", "L40"), &["a", "b"], &["a"], BeehiveConfig::default());
        b.boot();
        forwarded_from_a(&mut b, "first");
        forwarded_from_a(&mut b, "second"); // queued behind the open attempt
        b.handle(retry_timer(), 0.25);
        assert_eq!(b.sched.jobs()[&JobId::new("second")].visited, vec![n("a"), n("b")]);
    }

    #[test]
    fn retry_timer_starts_a_new_lap_once_routing_runs_out_of_nodes() {
        let mut b = Peer::new(spec("b", "L40"), &["a", "b"], &[], BeehiveConfig::default());
        b.boot();
        let local = sends(&forwarded_from_a(&mut b, "j"), MsgKind::ReserveRequest)[0].1.clone();
        let denied = sends(&b.recv("b", local, 0.0), MsgKind::ReserveReply)[0].1.clone();
        b.recv("b", denied, 0.0);
        assert!(sends(&b.handle(Event::TimerFired(route_key(JobId::new("j"))), 0.1), MsgKind::ForwardJob).is_empty());
        b.handle(retry_timer(), 0.25);
        assert_eq!(b.sched.jobs()[&JobId::new("j")].visited, vec![n("b")]);
    }

    // ---- BeeCellForwarding ----

    const CELLS: usize = 3;
    const SEED: u64 = 0;
    fn in_cell(i: usize) -> Vec<NodeId> {
        (0..48).map(|i| n(&format!("n{i}"))).filter(|&x| cell_of(x, CELLS, SEED).unwrap() == i).collect()
    }
    fn set(v: &[NodeId]) -> NodeSet {
        let mut s = ord_set();
        s.extend(v.iter().copied());
        s
    }

    #[test]
    fn default_cell_hops_for_beehive() {
        assert!(DEFAULT_CELL_HOPS.contains(&("beehive", 2)));
    }

    #[test]
    fn bee_cell_forwarding_walks_the_cell_for_within_hops_then_crosses() {
        let mates = in_cell(0);
        let live = set(&mates);
        let mut l = in_cell(1)[..2].to_vec();
        l.extend_from_slice(&in_cell(2)[..2]);
        let links = set(&l);
        let jb = job("j", 40.0, 2.0);
        let none = set(&[]);
        let without = |s: &NodeSet, x: NodeId| -> NodeSet { s.iter().copied().filter(|&y| y != x).collect() };

        let mut policy = BeeCellForwarding::new(Rng::new(0), 20, CELLS, SEED, Some(2)).unwrap();
        let mut path = vec![mates[0]];
        for _ in 0..2 {
            let last = *path.last().unwrap();
            let hop = policy.next_hop(&jb, &path, &without(&live, last), &live, &links).unwrap();
            assert!(live.contains(&hop) && !path.contains(&hop));
            path.push(hop);
        }
        // limit reached
        let hop = policy.next_hop(&jb, &path, &live, &live, &links).unwrap();
        assert!(links.contains(&hop));
        // unlimited: crosses only once the cell is used up
        let mut whole = BeeCellForwarding::new(Rng::new(0), 20, CELLS, SEED, None).unwrap();
        let hop = whole.next_hop(&jb, &mates[..1], &live, &live, &links).unwrap();
        assert!(mates[1..].contains(&hop));
        let hop = whole.next_hop(&jb, &mates, &live, &live, &links).unwrap();
        assert!(links.contains(&hop));
        assert!(whole.next_hop(&jb, &mates, &live, &live, &none).is_none()); // no links
        // the hop limit counts every hop, across cells too
        let mut capped = BeeCellForwarding::new(Rng::new(0), mates.len() - 1, CELLS, SEED, None).unwrap();
        assert!(capped.next_hop(&jb, &mates, &live, &live, &links).is_none());
        assert!(BeeCellForwarding::new(Rng::new(0), 1, 0, SEED, None).is_err());
    }

    #[test]
    fn constructor_validates_and_selects_forwarding() {
        let i = info(spec("a", "A100"));
        assert!(BeehiveScheduler::new(&i, BeehiveConfig { probe_count: 0, ..Default::default() }).is_err());
        assert!(BeehiveScheduler::new(&i, BeehiveConfig { probe_timeout: 0.0, ..Default::default() }).is_err());
        assert!(BeehiveScheduler::new(&i, BeehiveConfig { route_wait: -1.0, ..Default::default() }).is_err());
        assert!(BeehiveScheduler::new(&i, BeehiveConfig { max_hops: 0, ..Default::default() }).is_err());
        let s = BeehiveScheduler::new(&i, BeehiveConfig::default()).unwrap();
        assert_eq!(s.inner.st.forwarding.as_ref().unwrap().name(), "beehive");
        let cfg = BeehiveConfig { cells: Some(3), cell_hops: Some(2), ..Default::default() };
        let s = BeehiveScheduler::new(&i, cfg).unwrap();
        assert_eq!(s.inner.st.forwarding.as_ref().unwrap().name(), "beehive-cells");
    }

    // ---- full simulations (a minimal cluster until clusters.rs exists) ----

    struct Dis;
    impl Component for Dis {
        fn accepts(&self) -> &'static [EventKind] {
            &[EventKind::Msg(MsgKind::StatusChanged)]
        }
        fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
    }
    impl DisseminationRole for Dis {}

    fn cluster(specs: &[NodeSpec], cfg: BeehiveConfig) -> Vec<Node> {
        let ids: Vec<NodeId> = specs.iter().map(|s| s.node_id).collect();
        specs
            .iter()
            .map(|s| {
                let i = info(s.clone());
                let others: Vec<NodeId> = ids.iter().copied().filter(|x| *x != s.node_id).collect();
                let m = StaticMembership::with(others, Some(ids.clone()), Vec::<NodeId>::new());
                let sched = BeehiveScheduler::new(&i, cfg.clone()).unwrap();
                let worker = Worker::new(&i, WorkerConfig::default()).unwrap();
                Node::new(i, Box::new(m), Box::new(Dis), Some(Box::new(sched)), Some(Box::new(worker)))
            })
            .collect()
    }

    fn three() -> Vec<NodeSpec> {
        vec![spec("a", "L40"), spec("b", "A100"), spec("c", "A100")]
    }

    /// Jobs half a second apart: one or two GPUs, some too big for an L40.
    fn mixed_jobs(count: usize) -> Vec<crate::workloads::Submission> {
        (0..count)
            .map(|i| {
                let (gpus, vram) = [(1, 24.0), (1, 64.0), (2, 48.0)][i % 3];
                let runtime = 2.0 + (i % 7) as f64;
                let runtimes = vec![(GpuType::new("L40"), runtime), (GpuType::new("A100"), 0.75 * runtime)];
                let job = Job::checked(JobId::new(&format!("job-{}", i + 1)), gpus, vram, runtimes).unwrap();
                crate::workloads::Submission { at: 0.5 * i as f64, job: std::sync::Arc::new(job) }
            })
            .collect()
    }

    #[test]
    fn simulation_completes_heterogeneous_workload_without_overbooking() {
        let run = || {
            let mut sim = Simulator::new(cluster(&three(), BeehiveConfig::default()), 0.02, 0, None);
            let workload = mixed_jobs(30);
            let ids = [n("a"), n("b"), n("c")];
            for (i, s) in workload.iter().enumerate() {
                sim.submit(s.job.clone(), s.at, ids[i % 3]);
            }
            let r = sim.run(Some(2000.0), true);
            (workload.clone(), format!("{:?}", r.observations), r.observations.clone(), r.executions.clone())
        };
        let (workload, dump, obs, execs) = run();
        let done: FxSet<JobId> = obs
            .iter()
            .filter_map(|o| if let Metric::JobCompleted { job_id, .. } = &o.metric { Some(*job_id) } else { None })
            .collect();
        let want: FxSet<JobId> = workload.iter().map(|s| s.job.job_id).collect();
        assert_eq!(done, want);
        let mut usage: BTreeMap<&str, Vec<(f64, i64)>> = BTreeMap::new();
        for e in &execs {
            let v = usage.entry(e.node_id.name()).or_default();
            v.push((e.start, e.gpu_count as i64));
            v.push((e.end, -(e.gpu_count as i64)));
        }
        for (_, mut deltas) in usage {
            deltas.sort_by(|x, y| x.partial_cmp(y).unwrap());
            let mut used = 0;
            for (_, d) in deltas {
                used += d;
                assert!((0..=2).contains(&used));
            }
        }
        assert_eq!(run().1, dump);
    }

    #[test]
    fn lost_release_expires_and_returns_capacity() {
        let mut sim = Simulator::new(cluster(&three(), BeehiveConfig::default()), 0.02, 0, None);
        let mut kinds = FxSet::default();
        kinds.insert("ReleaseRequest");
        sim.losses.push(MessageLoss { kinds: Some(kinds), ..Default::default() });
        sim.submit(job("j", 80.0, 0.5), 0.0, n("a"));
        let r = sim.run(Some(35.0), false);
        assert!(r.observations.iter().any(|o| matches!(o.metric, Metric::JobCompleted { .. })));
        assert!(r.messages.get(MsgKind::ReleaseRequest) > 0);
        for node in sim.nodes.values() {
            assert_eq!(node.worker.as_ref().unwrap().status(35.0).free_gpus, vec![2]);
        }
    }

    #[test]
    fn crashed_worker_job_is_retried() {
        let mut sim = Simulator::new(cluster(&three(), BeehiveConfig::default()), 0.02, 0, None);
        sim.submit(job("j", 80.0, 10.0), 0.0, n("a"));
        let worker = {
            let r = sim.run(Some(0.15), false);
            r.observations
                .iter()
                .find_map(|o| if let Metric::JobStarted { worker, .. } = &o.metric { Some(*worker) } else { None })
                .expect("job started")
        };
        assert!(worker == n("b") || worker == n("c"));
        sim.crash(worker, 0.2, None);
        let r = sim.run(Some(100.0), true);
        assert!(r.observations.iter().any(
            |o| matches!(&o.metric, Metric::JobCompleted { job_id, .. } if *job_id == JobId::new("j"))
        ));
        assert!(r.executions.len() >= 2);
    }

    #[allow(dead_code)]
    fn _types(_: &dyn WorkerRole) {}
}
