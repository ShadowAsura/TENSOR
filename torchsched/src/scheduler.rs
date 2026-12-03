//! The scheduler component: owns submitted jobs and places them on workers.
//!
//! Places queued jobs in rounds: look up candidates, plan, reserve, start.
//! One round runs at a time. A new round starts when something may have
//! changed: a job arrives or finishes, the view gains capacity, a start
//! fails, or (if `retry_interval` is set) a retry timer fires while jobs
//! are still waiting.
//!
//! With a forwarding policy, a job that nothing in this node's view has room
//! for is handed to another scheduler, which then owns it. Views lag behind
//! the scheduler's own actions, so it keeps `Assumed` deltas (reservations
//! and releases it caused) and applies them to views that predate them.
//! Requests are resent until answered and then abandoned; workers that stop
//! sending heartbeats or restart have their jobs interrupted and requeued;
//! membership changes act at once; on `Leave` every owned job is handed off.
//!
//! # Reuse by Beehive
//!
//! `Scheduler<H>` is split into `st: State` (all data and the logic that no
//! variant overrides) and `hooks: H` (a [`Hooks`] implementation holding a
//! variant's own state). The few places Beehive
//! overrides are hook calls (`round_active`, `maybe_start_round`,
//! `on_track`, `retry_job`, `on_job_removed`, `stop_in_flight`). A variant
//! wraps a `Scheduler<MyHooks>`, handles its own events first and delegates
//! the rest to `Scheduler::handle`; it can call the `pub(crate)` flow
//! methods (`reserved`, `request_round`, `round_step_done`, ...) and touch
//! `st` directly. Timer kinds `1..=3` and retransmit kinds `0..=2` are used
//! here; variants should use kinds `>= 4` (`RT_RELEASE = 3` is reserved for
//! Beehive).

use std::borrow::Cow;
use std::sync::Arc;

use crate::interfaces::{
    ForwardingPolicy, PlacementPolicy, Component, Ctx, SchedulerRole,
};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::{GpuType, GroupIndex, HandoffId, JobId, NodeId, RequestId, ReservationId, Tag};
use crate::types::messages::*;
use crate::types::metrics::Metric;
use crate::node::NodeInfo;
use crate::retransmit::{Outstanding, Retransmitter, RtKey};
use crate::types::{Job, Member, MemberState, Status};
use crate::util::{ord_map, FxMap, FxSet, OrdMap};

pub const T_LIVENESS: u8 = 1;
pub const T_RETRY: u8 = 2;
pub const T_HOLD: u8 = 3;

pub const RT_RESERVE: u8 = 0;
pub const RT_START: u8 = 1;
pub const RT_FORWARD: u8 = 2;
/// Used by Beehive for `ReleaseRequest`.
pub const RT_RELEASE: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Waiting to be placed.
    Pending,
    /// `ReserveRequest` in flight.
    Reserving,
    /// Reserved; `StartRequest` in flight.
    Starting,
    Running,
    /// `ForwardJob` sent; waiting for its `ForwardAck`.
    Forwarding,
}

/// A job this scheduler owns.
#[derive(Clone, Debug)]
pub struct Tracked {
    pub job: Arc<Job>,
    /// Submission order, for FIFO policies.
    pub seq: u64,
    pub phase: Phase,
    pub worker: Option<NodeId>,
    pub group: Option<GroupIndex>,
    pub gpu_type: Option<GpuType>,
    pub reservation_id: Option<ReservationId>,
    /// The `ReserveRequest` in flight, if Reserving.
    pub request_id: Option<RequestId>,
    /// The `ForwardJob` in flight, if Forwarding.
    pub handoff_id: Option<HandoffId>,
    /// When the worker last confirmed it, if Running.
    pub last_heard: f64,
    /// Schedulers that tried this job on its current lap, ending with this one.
    pub visited: Vec<NodeId>,
    /// The forwarding policy had nowhere left to send the job, so the next
    /// retry starts a new lap. Until then `visited` must be kept.
    pub lap_over: bool,
    /// Not forwarded before this time (see `ForwardingPolicy::hold`).
    pub hold_until: f64,
}

/// A reservation a worker granted this scheduler. Kept until its
/// `JobFinished` arrives, even if the scheduler gave up on it, because the
/// job may be running there anyway.
#[derive(Clone, Copy, Debug)]
pub struct Held {
    pub job_id: JobId,
    pub worker: NodeId,
    pub group: GroupIndex,
    pub gpu_count: u32,
    /// The worker's incarnation when it granted the reservation.
    pub incarnation: u64,
}

/// A change this scheduler caused that a status record may not show yet.
/// It applies to records of `node_id` older than `order_key`, and is
/// dropped once a record at or past `order_key` arrives.
#[derive(Clone, Copy, Debug)]
struct Assumed {
    node_id: NodeId,
    group: GroupIndex,
    /// Negative for a reservation, positive for a release.
    delta: i64,
    order_key: (u64, u64),
}

/// Tunables of a [`Scheduler`] .
#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    /// Start a new round (and a new forwarding lap) this often while jobs wait.
    pub retry_interval: Option<f64>,
    /// Resend interval for reserve/start/forward requests.
    pub request_timeout: f64,
    /// Total sends of one request before giving up.
    pub max_sends: u32,
    /// Presume a running job lost after this long without a heartbeat;
    /// `None` leaves the judgement to membership.
    pub heartbeat_timeout: Option<f64>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        SchedulerConfig { retry_interval: None, request_timeout: 1.0, max_sends: 5, heartbeat_timeout: Some(3.0) }
    }
}

/// Variant behavior. Beehive overrides these methods.
pub trait Hooks {
    /// Whether a placement round is in progress.
    fn round_active(&self, st: &State) -> bool {
        st.round_active_default()
    }
    /// Start a round if one is due (and hand off pending jobs when leaving).
    fn maybe_start_round(&mut self, st: &mut State, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        st.maybe_start_round_default(ctx, out);
    }
    /// A job was just added to the table (`st.now` is the current time).
    fn on_track(&mut self, _st: &mut State, _job_id: JobId) {}
    /// Per pending job on a retry timer, before its lap restarts. Return
    /// false to leave the job alone entirely.
    fn retry_job(&mut self, _st: &mut State, _job_id: JobId) -> bool {
        true
    }
    /// After a retry, run `round_step_done` as well (Beehive does).
    const RETRY_STEPS: bool = false;
    /// A job left the table (finished, or handed off and acknowledged).
    fn on_job_removed(&mut self, _st: &mut State, _job_id: JobId, _out: &mut Vec<Action>) {}
    /// Called before the base stops a job's outstanding request.
    fn stop_in_flight(&mut self, _st: &mut State, _job_id: JobId, _out: &mut Vec<Action>) {}
}

/// The plain scheduler: no variant behavior.
#[derive(Default)]
pub struct NoHooks;
impl Hooks for NoHooks {}

/// All of a scheduler's data, and the logic variants do not override.
pub struct State {
    pub(crate) me: NodeId,
    pub(crate) incarnation: u64,
    pub(crate) placement: Box<dyn PlacementPolicy>,
    /// Candidates examined outside `placement`; see `take_checks`.
    checks: u64,
    pub(crate) forwarding: Option<Box<dyn ForwardingPolicy>>,
    pub(crate) retry_interval: Option<f64>,
    pub(crate) heartbeat_timeout: Option<f64>,
    pub(crate) liveness_armed: bool,
    /// Insertion order is not significant; use `seq` for FIFO order.
    pub(crate) jobs: OrdMap<JobId, Tracked>,
    /// Number of jobs in `Phase::Pending`. Keep it in step with `jobs` via
    /// `set_phase`, `insert_job` and `remove_job`.
    pub(crate) n_pending: usize,
    /// Jobs completed or failed here, and handoffs received, so that
    /// resent messages are not mistaken for new work.
    pub(crate) done: FxSet<JobId>,
    pub(crate) handoffs_seen: FxSet<HandoffId>,
    pub(crate) by_reservation: FxMap<ReservationId, Held>,
    pub(crate) reserving: FxMap<RequestId, JobId>,
    pub(crate) outbox: Retransmitter,
    assumed: Vec<Assumed>,
    pub(crate) lookup_id: Option<RequestId>,
    /// Something changed since the current round began.
    pub(crate) dirty: bool,
    pub(crate) retry_armed: bool,
    pub(crate) hold_armed: bool,
    pub(crate) now: f64,
    pub(crate) leaving: bool,
    pub(crate) next_seq: u64,
    pub(crate) next_id: u64,
    // scratch
    running_buf: Vec<(JobId, Held)>,
    cand_idx: FxMap<NodeId, usize>,
}

fn reason(s: &'static str) -> Cow<'static, str> {
    Cow::Borrowed(s)
}

impl State {
    pub(crate) fn round_active_default(&self) -> bool {
        // The lookup goes to this node's own dissemination, so its reply is
        // never lost. Reserve requests are resent and eventually abandoned,
        // so a round always ends.
        self.lookup_id.is_some() || !self.reserving.is_empty()
    }

    /// A fresh id. The incarnation sits in the high bits so a restarted node
    /// never reuses one.
    pub(crate) fn new_id(&mut self) -> Tag {
        self.next_id += 1;
        Tag::new(self.me, (self.incarnation << 40) | self.next_id)
    }

    /// Pending jobs, in submission order.
    pub(crate) fn pending_ids(&self) -> Vec<JobId> {
        let mut v: Vec<(u64, JobId)> = Vec::with_capacity(self.n_pending);
        for (id, t) in &self.jobs {
            if t.phase == Phase::Pending {
                v.push((t.seq, *id));
            }
        }
        v.sort_unstable_by_key(|(s, _)| *s);
        v.into_iter().map(|(_, id)| id).collect()
    }

    pub(crate) fn set_phase(&mut self, job_id: JobId, phase: Phase) {
        if let Some(t) = self.jobs.get_mut(&job_id) {
            Self::set_phase_of(&mut self.n_pending, t, phase);
        }
    }

    fn set_phase_of(n_pending: &mut usize, t: &mut Tracked, phase: Phase) {
        if t.phase == Phase::Pending {
            *n_pending -= 1;
        }
        if phase == Phase::Pending {
            *n_pending += 1;
        }
        t.phase = phase;
    }

    pub(crate) fn insert_job(&mut self, t: Tracked) {
        if t.phase == Phase::Pending {
            self.n_pending += 1;
        }
        if let Some(old) = self.jobs.insert(t.job.job_id, t) {
            if old.phase == Phase::Pending {
                self.n_pending -= 1;
            }
        }
    }

    pub(crate) fn remove_job(&mut self, job_id: JobId) -> Option<Tracked> {
        let t = self.jobs.swap_remove(&job_id)?;
        if t.phase == Phase::Pending {
            self.n_pending -= 1;
        }
        Some(t)
    }

    fn hold_until(&mut self, job: &Job) -> f64 {
        let hold = match self.forwarding.as_mut() {
            Some(f) => f.hold(job),
            None => 0.0,
        };
        self.now + hold
    }

    /// Add a job to the table (not counted as accepted).
    pub(crate) fn track(&mut self, job: Arc<Job>, visited: Vec<NodeId>) {
        let hold_until = self.hold_until(&job);
        let seq = self.next_seq;
        self.next_seq += 1;
        self.insert_job(Tracked {
            job,
            seq,
            phase: Phase::Pending,
            worker: None,
            group: None,
            gpu_type: None,
            reservation_id: None,
            request_id: None,
            handoff_id: None,
            last_heard: 0.0,
            visited,
            lap_over: false,
            hold_until,
        });
    }

    fn set_visited_self(t: &mut Tracked, me: NodeId) {
        t.visited.clear();
        t.visited.push(me);
        t.lap_over = false;
    }

    pub(crate) fn maybe_start_round_default(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if self.leaving {
            self.hand_off_pending(ctx, out);
            return;
        }
        if self.round_active_default() || !self.dirty || self.n_pending == 0 {
            return;
        }
        self.dirty = false;
        let id = self.new_id();
        self.lookup_id = Some(id);
        out.push(Action::send(self.me, LookupRequest { lookup_id: id }));
    }

    /// Hand every pending job to the next node the forwarding policy picks.
    pub(crate) fn hand_off_pending(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if self.forwarding.is_none() {
            return;
        }
        let me = self.me;
        let (neighbors, live, links) = (ctx.neighbors(), ctx.live(), ctx.links());
        for id in self.pending_ids() {
            let visited = [me];
            let hop = {
                let t = &self.jobs[&id];
                self.forwarding.as_mut().unwrap().next_hop(&t.job, &visited, neighbors, live, links)
            };
            let hop = match hop {
                Some(h) if h != me => h,
                _ => continue,
            };
            let handoff = self.new_id();
            let t = self.jobs.get_mut(&id).unwrap();
            Self::set_phase_of(&mut self.n_pending, t, Phase::Forwarding);
            Self::set_visited_self(t, me);
            t.handoff_id = Some(handoff);
            let msg = ForwardJob { job: t.job.clone(), visited: t.visited.clone(), handoff_id: handoff };
            self.outbox.send(RtKey::tag(RT_FORWARD, handoff), hop, msg.into(), out);
            out.push(Action::Observe(Metric::JobForwarded { job_id: id, to: hop }));
        }
    }

    /// Mark a running job lost; `held` stays, since a merely slow worker's
    /// finish still counts.
    pub(crate) fn interrupt(&mut self, job_id: JobId, held: Held, why: &'static str, out: &mut Vec<Action>) {
        let me = self.me;
        if let Some(t) = self.jobs.get_mut(&job_id) {
            Self::set_phase_of(&mut self.n_pending, t, Phase::Pending);
            t.reservation_id = None;
            Self::set_visited_self(t, me);
        }
        self.dirty = true;
        out.push(Action::Observe(Metric::JobInterrupted { job_id, worker: held.worker, reason: reason(why) }));
    }

    fn collect_running(&self, buf: &mut Vec<(JobId, Held)>) {
        buf.clear();
        for (id, t) in &self.jobs {
            if t.phase == Phase::Running {
                if let Some(h) = t.reservation_id.and_then(|r| self.by_reservation.get(&r)) {
                    buf.push((*id, *h));
                }
            }
        }
    }

    /// Stop resending a job's outstanding request, if it has one.
    fn stop_in_flight_raw(
        reserving: &mut FxMap<RequestId, JobId>,
        outbox: &mut Retransmitter,
        t: &Tracked,
        out: &mut Vec<Action>,
    ) {
        match t.phase {
            Phase::Reserving => {
                if let Some(r) = t.request_id {
                    reserving.remove(&r);
                    outbox.acknowledged(&RtKey::tag(RT_RESERVE, r), out);
                }
            }
            Phase::Starting => {
                if let Some(r) = t.reservation_id {
                    outbox.acknowledged(&RtKey::tag(RT_START, r), out);
                }
            }
            Phase::Forwarding => {
                if let Some(h) = t.handoff_id {
                    outbox.acknowledged(&RtKey::tag(RT_FORWARD, h), out);
                }
            }
            _ => {}
        }
    }

    /// Base behavior of `stop_in_flight` for a job still in the table.
    pub(crate) fn stop_in_flight_base(&mut self, job_id: JobId, out: &mut Vec<Action>) {
        if let Some(t) = self.jobs.get(&job_id) {
            Self::stop_in_flight_raw(&mut self.reserving, &mut self.outbox, t, out);
        }
    }

    /// Interrupt running jobs whose worker restarted since granting them.
    /// Requires `cand_idx` to index `candidates`.
    fn check_restarts(&mut self, candidates: &[Arc<Status>], out: &mut Vec<Action>) {
        let mut running = std::mem::take(&mut self.running_buf);
        self.collect_running(&mut running);
        for (id, held) in &running {
            let inc = self.cand_idx.get(&held.worker).map(|&i| candidates[i].incarnation).unwrap_or(0);
            if inc > held.incarnation {
                self.interrupt(*id, *held, "worker restarted", out);
            }
        }
        self.running_buf = running;
    }

    /// Candidates with this scheduler's own pending reservations and
    /// releases applied to records that predate them. Same order as `raw`;
    /// unaffected records are shared, not copied.
    fn apply_assumed(&mut self, raw: &[Arc<Status>]) -> Vec<Arc<Status>> {
        let cand_idx = &self.cand_idx;
        self.assumed.retain(|a| match cand_idx.get(&a.node_id) {
            Some(&i) => raw[i].order_key() < a.order_key,
            None => true,
        });
        if self.assumed.is_empty() {
            return raw.to_vec();
        }
        let mut deltas: FxMap<usize, Vec<(GroupIndex, i64)>> = FxMap::default();
        for a in &self.assumed {
            if let Some(&i) = cand_idx.get(&a.node_id) {
                deltas.entry(i).or_default().push((a.group, a.delta));
            }
        }
        raw.iter()
            .enumerate()
            .map(|(i, status)| match deltas.get(&i) {
                None => status.clone(),
                Some(changes) => {
                    let mut adj = vec![0i64; status.free_gpus.len()];
                    for (g, d) in changes {
                        if *g < adj.len() {
                            adj[*g] += d;
                        }
                    }
                    let free = status
                        .spec
                        .gpus
                        .iter()
                        .zip(status.free_gpus.iter())
                        .zip(adj)
                        .map(|((group, &free), d)| (free as i64 + d).clamp(0, group.count as i64) as u32)
                        .collect();
                    Arc::new(Status { free_gpus: free, ..(**status).clone() })
                }
            })
            .collect()
    }

    /// Record a grant: the job is now Starting.
    fn set_request_none(&mut self, job_id: JobId) {
        if let Some(t) = self.jobs.get_mut(&job_id) {
            t.request_id = None;
        }
    }
}

fn has_room(job: &Job, candidates: &[Arc<Status>], offsets: &[usize], free: &[u32], checks: &mut u64) -> bool {
    candidates.iter().enumerate().any(|(ci, status)| {
        *checks += 1;
        status
            .spec
            .gpus
            .iter()
            .enumerate()
            .any(|(gi, group)| job.can_use(group) && free[offsets[ci] + gi] >= job.gpus_on(group.gpu_type))
    })
}

/// The scheduler component. See the module docs.
pub struct Scheduler<H: Hooks = NoHooks> {
    pub(crate) st: State,
    pub(crate) hooks: H,
}

impl Scheduler<NoHooks> {
    /// Build a plain scheduler for the node described by `info`.
    ///
    /// * `placement` decides which pending jobs go on which GPU groups.
    /// * `forwarding`, if given, hands jobs this node cannot place to the
    ///   next scheduler (and takes over everything on `Leave`); `None` keeps
    ///   jobs here.
    /// * `config`: see [`SchedulerConfig`] (`SchedulerConfig::default()` has
    ///   no retry timer, 1 s resend interval, 5 sends, 3 s heartbeat timeout).
    ///
    /// Panics on a non-positive `retry_interval`, `heartbeat_timeout` or
    /// `request_timeout`, or `max_sends == 0`.
    ///
    /// The scheduler claims `JobSubmitted`, `ForwardJob`, `ForwardAck`,
    /// `CapacityAvailable`, `LookupReply`, `ReserveReply`, `StartReply`,
    /// `JobFinished`, `Heartbeat` and `MembershipChanged`, and sends
    /// `LookupRequest` to its own node, so the node needs a dissemination
    /// answering lookups.
    pub fn new(
        info: &NodeInfo,
        placement: Box<dyn PlacementPolicy>,
        forwarding: Option<Box<dyn ForwardingPolicy>>,
        config: SchedulerConfig,
    ) -> Scheduler<NoHooks> {
        Scheduler::with_hooks(info, placement, forwarding, config, NoHooks)
    }
}

impl<H: Hooks> Scheduler<H> {
    /// Like [`Scheduler::new`], with a variant's [`Hooks`].
    pub fn with_hooks(
        info: &NodeInfo,
        placement: Box<dyn PlacementPolicy>,
        forwarding: Option<Box<dyn ForwardingPolicy>>,
        config: SchedulerConfig,
        hooks: H,
    ) -> Scheduler<H> {
        assert!(config.retry_interval.map_or(true, |r| r > 0.0), "retry_interval must be positive");
        assert!(config.heartbeat_timeout.map_or(true, |r| r > 0.0), "heartbeat_timeout must be positive");
        Scheduler {
            st: State {
                me: info.spec.node_id,
                incarnation: info.incarnation,
                placement,
                checks: 0,
                forwarding,
                retry_interval: config.retry_interval,
                heartbeat_timeout: config.heartbeat_timeout,
                liveness_armed: false,
                jobs: ord_map(),
                n_pending: 0,
                done: FxSet::default(),
                handoffs_seen: FxSet::default(),
                by_reservation: FxMap::default(),
                reserving: FxMap::default(),
                outbox: Retransmitter::new(config.request_timeout, config.max_sends),
                assumed: Vec::new(),
                lookup_id: None,
                dirty: false,
                retry_armed: false,
                hold_armed: false,
                now: 0.0,
                leaving: false,
                next_seq: 0,
                next_id: 0,
                running_buf: Vec::new(),
                cand_idx: FxMap::default(),
            },
            hooks,
        }
    }

    /// The job table, for tests and variants.
    pub fn jobs(&self) -> &OrdMap<JobId, Tracked> {
        &self.st.jobs
    }

    // ==================================================
    // Rounds
    // ==================================================

    pub(crate) fn request_round(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.st.dirty = true;
        self.hooks.maybe_start_round(&mut self.st, ctx, out);
    }

    pub(crate) fn round_step_done(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if self.hooks.round_active(&self.st) {
            return;
        }
        let start = out.len();
        self.hooks.maybe_start_round(&mut self.st, ctx, out);
        let st = &mut self.st;
        if out.len() == start && !st.retry_armed && st.n_pending > 0 {
            if let Some(interval) = st.retry_interval {
                st.retry_armed = true;
                out.push(Action::set_timer(TimerKey::local(T_RETRY), interval));
            }
        }
    }

    fn retry(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.st.retry_armed = false;
        for id in self.st.pending_ids() {
            if !self.hooks.retry_job(&mut self.st, id) {
                continue;
            }
            let me = self.st.me;
            // A job still on its lap (held, or waiting for a round) keeps its
            // history: forgetting it can bounce the job between two nodes forever.
            if let Some(t) = self.st.jobs.get_mut(&id).filter(|t| t.lap_over) {
                State::set_visited_self(t, me);
            }
            out.push(Action::Observe(Metric::PlacementRetried { job_id: id, reason: reason("no capacity found") }));
        }
        self.request_round(ctx, out);
        if H::RETRY_STEPS {
            self.round_step_done(ctx, out);
        }
    }

    // ==================================================
    // Placement
    // ==================================================

    fn submitted(&mut self, job: &Arc<Job>, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if self.st.jobs.contains_key(&job.job_id) || self.st.done.contains(&job.job_id) {
            return;
        }
        self.track(job.clone(), vec![self.st.me]);
        out.push(Action::Observe(Metric::JobAccepted { job_id: job.job_id }));
        self.request_round(ctx, out);
    }

    pub(crate) fn track(&mut self, job: Arc<Job>, visited: Vec<NodeId>) {
        let id = job.job_id;
        self.st.track(job, visited);
        self.hooks.on_track(&mut self.st, id);
    }

    fn received_forward(&mut self, sender: NodeId, fwd: &ForwardJob, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let job = &fwd.job;
        // Acknowledge even duplicates: the sender's earlier ack may be lost.
        out.push(Action::send(sender, ForwardAck { job_id: job.job_id, handoff_id: fwd.handoff_id }));
        if self.st.handoffs_seen.contains(&fwd.handoff_id) || self.st.done.contains(&job.job_id) {
            return; // a resend
        }
        self.st.handoffs_seen.insert(fwd.handoff_id);
        let mut visited = Vec::with_capacity(fwd.visited.len() + 1);
        visited.extend_from_slice(&fwd.visited);
        visited.push(self.st.me);
        match self.st.jobs.get(&job.job_id).map(|t| (t.phase, t.handoff_id)) {
            None => {
                // Not counted as accepted again: it entered the system elsewhere.
                self.track(job.clone(), visited);
                self.request_round(ctx, out);
            }
            Some((Phase::Forwarding, handoff)) => {
                // Our handoff got through (only its ack is missing), and the
                // job has come back around the ring. It is ours again.
                if let Some(h) = handoff {
                    self.st.outbox.acknowledged(&RtKey::tag(RT_FORWARD, h), out);
                }
                let hold_until = self.st.hold_until(job);
                let st = &mut self.st;
                let t = st.jobs.get_mut(&job.job_id).unwrap();
                State::set_phase_of(&mut st.n_pending, t, Phase::Pending);
                t.handoff_id = None;
                t.visited = visited;
                t.lap_over = false;
                t.hold_until = hold_until;
                self.request_round(ctx, out);
            }
            // A second copy of a job this scheduler is placing, which only
            // happens after an abandoned handoff that had in fact arrived.
            Some(_) => {}
        }
    }

    fn forward_acked(&mut self, job_id: JobId, handoff_id: HandoffId, out: &mut Vec<Action>) {
        self.st.outbox.acknowledged(&RtKey::tag(RT_FORWARD, handoff_id), out);
        let matches = self
            .st
            .jobs
            .get(&job_id)
            .map_or(false, |t| t.phase == Phase::Forwarding && t.handoff_id == Some(handoff_id));
        if matches {
            self.st.remove_job(job_id);
        }
        if !self.st.jobs.contains_key(&job_id) {
            self.hooks.on_job_removed(&mut self.st, job_id, out);
        }
    }

    fn plan(&mut self, reply: &LookupReply, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if Some(reply.lookup_id) != self.st.lookup_id {
            return;
        }
        let st = &mut self.st;
        st.lookup_id = None;
        st.cand_idx.clear();
        for (i, s) in reply.candidates.iter().enumerate() {
            st.cand_idx.insert(s.node_id(), i);
        }
        // Before planning, so jobs lost to a restart can be placed this round.
        st.check_restarts(&reply.candidates, out);
        let candidates = st.apply_assumed(&reply.candidates);
        let pending = st.pending_ids();
        // Preparing the round touches every candidate and every waiting job once.
        st.checks += (reply.candidates.len() + pending.len()) as u64;
        let pending_jobs: Vec<Arc<Job>> = pending.iter().map(|id| st.jobs[id].job.clone()).collect();
        let plan = st.placement.plan(&pending_jobs, &candidates, now);

        for a in &plan {
            let request_id = st.new_id();
            let ci = *st.cand_idx.get(&a.node_id).expect("assignment to a node that is not a candidate");
            let gpu_type = candidates[ci].spec.gpus[a.group].gpu_type;
            let t = st.jobs.get_mut(&a.job_id).expect("assignment of an unknown job");
            State::set_phase_of(&mut st.n_pending, t, Phase::Reserving);
            t.worker = Some(a.node_id);
            t.group = Some(a.group);
            t.gpu_type = Some(gpu_type);
            t.request_id = Some(request_id);
            st.reserving.insert(request_id, a.job_id);
            let req = ReserveRequest { request_id, job: t.job.clone(), group: Some(a.group) };
            st.outbox.send(RtKey::tag(RT_RESERVE, request_id), a.node_id, req.into(), out);
        }
        if st.forwarding.is_some() {
            self.forward_unplaceable(&pending, &plan, &candidates, now, ctx, out);
        }
        self.round_step_done(ctx, out);
    }

    /// Hand off pending jobs that no candidate has room for after `plan`.
    ///
    /// A job that fits but was left out (for example, behind a blocked head
    /// under strict FIFO) stays: a later round here can place it. So does a
    /// job still within its hold time; a timer starts another round when the
    /// earliest hold ends.
    fn forward_unplaceable(
        &mut self,
        pending: &[JobId],
        plan: &[crate::types::Assignment],
        candidates: &[Arc<Status>],
        now: f64,
        ctx: &Ctx<'_>,
        out: &mut Vec<Action>,
    ) {
        let st = &mut self.st;
        let mut offsets = Vec::with_capacity(candidates.len());
        let mut free: Vec<u32> = Vec::new();
        for s in candidates {
            offsets.push(free.len());
            free.extend_from_slice(&s.free_gpus);
        }
        for a in plan {
            let ci = st.cand_idx[&a.node_id];
            let need = st.jobs[&a.job_id].job.gpus_on(candidates[ci].spec.gpus[a.group].gpu_type);
            let slot = &mut free[offsets[ci] + a.group];
            *slot = slot.saturating_sub(need); // saturate: only `>= gpu_count` matters
        }
        let (neighbors, live, links) = (ctx.neighbors(), ctx.live(), ctx.links());
        let mut forwarded = false;
        let mut wake: Option<f64> = None;
        for id in pending {
            let t = &st.jobs[id];
            // Assigned by the plan (no longer pending), or has room.
            if t.phase != Phase::Pending || has_room(&t.job, candidates, &offsets, &free, &mut st.checks) {
                continue;
            }
            if t.hold_until > now {
                wake = Some(wake.map_or(t.hold_until, |w| w.min(t.hold_until)));
                continue;
            }
            let hop = st.forwarding.as_mut().unwrap().next_hop(&t.job, &t.visited, neighbors, live, links);
            let Some(hop) = hop else {
                st.jobs.get_mut(id).unwrap().lap_over = true; // wait for the retry timer
                continue;
            };
            // Keep the job until the hop acknowledges it, in case this is lost.
            st.next_id += 1;
            let handoff = Tag::new(st.me, (st.incarnation << 40) | st.next_id);
            let t = st.jobs.get_mut(id).unwrap();
            State::set_phase_of(&mut st.n_pending, t, Phase::Forwarding);
            t.handoff_id = Some(handoff);
            let msg = ForwardJob { job: t.job.clone(), visited: t.visited.clone(), handoff_id: handoff };
            st.outbox.send(RtKey::tag(RT_FORWARD, handoff), hop, msg.into(), out);
            out.push(Action::Observe(Metric::JobForwarded { job_id: *id, to: hop }));
            forwarded = true;
        }
        if forwarded {
            // Forwarding a blocked head can unblock the jobs behind it.
            st.dirty = true;
        }
        if let Some(w) = wake {
            if !st.hold_armed {
                st.hold_armed = true;
                out.push(Action::set_timer(TimerKey::local(T_HOLD), (w - now).max(0.0)));
            }
        }
    }

    // ==================================================
    // Reservation, start, completion
    // ==================================================

    pub(crate) fn reserved(&mut self, sender: NodeId, reply: &ReserveReply, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let st = &mut self.st;
        st.outbox.acknowledged(&RtKey::tag(RT_RESERVE, reply.request_id), out);
        let Some(job_id) = st.reserving.remove(&reply.request_id) else {
            // Abandoned or answered already. A late grant expires with its lease.
            return;
        };
        st.set_request_none(job_id);
        let granted = if reply.granted { reply.reservation_id } else { None };
        if let Some(reservation_id) = granted {
            let t = st.jobs.get_mut(&job_id).expect("reserving job is tracked");
            let group = reply.group.or(t.group).expect("grant names a group");
            let order_key = reply.order_key.expect("grant carries an order key");
            t.group = Some(group);
            State::set_phase_of(&mut st.n_pending, t, Phase::Starting);
            t.reservation_id = Some(reservation_id);
            let gpu_count = t.job.gpus_on(t.gpu_type.expect("reserving job has a gpu type"));
            st.by_reservation
                .insert(reservation_id, Held { job_id, worker: sender, group, gpu_count, incarnation: order_key.0 });
            // Assume the reservation only now, keyed to the grant's version.
            // Until the reply arrived, the open round kept anything from
            // being planned against these GPUs.
            st.assumed.push(Assumed { node_id: sender, group, delta: -(gpu_count as i64), order_key });
            st.outbox.send(RtKey::tag(RT_START, reservation_id), sender, StartRequest { reservation_id }.into(), out);
        } else {
            st.set_phase(job_id, Phase::Pending);
            let why = reply.reason.map(reason).unwrap_or_else(|| reason("reservation rejected"));
            out.push(Action::Observe(Metric::ReservationRejected { job_id, worker: sender, reason: why }));
            if let Some(status) = &reply.status {
                // Correct our view with the worker's current state. Without
                // this, later rounds tend to plan against the same stale
                // record and get rejected by the same worker again. Sent
                // before any new round's lookup, so that lookup sees it.
                out.push(Action::send(st.me, StatusPush { statuses: vec![status.clone()] }));
            }
        }
        self.round_step_done(ctx, out);
    }

    fn started(&mut self, reply: &StartReply, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let st = &mut self.st;
        st.outbox.acknowledged(&RtKey::tag(RT_START, reply.reservation_id), out);
        let Some(held) = st.by_reservation.get(&reply.reservation_id).copied() else { return };
        let ok = st.jobs.get(&held.job_id).map_or(false, |t| {
            t.phase == Phase::Starting && t.reservation_id == Some(reply.reservation_id)
        });
        if !ok {
            return;
        }
        if !reply.started {
            // The reservation expired before the start arrived; try again.
            st.by_reservation.remove(&reply.reservation_id);
            let t = st.jobs.get_mut(&held.job_id).unwrap();
            State::set_phase_of(&mut st.n_pending, t, Phase::Pending);
            t.reservation_id = None;
            self.request_round(ctx, out);
            return;
        }
        let t = st.jobs.get_mut(&held.job_id).unwrap();
        State::set_phase_of(&mut st.n_pending, t, Phase::Running);
        t.last_heard = now;
        out.push(Action::Observe(Metric::JobStarted {
            job_id: held.job_id,
            worker: t.worker.expect("running job has a worker"),
            group: t.group.expect("running job has a group"),
            gpu_type: t.gpu_type.expect("running job has a gpu type"),
            gpu_count: t.job.gpus_on(t.gpu_type.expect("running job has a gpu type")),
        }));
        if let Some(hb) = st.heartbeat_timeout {
            if !st.liveness_armed {
                st.liveness_armed = true;
                out.push(Action::set_timer(TimerKey::local(T_LIVENESS), hb));
            }
        }
    }

    pub(crate) fn finished(&mut self, sender: NodeId, notice: &JobFinished, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        // Acknowledge even duplicates: the worker's earlier ack may be lost.
        out.push(Action::send(sender, FinishedAck { reservation_id: notice.reservation_id }));
        let Some(held) = self.st.by_reservation.remove(&notice.reservation_id) else { return };
        self.st.assumed.push(Assumed {
            node_id: held.worker,
            group: held.group,
            delta: held.gpu_count as i64,
            order_key: notice.order_key,
        });
        if !self.st.jobs.contains_key(&held.job_id) {
            // A duplicate run of a job that already finished.
            self.hooks.on_job_removed(&mut self.st, held.job_id, out);
            return;
        }
        // The first run to finish counts; stop whatever else the job was doing.
        self.stop_in_flight(held.job_id, out);
        self.st.remove_job(held.job_id);
        self.st.done.insert(held.job_id);
        let outcome = if notice.succeeded {
            Metric::JobCompleted { job_id: held.job_id, worker: sender }
        } else {
            Metric::JobFailed {
                job_id: held.job_id,
                reason: notice.reason.map(reason).unwrap_or_else(|| reason("execution failed")),
            }
        };
        out.push(Action::Observe(outcome));
        self.hooks.on_job_removed(&mut self.st, held.job_id, out);
        self.request_round(ctx, out);
    }

    /// Stop resending this job's outstanding request, if it has one.
    pub(crate) fn stop_in_flight(&mut self, job_id: JobId, out: &mut Vec<Action>) {
        self.hooks.stop_in_flight(&mut self.st, job_id, out);
        self.st.stop_in_flight_base(job_id, out);
    }

    // ==================================================
    // Lost messages
    // ==================================================

    fn resend(&mut self, key: &RtKey, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        if let Some(abandoned) = self.st.outbox.timed_out(key, out) {
            self.abandon(key, abandoned, ctx, out);
        }
    }

    /// Stop waiting for an answer to a request and queue its job again.
    pub(crate) fn abandon(&mut self, key: &RtKey, abandoned: Outstanding, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let st = &mut self.st;
        let ident = Tag::new(NodeId(key.a as u32), key.b);
        let mut found: Option<JobId> = None;
        match key.kind {
            RT_RESERVE => {
                if let Some(job_id) = st.reserving.remove(&ident) {
                    if st.jobs.contains_key(&job_id) {
                        st.set_request_none(job_id);
                        found = Some(job_id);
                    }
                }
            }
            RT_START => {
                // `held` stays: the job may be running, and its finish still counts.
                if let Some(held) = st.by_reservation.get(&ident) {
                    if st.jobs.get(&held.job_id).map_or(false, |t| t.reservation_id == Some(ident)) {
                        found = Some(held.job_id);
                    }
                }
            }
            RT_FORWARD => {
                // With dynamic membership, the ring closes around a dead
                // successor once membership notices; with static membership,
                // the next lap tries the same node again.
                if let Message::ForwardJob(f) = &abandoned.msg {
                    if let Some(t) = st.jobs.get_mut(&f.job.job_id) {
                        if t.handoff_id == Some(ident) {
                            t.handoff_id = None;
                            found = Some(f.job.job_id);
                        }
                    }
                }
            }
            _ => {}
        }
        let Some(job_id) = found else {
            self.round_step_done(ctx, out);
            return;
        };
        // The receiver may have acted on the request anyway, so the job may
        // run twice; the first run to finish counts.
        let me = st.me;
        let t = st.jobs.get_mut(&job_id).unwrap();
        State::set_phase_of(&mut st.n_pending, t, Phase::Pending);
        t.reservation_id = None;
        State::set_visited_self(t, me);
        out.push(Action::Observe(Metric::RequestAbandoned {
            job_id,
            to: abandoned.to,
            request: abandoned.msg.kind_name(),
        }));
        self.request_round(ctx, out);
    }

    // ==================================================
    // Crashed workers
    // ==================================================

    fn heard(&mut self, ids: &[ReservationId], now: f64) {
        let st = &mut self.st;
        for r in ids {
            if let Some(held) = st.by_reservation.get(r) {
                if let Some(t) = st.jobs.get_mut(&held.job_id) {
                    if t.reservation_id == Some(*r) {
                        t.last_heard = now;
                    }
                }
            }
        }
    }

    fn check_liveness(&mut self, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let hb = self.st.heartbeat_timeout.expect("liveness timer without a heartbeat timeout");
        let start = out.len();
        let mut next_check: Option<f64> = None;
        let mut running = std::mem::take(&mut self.st.running_buf);
        self.st.collect_running(&mut running);
        for (id, held) in &running {
            let deadline = self.st.jobs[id].last_heard + hb;
            if deadline <= now {
                self.st.interrupt(*id, *held, "no heartbeat", out);
            } else if next_check.map_or(true, |n| deadline < n) {
                next_check = Some(deadline);
            }
        }
        self.st.running_buf = running;
        self.st.liveness_armed = next_check.is_some();
        if let Some(n) = next_check {
            out.push(Action::set_timer(TimerKey::local(T_LIVENESS), n - now));
        }
        if out[start..].iter().any(|a| matches!(a, Action::Observe(_))) {
            self.request_round(ctx, out);
        }
    }

    // ==================================================
    // Membership
    // ==================================================

    fn membership_changed(&mut self, changes: &[Member], ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        let start = out.len();
        let mut gone: FxMap<NodeId, &'static str> = FxMap::default();
        let mut boots: FxMap<NodeId, u64> = FxMap::default();
        for m in changes {
            if !m.live() {
                gone.insert(
                    m.node_id,
                    match m.state {
                        MemberState::Left => "member left",
                        _ => "member dead",
                    },
                );
            }
            boots.insert(m.node_id, m.boot);
        }
        let mut running = std::mem::take(&mut self.st.running_buf);
        self.st.collect_running(&mut running);
        for (id, held) in &running {
            if let Some(why) = gone.get(&held.worker) {
                self.st.interrupt(*id, *held, why, out);
            } else if boots.get(&held.worker).copied().unwrap_or(0) > held.incarnation {
                self.st.interrupt(*id, *held, "worker restarted", out);
            }
        }
        self.st.running_buf = running;
        let dropped = self.st.outbox.drop_to(|n| gone.contains_key(&n), out);
        for (key, entry) in dropped {
            self.abandon(&key, entry, ctx, out);
        }
        if out[start..].iter().any(|a| matches!(a, Action::Observe(_))) {
            self.request_round(ctx, out);
        }
    }

    /// Stop placing jobs, and hand every owned job to another scheduler.
    pub(crate) fn leave(&mut self, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.st.leaving = true;
        let ids: Vec<JobId> = self.st.jobs.keys().copied().collect();
        for id in ids {
            let phase = self.st.jobs[&id].phase;
            if phase == Phase::Forwarding {
                continue; // already on its way to another scheduler
            }
            self.stop_in_flight(id, out);
            let t = self.st.jobs.get_mut(&id).unwrap();
            if phase == Phase::Reserving {
                t.request_id = None;
            }
            State::set_phase_of(&mut self.st.n_pending, t, Phase::Pending);
            t.reservation_id = None;
        }
        self.st.hand_off_pending(ctx, out);
    }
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
];

impl<H: Hooks> Component for Scheduler<H> {
    fn accepts(&self) -> &'static [EventKind] {
        ACCEPTS
    }

    fn handle(&mut self, event: &Event, now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.st.now = now;
        match event {
            Event::JobSubmitted(job) => self.submitted(job, ctx, out),
            Event::Received { sender, msg } => match msg {
                Message::ForwardJob(f) => self.received_forward(*sender, f, ctx, out),
                Message::ForwardAck(a) => self.forward_acked(a.job_id, a.handoff_id, out),
                Message::CapacityAvailable(_) => self.request_round(ctx, out),
                Message::LookupReply(r) => self.plan(r, now, ctx, out),
                Message::ReserveReply(r) => self.reserved(*sender, r, ctx, out),
                Message::StartReply(r) => self.started(r, now, ctx, out),
                Message::Heartbeat(h) => self.heard(&h.reservation_ids, now),
                Message::JobFinished(n) => self.finished(*sender, n, ctx, out),
                Message::MembershipChanged(m) => self.membership_changed(&m.changes, ctx, out),
                _ => {}
            },
            Event::TimerFired(key) => {
                if let Some(rt) = RtKey::from_timer(key) {
                    self.resend(&rt, ctx, out);
                } else {
                    match key.kind {
                        T_LIVENESS => self.check_liveness(now, ctx, out),
                        T_RETRY => self.retry(ctx, out),
                        T_HOLD => {
                            self.st.hold_armed = false;
                            self.request_round(ctx, out);
                        }
                        _ => {}
                    }
                }
            }
            Event::Leave => self.leave(ctx, out),
            Event::Boot | Event::ExecutionFinished { .. } => {}
        }
    }
}

impl<H: Hooks> SchedulerRole for Scheduler<H> {
    fn owned_jobs(&self) -> Vec<JobId> {
        self.st.jobs.keys().copied().collect()
    }

    fn take_checks(&mut self) -> u64 {
        std::mem::take(&mut self.st.checks) + self.st.placement.take_checks()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ids::GpuType;
    use crate::testkit::{info, StubMembership};
    use crate::types::{Assignment, GpuGroup, NodeSpec};

    // ---- tiny test policies ------------------------------------------

    /// Strict FIFO first fit: stops at the first job that does not fit.
    struct Fifo;
    impl PlacementPolicy for Fifo {
        fn name(&self) -> &'static str {
            "fifo"
        }
        fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], _now: f64) -> Vec<Assignment> {
            let mut free: Vec<Vec<u32>> = candidates.iter().map(|s| s.free_gpus.clone()).collect();
            let mut plan = Vec::new();
            'jobs: for job in pending {
                for (ci, s) in candidates.iter().enumerate() {
                    for gi in s.fitting_groups(job) {
                        let need = job.gpus_on(s.spec.gpus[gi].gpu_type);
                        if free[ci][gi] >= need {
                            free[ci][gi] -= need;
                            plan.push(Assignment { job_id: job.job_id, node_id: s.node_id(), group: gi });
                            continue 'jobs;
                        }
                    }
                }
                break;
            }
            plan
        }
    }

    /// Ring successor of the last visited node; the lap ends on a revisit.
    struct Ring {
        order: Vec<NodeId>,
        hold: f64,
    }
    impl ForwardingPolicy for Ring {
        fn name(&self) -> &'static str {
            "ring"
        }
        fn next_hop(
            &mut self,
            _job: &Job,
            visited: &[NodeId],
            _n: &crate::interfaces::NodeSet,
            _l: &crate::interfaces::NodeSet,
            _k: &crate::interfaces::NodeSet,
        ) -> Option<NodeId> {
            let here = *visited.last().unwrap();
            let i = self.order.iter().position(|n| *n == here)?;
            let next = self.order[(i + 1) % self.order.len()];
            (!visited.contains(&next)).then_some(next)
        }
        fn hold(&mut self, _job: &Job) -> f64 {
            self.hold
        }
    }

    fn n(s: &str) -> NodeId {
        NodeId::new(s)
    }
    fn tag(node: &str, i: u64) -> Tag {
        Tag::new(n(node), i)
    }
    fn job(id: &str, gpus: u32) -> Arc<Job> {
        Arc::new(Job { job_id: JobId::new(id), gpu_count: gpus, min_vram_gb: 40.0, runtime_by_gpu: vec![(GpuType::new("A100"), 1.0)], gpus_by_type: Vec::new() })
    }
    fn spec(id: &str, count: u32) -> NodeSpec {
        NodeSpec::new(n(id), vec![GpuGroup { gpu_type: GpuType::new("A100"), count, vram_gb: 80.0 }])
    }
    fn status(id: &str, count: u32, incarnation: u64, version: u64, free: u32) -> Arc<Status> {
        Arc::new(Status { spec: spec(id, count), free_gpus: vec![free], incarnation, version, observed_at: 0.0 })
    }

    /// One scheduler node driven by hand; lookups are answered by the test.
    struct Harness {
        info: NodeInfo,
        mem: StubMembership,
        sched: Scheduler,
        now: f64,
        lookup_id: Option<RequestId>,
    }

    impl Harness {
        fn new(me: &str, count: u32, ring: &[&str], forwarding: Option<f64>, retry: Option<f64>, max_sends: u32) -> Harness {
            let order: Vec<NodeId> = ring.iter().map(|s| n(s)).collect();
            let others: Vec<NodeId> = order.iter().copied().filter(|x| *x != n(me)).collect();
            let mut info = info(spec(me, count));
            info.incarnation = 1;
            let fwd: Option<Box<dyn ForwardingPolicy>> =
                forwarding.map(|hold| Box::new(Ring { order: order.clone(), hold }) as Box<dyn ForwardingPolicy>);
            let cfg = SchedulerConfig { retry_interval: retry, max_sends, ..Default::default() };
            let sched = Scheduler::new(&info, Box::new(Fifo), fwd, cfg);
            Harness { mem: StubMembership::new(&order, &others), info, sched, now: 0.0, lookup_id: None }
        }

        fn feed(&mut self, ev: Event) -> Vec<Action> {
            let mut out = Vec::new();
            let ctx = self.info.ctx(Some(&self.mem), None);
            self.sched.handle(&ev, self.now, &ctx, &mut out);
            for a in &out {
                if let Action::Send { msg: Message::LookupRequest(l), .. } = a {
                    self.lookup_id = Some(l.lookup_id);
                }
            }
            out
        }
        fn recv(&mut self, from: &str, msg: impl Into<Message>) -> Vec<Action> {
            self.feed(Event::Received { sender: n(from), msg: msg.into() })
        }
        fn submit(&mut self, j: Arc<Job>) -> Vec<Action> {
            self.feed(Event::JobSubmitted(j))
        }
        fn answer(&mut self, cands: Vec<Arc<Status>>) -> Vec<Action> {
            let id = self.lookup_id.take().expect("no lookup outstanding");
            let me = self.info.spec.node_id;
            self.feed(Event::Received { sender: me, msg: LookupReply { lookup_id: id, candidates: cands }.into() })
        }
        fn check(&self) {
            let scan = self.sched.st.jobs.values().filter(|t| t.phase == Phase::Pending).count();
            assert_eq!(scan, self.sched.st.n_pending);
        }
    }

    fn sends(actions: &[Action]) -> Vec<(NodeId, &Message)> {
        actions
            .iter()
            .filter_map(|a| if let Action::Send { to, msg } = a { Some((*to, msg)) } else { None })
            .collect()
    }
    fn reserves(actions: &[Action]) -> Vec<&ReserveRequest> {
        sends(actions).into_iter().filter_map(|(_, m)| if let Message::ReserveRequest(r) = m { Some(r) } else { None }).collect()
    }
    fn forwards(actions: &[Action]) -> Vec<(NodeId, &ForwardJob)> {
        sends(actions).into_iter().filter_map(|(t, m)| if let Message::ForwardJob(r) = m { Some((t, r)) } else { None }).collect()
    }
    fn observed(actions: &[Action]) -> Vec<&Metric> {
        actions.iter().filter_map(|a| if let Action::Observe(m) = a { Some(m) } else { None }).collect()
    }
    fn has_lookup(actions: &[Action]) -> bool {
        sends(actions).iter().any(|(_, m)| matches!(m, Message::LookupRequest(_)))
    }
    fn jid(s: &str) -> JobId {
        JobId::new(s)
    }

    // ---- assumed placements ---------------------------------

    fn coord() -> Harness {
        Harness::new("coordinator", 0, &["coordinator"], None, None, 5)
    }
    fn rec(version: u64, free: u32) -> Arc<Status> {
        status("w1", 2, 1, version, free)
    }
    fn grant(h: &mut Harness, req: &ReserveRequest, version: u64) -> Vec<Action> {
        let reply = ReserveReply {
            request_id: req.request_id,
            job_id: req.job.job_id,
            granted: true,
            reservation_id: Some(tag("w1", req.request_id.n)),
            group: Some(0),
            reason: None,
            order_key: Some((1, version)),
            status: None,
        };
        h.recv("w1", reply)
    }
    fn finish(h: &mut Harness, job_id: &str, res: Tag, version: u64) -> Vec<Action> {
        h.recv("w1", JobFinished { job_id: jid(job_id), reservation_id: res, succeeded: true, order_key: (1, version), reason: None })
    }
    fn first_reserve(h: &mut Harness, cands: Vec<Arc<Status>>) -> ReserveRequest {
        let a = h.answer(cands);
        let r = reserves(&a);
        assert_eq!(r.len(), 1);
        r[0].clone()
    }
    fn one_gpu_job(id: &str) -> Arc<Job> {
        job(id, 2)
    }

    #[test]
    fn stale_record_after_a_grant_does_not_double_book() {
        let mut h = coord();
        h.submit(one_gpu_job("j1"));
        let req = first_reserve(&mut h, vec![rec(4, 2)]);
        assert_eq!(req.job.job_id, jid("j1"));
        let a = grant(&mut h, &req, 5);
        assert!(sends(&a).iter().any(|(_, m)| matches!(m, Message::StartRequest(_))));

        h.submit(one_gpu_job("j2"));
        assert!(reserves(&h.answer(vec![rec(4, 2)])).is_empty());

        h.recv("coordinator", CapacityAvailable {});
        assert!(reserves(&h.answer(vec![rec(5, 0)])).is_empty());
        h.check();
    }

    #[test]
    fn updates_in_flight_do_not_drop_the_assumption() {
        let mut h = coord();
        h.submit(one_gpu_job("j1"));
        let req = first_reserve(&mut h, vec![rec(4, 2)]);
        h.submit(one_gpu_job("j2"));
        assert!(h.lookup_id.is_none());
        grant(&mut h, &req, 10);
        for version in 5..10 {
            assert!(reserves(&h.answer(vec![rec(version, 2)])).is_empty());
            h.recv("coordinator", CapacityAvailable {});
        }
        assert!(reserves(&h.answer(vec![rec(10, 0)])).is_empty());
    }

    #[test]
    fn release_assumption_frees_gpus_before_the_record_catches_up() {
        let mut h = coord();
        h.submit(one_gpu_job("j1"));
        let req = first_reserve(&mut h, vec![rec(4, 2)]);
        grant(&mut h, &req, 5);
        h.submit(one_gpu_job("j2"));
        assert!(reserves(&h.answer(vec![rec(4, 2)])).is_empty());
        finish(&mut h, "j1", tag("w1", req.request_id.n), 6);
        let placed = first_reserve(&mut h, vec![rec(5, 0)]);
        assert_eq!(placed.job.job_id, jid("j2"));
    }

    #[test]
    fn record_from_before_grant_and_release_nets_to_free() {
        let mut h = coord();
        h.submit(one_gpu_job("j1"));
        let req = first_reserve(&mut h, vec![rec(4, 2)]);
        grant(&mut h, &req, 5);
        finish(&mut h, "j1", tag("w1", req.request_id.n), 6);
        h.submit(one_gpu_job("j2"));
        let placed = first_reserve(&mut h, vec![rec(4, 2)]);
        assert_eq!(placed.job.job_id, jid("j2"));
    }

    #[test]
    fn rejection_status_corrects_the_view_before_the_next_lookup() {
        let mut h = coord();
        h.submit(one_gpu_job("j1"));
        let req = first_reserve(&mut h, vec![rec(4, 2)]);
        h.submit(one_gpu_job("j2")); // arrives mid-round
        let current = rec(7, 0);
        let reply = ReserveReply {
            request_id: req.request_id,
            job_id: jid("j1"),
            granted: false,
            reservation_id: None,
            group: None,
            reason: Some("lacks free GPUs"),
            order_key: None,
            status: Some(current.clone()),
        };
        let a = h.recv("w1", reply);
        let kinds: Vec<MsgKind> = sends(&a).iter().map(|(_, m)| m.kind()).collect();
        assert_eq!(kinds, vec![MsgKind::StatusPush, MsgKind::LookupRequest]);
        match sends(&a)[0] {
            (to, Message::StatusPush(p)) => {
                assert_eq!(to, n("coordinator"));
                assert!(Arc::ptr_eq(&p.statuses[0], &current));
            }
            _ => unreachable!(),
        }
        h.check();
    }

    #[test]
    fn rejection_without_status_sends_no_correction() {
        let mut h = coord();
        h.submit(one_gpu_job("j1"));
        let req = first_reserve(&mut h, vec![rec(4, 2)]);
        let reply = ReserveReply {
            request_id: req.request_id,
            job_id: jid("j1"),
            granted: false,
            reservation_id: None,
            group: None,
            reason: Some("lacks free GPUs"),
            order_key: None,
            status: None,
        };
        let a = h.recv("w1", reply);
        assert!(!sends(&a).iter().any(|(_, m)| matches!(m, Message::StatusPush(_))));
    }

    // ---- forwarding, driven by hand --------

    const RING: &[&str] = &["a", "b", "c"];

    fn fwd_harness(me: &str, hold: f64) -> Harness {
        Harness::new(me, 0, RING, Some(hold), Some(0.25), 5)
    }
    fn rec2(id: &str, free: u32) -> Arc<Status> {
        status(id, 2, 1, 0, free)
    }

    #[test]
    fn unplaceable_head_is_forwarded_and_unblocks_the_queue() {
        let mut h = fwd_harness("a", 0.0);
        h.submit(job("big", 2));
        h.submit(job("small", 1));
        let a = h.answer(vec![rec2("b", 1)]);
        let f = forwards(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, n("b"));
        assert_eq!(f[0].1.job.job_id, jid("big"));
        assert_eq!(f[0].1.visited, vec![n("a")]);
        assert!(matches!(observed(&a)[..], [Metric::JobForwarded { to, .. }] if *to == n("b")));
        assert!(h.lookup_id.is_some());
        let a = h.answer(vec![rec2("b", 1)]);
        let r = reserves(&a);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].job.job_id, jid("small"));
        h.check();
    }

    #[test]
    fn unplaceable_job_is_held_before_it_is_forwarded() {
        let mut h = fwd_harness("a", 0.1);
        h.submit(job("big", 2));
        let a = h.answer(vec![rec2("b", 1)]);
        assert!(forwards(&a).is_empty());
        assert!(a.iter().any(|x| matches!(x, Action::SetTimer { key, delay } if key.kind == T_HOLD && *delay == 0.1)));
        h.now = 0.1;
        h.feed(Event::TimerFired(TimerKey::local(T_HOLD)));
        let a = h.answer(vec![rec2("b", 1)]);
        let f = forwards(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, n("b"));
    }

    #[test]
    fn held_job_is_placed_if_capacity_appears_during_the_hold() {
        let mut h = fwd_harness("a", 0.1);
        h.submit(job("big", 2));
        assert!(forwards(&h.answer(vec![rec2("b", 1)])).is_empty());
        h.now = 0.04;
        h.recv("b", ForwardAck { job_id: jid("x"), handoff_id: tag("y", 1) }); // no effect
        h.recv("b", CapacityAvailable {});
        let a = h.answer(vec![rec2("b", 2)]);
        assert_eq!(reserves(&a)[0].job.job_id, jid("big"));
    }

    #[test]
    fn forwarded_job_is_owned_by_the_receiver_and_continues_the_lap() {
        let mut h = fwd_harness("b", 0.0);
        let a = h.recv("a", ForwardJob { job: job("big", 2), visited: vec![n("a")], handoff_id: tag("a", 1) });
        assert!(!observed(&a).iter().any(|m| matches!(m, Metric::JobAccepted { .. })));
        assert!(h.lookup_id.is_some());
        let a = h.answer(vec![rec2("b", 0)]);
        let f = forwards(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, n("c"));
        assert_eq!(f[0].1.visited, vec![n("a"), n("b")]);

        // A resent handoff, or a second copy of a job being placed, is only acknowledged.
        let mut h2 = fwd_harness("b", 0.0);
        h2.recv("a", ForwardJob { job: job("x", 1), visited: vec![n("a")], handoff_id: tag("a", 1) });
        h2.lookup_id = None;
        for (from, v, ho) in [("a", "a", 1), ("c", "c", 2)] {
            let a = h2.recv(from, ForwardJob { job: job("x", 1), visited: vec![n(v)], handoff_id: tag(v, ho) });
            assert_eq!(a.len(), 1);
            assert!(matches!(&a[0], Action::Send { to, msg: Message::ForwardAck(_) } if *to == n(from)));
        }
    }

    #[test]
    fn lap_end_waits_for_the_retry_timer_then_starts_a_new_lap() {
        let mut h = fwd_harness("c", 0.0);
        h.recv("b", ForwardJob { job: job("big", 2), visited: vec![n("a"), n("b")], handoff_id: tag("b", 1) });
        let a = h.answer(vec![rec2("c", 0)]);
        assert!(forwards(&a).is_empty());
        assert!(a.iter().any(|x| matches!(x, Action::SetTimer { key, delay } if key.kind == T_RETRY && *delay == 0.25)));
        let a = h.feed(Event::TimerFired(TimerKey::local(T_RETRY)));
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::PlacementRetried { .. })));
        let a = h.answer(vec![rec2("c", 0)]);
        let f = forwards(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, n("a"));
        assert_eq!(f[0].1.visited, vec![n("c")]);
    }

    #[test]
    fn retry_timer_keeps_the_history_of_a_lap_still_in_progress() {
        let mut h = fwd_harness("b", 0.1);
        h.recv("a", ForwardJob { job: job("big", 2), visited: vec![n("a")], handoff_id: tag("a", 1) });
        assert!(forwards(&h.answer(vec![rec2("b", 0)])).is_empty()); // held
        h.now = 0.05;
        h.feed(Event::TimerFired(TimerKey::local(T_RETRY)));
        assert!(forwards(&h.answer(vec![rec2("b", 0)])).is_empty());
        h.now = 0.1;
        h.feed(Event::TimerFired(TimerKey::local(T_HOLD)));
        let a = h.answer(vec![rec2("b", 0)]);
        let f = forwards(&a);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].0, n("c"));
        assert_eq!(f[0].1.visited, vec![n("a"), n("b")]);
    }

    #[test]
    fn without_a_forwarding_policy_jobs_stay_put() {
        let mut h = Harness::new("a", 0, RING, None, Some(0.25), 5);
        h.submit(job("big", 2));
        assert!(forwards(&h.answer(vec![rec2("b", 0)])).is_empty());
    }

    // ---- message loss: forwarding handoffs ----------------------

    fn msg_loss_harness(me: &str) -> Harness {
        Harness::new(me, 0, RING, Some(0.0), None, 2)
    }
    fn forward_big_job(h: &mut Harness) -> (NodeId, ForwardJob) {
        let a = h.submit(job("big", 2));
        assert!(has_lookup(&a));
        let a = h.answer(vec![status("a", 2, 1, 0, 0)]);
        let f = forwards(&a);
        assert_eq!(f.len(), 1);
        (f[0].0, f[0].1.clone())
    }
    fn resend_timer(handoff: HandoffId) -> Event {
        Event::TimerFired(TimerKey::with2(128 + RT_FORWARD, handoff.node.0 as u64, handoff.n))
    }

    #[test]
    fn forwarded_job_is_kept_until_acknowledged() {
        let mut h = msg_loss_harness("a");
        let (to, fwd) = forward_big_job(&mut h);
        assert_eq!(to, n("b"));
        h.now = 1.0;
        let a = h.feed(resend_timer(fwd.handoff_id));
        assert_eq!(forwards(&a).len(), 1);
        assert_eq!(forwards(&a)[0].0, n("b"));
        h.now = 1.1;
        let a = h.recv("b", ForwardAck { job_id: jid("big"), handoff_id: fwd.handoff_id });
        assert!(matches!(&a[..], [Action::CancelTimer { .. }]));
        assert!(h.sched.jobs().is_empty());
        h.check();
    }

    #[test]
    fn resent_handoff_is_acknowledged_but_not_accepted_twice() {
        let mut h = msg_loss_harness("b");
        let big = job("big", 2);
        let msg = ForwardJob { job: big.clone(), visited: vec![n("a")], handoff_id: tag("a", 1) };
        let first = h.recv("a", msg.clone());
        assert!(has_lookup(&first));
        // Forwarded onward, so this scheduler no longer holds it.
        h.sched.st.remove_job(jid("big"));
        let a = h.recv("a", msg);
        assert_eq!(a.len(), 1);
        assert!(matches!(&a[0], Action::Send { to, msg: Message::ForwardAck(_) } if *to == n("a")));
        assert!(h.sched.jobs().is_empty());
    }

    #[test]
    fn unacknowledged_forward_is_abandoned_and_the_job_queued_here() {
        let mut h = msg_loss_harness("a");
        let (_, fwd) = forward_big_job(&mut h);
        h.now = 1.0;
        h.feed(resend_timer(fwd.handoff_id));
        h.now = 2.0;
        let a = h.feed(resend_timer(fwd.handoff_id));
        assert!(observed(&a).iter().any(
            |m| matches!(m, Metric::RequestAbandoned { to, request: "ForwardJob", .. } if *to == n("b"))
        ));
        assert!(has_lookup(&a));
        h.check();
    }

    #[test]
    fn job_that_laps_back_before_its_ack_is_taken_back() {
        let mut h = msg_loss_harness("a");
        let (_, fwd) = forward_big_job(&mut h);
        h.now = 0.5;
        let back = ForwardJob { job: job("big", 2), visited: vec![n("a"), n("b"), n("c")], handoff_id: tag("c", 1) };
        let a = h.recv("c", back);
        assert!(sends(&a).iter().any(|(to, m)| *to == n("c") && matches!(m, Message::ForwardAck(_))));
        assert!(a.iter().any(|x| matches!(x, Action::CancelTimer { key }
            if key.kind == 128 + RT_FORWARD && key.a == fwd.handoff_id.node.0 as u64 && key.b == fwd.handoff_id.n)));
        assert_eq!(h.sched.jobs()[&jid("big")].visited, vec![n("a"), n("b"), n("c"), n("a")]);
        h.check();
    }

    // ---- crashes and message loss: the scheduler's side ---------------

    /// Run j1 through reserve, grant and start on worker "w"; returns the reservation.
    fn start_job(h: &mut Harness, id: &str, worker: &str) -> Tag {
        h.submit(job(id, 1));
        let a = h.answer(vec![status(worker, 1, 1, 1, 1)]);
        let req = reserves(&a)[0].clone();
        let res = tag(worker, 100 + req.request_id.n);
        h.recv(worker, ReserveReply {
            request_id: req.request_id,
            job_id: jid(id),
            granted: true,
            reservation_id: Some(res),
            group: Some(0),
            reason: None,
            order_key: Some((1, 2)),
            status: None,
        });
        let a = h.recv(worker, StartReply { reservation_id: res, started: true, reason: None });
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::JobStarted { .. })));
        assert!(a.iter().any(|x| matches!(x, Action::SetTimer { key, delay } if key.kind == T_LIVENESS && *delay == 3.0)));
        res
    }

    #[test]
    fn missing_heartbeats_interrupt_a_running_job() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        let res = start_job(&mut h, "j1", "w");
        h.now = 2.0;
        h.recv("w", Heartbeat { reservation_ids: vec![res] });
        h.now = 3.0;
        let a = h.feed(Event::TimerFired(TimerKey::local(T_LIVENESS)));
        assert!(observed(&a).iter().all(|m| !matches!(m, Metric::JobInterrupted { .. })));
        assert!(a.iter().any(|x| matches!(x, Action::SetTimer { key, delay } if key.kind == T_LIVENESS && *delay == 2.0)));
        h.now = 5.0;
        let a = h.feed(Event::TimerFired(TimerKey::local(T_LIVENESS)));
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::JobInterrupted { reason, .. } if reason == "no heartbeat")));
        assert!(has_lookup(&a));
        assert_eq!(h.sched.st.n_pending, 1);
        h.check();
        // The late finish of the interrupted run still counts.
        let a = finish(&mut h, "j1", res, 3);
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::JobCompleted { .. })));
        assert!(h.sched.jobs().is_empty());
        h.check();
    }

    #[test]
    fn restart_is_noticed_from_the_new_incarnation_in_a_lookup() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        start_job(&mut h, "j1", "w");
        h.submit(job("j2", 1));
        let a = h.answer(vec![status("w", 1, 2, 0, 0)]);
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::JobInterrupted { reason, .. } if reason == "worker restarted")));
        h.check();
    }

    #[test]
    fn membership_death_interrupts_and_abandons_requests_at_once() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        // j1 running on w; j2 reserving on w.
        start_job(&mut h, "j1", "w");
        h.submit(job("j2", 1));
        let a = h.answer(vec![status("w", 1, 1, 5, 1)]);
        assert_eq!(reserves(&a).len(), 1);
        let dead = Member { node_id: n("w"), boot: 1, refute: 0, state: MemberState::Dead, address: None };
        let a = h.recv("a", MembershipChanged { changes: vec![dead] });
        let obs = observed(&a);
        assert!(obs.iter().any(|m| matches!(m, Metric::JobInterrupted { reason, .. } if reason == "member dead")));
        assert!(obs.iter().any(|m| matches!(m, Metric::RequestAbandoned { request: "ReserveRequest", .. })));
        assert_eq!(h.sched.st.n_pending, 2);
        assert!(has_lookup(&a));
        h.check();
    }

    #[test]
    fn leave_hands_every_job_to_the_next_scheduler() {
        let mut h = Harness::new("a", 0, RING, Some(0.0), None, 5);
        h.submit(job("j1", 1));
        h.submit(job("j2", 1));
        let a = h.feed(Event::Leave);
        let f = forwards(&a);
        assert_eq!(f.len(), 1 + 1);
        assert!(f.iter().all(|(to, _)| *to == n("b")));
        assert_eq!(h.sched.st.n_pending, 0);
        h.check();
    }

    #[test]
    fn abandoned_start_keeps_the_hold_so_the_finish_still_counts() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 2);
        h.submit(job("j1", 1));
        let a = h.answer(vec![status("w", 1, 1, 1, 1)]);
        let req = reserves(&a)[0].clone();
        let res = tag("w", 7);
        h.recv("w", ReserveReply {
            request_id: req.request_id,
            job_id: jid("j1"),
            granted: true,
            reservation_id: Some(res),
            group: Some(0),
            reason: None,
            order_key: Some((1, 2)),
            status: None,
        });
        let key = TimerKey::with2(128 + RT_START, res.node.0 as u64, res.n);
        h.feed(Event::TimerFired(key));
        let a = h.feed(Event::TimerFired(key));
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::RequestAbandoned { request: "StartRequest", .. })));
        let a = finish(&mut h, "j1", res, 3);
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::JobCompleted { .. })));
        assert!(h.sched.jobs().is_empty());
        h.check();
    }

    // ---- error paths ----------------------------

    #[test]
    fn resubmitting_a_known_or_finished_job_is_ignored() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        let res = start_job(&mut h, "j1", "w");
        assert!(h.submit(job("j1", 1)).is_empty());
        finish(&mut h, "j1", res, 3);
        assert!(h.submit(job("j1", 1)).is_empty());
        assert!(h.sched.jobs().is_empty());
        h.check();
    }

    #[test]
    fn duplicate_finish_is_acknowledged_but_completes_the_job_once() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        let res = start_job(&mut h, "j1", "w");
        let first = finish(&mut h, "j1", res, 3);
        assert_eq!(observed(&first).iter().filter(|m| matches!(m, Metric::JobCompleted { .. })).count(), 1);
        let dup = finish(&mut h, "j1", res, 3);
        assert!(observed(&dup).is_empty());
        assert!(matches!(&sends(&dup)[..], [(to, Message::FinishedAck(_))] if *to == n("w1")));
        // A finish for a reservation never seen is acknowledged and nothing else.
        let stray = finish(&mut h, "zz", tag("w", 12345), 9);
        assert!(observed(&stray).is_empty() && !has_lookup(&stray));
        assert_eq!(sends(&stray).len(), 1);
    }

    #[test]
    fn late_and_unknown_replies_are_ignored() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        h.submit(job("j1", 1));
        let req = first_reserve(&mut h, vec![status("w", 1, 1, 1, 1)]);
        // A reply to a request this scheduler never made.
        let bogus = ReserveReply {
            request_id: tag("a", 9999),
            job_id: jid("ghost"),
            granted: true,
            reservation_id: Some(tag("w", 5)),
            group: Some(0),
            reason: None,
            order_key: Some((1, 5)),
            status: None,
        };
        assert!(h.recv("w", bogus).is_empty());
        // StartReply, Heartbeat and ForwardAck for unknown things.
        assert!(h.recv("w", StartReply { reservation_id: tag("w", 77), started: true, reason: None }).is_empty());
        assert!(h.recv("w", Heartbeat { reservation_ids: vec![tag("w", 77)] }).is_empty());
        assert!(h.recv("w", ForwardAck { job_id: jid("ghost"), handoff_id: tag("x", 1) }).is_empty());
        // A lookup reply that does not match the open lookup.
        let stale = LookupReply { lookup_id: tag("a", 424242), candidates: vec![] };
        assert!(h.recv("a", stale).is_empty());
        // The real request is still outstanding and can be granted.
        grant(&mut h, &req, 2);
        assert_eq!(h.sched.jobs()[&jid("j1")].phase, Phase::Starting);
        h.check();
    }

    #[test]
    fn a_late_grant_after_abandoning_the_request_is_not_adopted() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 2);
        h.submit(job("j1", 1));
        let req = first_reserve(&mut h, vec![status("w", 1, 1, 1, 1)]);
        let key = TimerKey::with2(128 + RT_RESERVE, req.request_id.node.0 as u64, req.request_id.n);
        h.feed(Event::TimerFired(key));
        let a = h.feed(Event::TimerFired(key));
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::RequestAbandoned { request: "ReserveRequest", .. })));
        assert_eq!(h.sched.st.n_pending, 1);
        let late = grant(&mut h, &req, 2);
        assert!(late.is_empty());
        assert_eq!(h.sched.jobs()[&jid("j1")].phase, Phase::Pending);
        // A stale resend timer for the abandoned request does nothing.
        assert!(h.feed(Event::TimerFired(key)).is_empty());
        h.check();
    }

    #[test]
    fn a_failed_start_returns_the_job_to_the_queue_and_starts_a_round() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        h.submit(job("j1", 1));
        let req = first_reserve(&mut h, vec![status("w", 1, 1, 1, 1)]);
        let a = grant(&mut h, &req, 2);
        let start = sends(&a).into_iter().find_map(|(_, m)| if let Message::StartRequest(s) = m { Some(s.reservation_id) } else { None }).unwrap();
        let a = h.recv("w", StartReply { reservation_id: start, started: false, reason: Some("expired") });
        assert!(has_lookup(&a));
        assert_eq!(h.sched.jobs()[&jid("j1")].phase, Phase::Pending);
        h.check();
    }

    #[test]
    fn leaving_scheduler_accepts_no_new_work_on_its_own_and_forwards_new_arrivals() {
        let mut h = Harness::new("a", 0, RING, Some(0.0), None, 5);
        h.feed(Event::Leave);
        let a = h.submit(job("j9", 1));
        assert_eq!(forwards(&a).len(), 1);
        assert!(!has_lookup(&a));
        h.check();
    }

    #[test]
    fn worker_restart_in_membership_interrupts_but_alive_with_same_boot_does_not() {
        let mut h = Harness::new("a", 0, &["a", "w"], None, None, 5);
        start_job(&mut h, "j1", "w");
        let same = Member { node_id: n("w"), boot: 1, refute: 0, state: MemberState::Alive, address: None };
        let a = h.recv("a", MembershipChanged { changes: vec![same] });
        assert!(observed(&a).is_empty());
        let suspect = Member { node_id: n("w"), boot: 1, refute: 0, state: MemberState::Suspect, address: None };
        let a = h.recv("a", MembershipChanged { changes: vec![suspect] });
        assert!(observed(&a).is_empty());
        let newer = Member { node_id: n("w"), boot: 2, refute: 0, state: MemberState::Alive, address: None };
        let a = h.recv("a", MembershipChanged { changes: vec![newer] });
        assert!(observed(&a).iter().any(|m| matches!(m, Metric::JobInterrupted { reason, .. } if reason == "worker restarted")));
        let left = Member { node_id: n("w"), boot: 2, refute: 0, state: MemberState::Left, address: None };
        h.recv("a", MembershipChanged { changes: vec![left] });
        h.check();
    }
}
