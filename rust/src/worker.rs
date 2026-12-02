//! The worker component: owns a node's GPU groups
//! (mirrors `torchsched/worker.py`).

use std::sync::Arc;

use crate::interfaces::{Component, Ctx, WorkerRole};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::{GroupIndex, NodeId, RequestId, ReservationId, Tag};
use crate::types::messages::{
    FinishedAck, Heartbeat, JobFinished, Message, MsgKind, ReleaseReply, ReleaseRequest, ReserveReply,
    ReserveRequest, StartReply, StartRequest, StatusChanged,
};
use crate::node::NodeInfo;
use crate::retransmit::{Retransmitter, RtKey};
use crate::types::{Job, NodeSpec, Status};
use crate::util::{ord_map, FxMap, OrdMap};

const KIND_LEASE: u8 = 1;
const KIND_HEARTBEAT: u8 = 2;
/// Retransmitter key kind for `JobFinished`.
const RT_FINISHED: u8 = 1;

/// Tunables of a [`Worker`] (Python keyword arguments of `Worker.__init__`).
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    /// A reservation not started within this many seconds expires. Must be > 0.
    pub lease_seconds: f64,
    /// Seconds between resends of `JobFinished`.
    pub request_timeout: f64,
    /// Total sends of `JobFinished` (first send included).
    pub max_sends: u32,
    /// Heartbeat period while jobs run; `None` disables heartbeats. Must be > 0.
    pub heartbeat_interval: Option<f64>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        WorkerConfig { lease_seconds: 30.0, request_timeout: 1.0, max_sends: 5, heartbeat_interval: Some(1.0) }
    }
}

struct Reservation {
    job: Arc<Job>,
    group: GroupIndex,
    /// The scheduler that reserved it; only it may start it.
    holder: NodeId,
    request_id: RequestId,
    granted_key: (u64, u64),
    running: bool,
}

/// Grants reservations atomically, runs started jobs, and releases GPUs.
///
/// A reservation that is not started within `lease_seconds` expires.
/// `JobFinished` is resent until acknowledged (see [`WorkerConfig`]). While
/// jobs run, each scheduler with jobs here gets a periodic `Heartbeat`.
/// After `Leave`, new reservations are rejected. Every change to free GPUs
/// increments `version` and sends `StatusChanged` to this node.
pub struct Worker {
    node_id: NodeId,
    spec: NodeSpec,
    incarnation: u64,
    lease_seconds: f64,
    heartbeat_interval: Option<f64>,
    heartbeat_armed: bool,
    leaving: bool,
    version: u64,
    free: Vec<u32>,
    reservations: OrdMap<ReservationId, Reservation>,
    /// Granted requests by (scheduler, request_id), so a retried request
    /// gets the same grant instead of a second reservation.
    granted: FxMap<(NodeId, RequestId), ReservationId>,
    outbox: Retransmitter,
    next_id: u64,
}

fn lease_key(id: ReservationId) -> TimerKey {
    TimerKey::with2(KIND_LEASE, id.node.0 as u64, id.n)
}

impl Worker {
    /// Build the worker of the node described by `info`:
    /// `Worker::new(&info, WorkerConfig { lease_seconds, request_timeout,
    /// max_sends, heartbeat_interval })` (`WorkerConfig::default()` matches
    /// the Python defaults: 30.0, 1.0, 5, `Some(1.0)`).
    ///
    /// Fails (Python `ValueError`) if the node has no GPU group,
    /// `lease_seconds <= 0`, or `heartbeat_interval` is `Some(x)` with
    /// `x <= 0`. Reservation ids are
    /// `Tag::new(node_id, (incarnation << 40) | counter)`.
    pub fn new(info: &NodeInfo, config: WorkerConfig) -> Result<Worker, String> {
        if info.spec.gpus.is_empty() {
            return Err("a worker needs at least one GPU group".into());
        }
        if config.lease_seconds <= 0.0 {
            return Err("lease_seconds must be positive".into());
        }
        if matches!(config.heartbeat_interval, Some(h) if h <= 0.0) {
            return Err("heartbeat_interval must be positive".into());
        }
        Ok(Worker {
            node_id: info.spec.node_id,
            spec: info.spec.clone(),
            incarnation: info.incarnation,
            lease_seconds: config.lease_seconds,
            heartbeat_interval: config.heartbeat_interval,
            heartbeat_armed: false,
            leaving: false,
            version: 0,
            free: info.spec.gpus.iter().map(|g| g.count).collect(),
            reservations: ord_map(),
            granted: FxMap::default(),
            outbox: Retransmitter::new(config.request_timeout, config.max_sends),
            next_id: 0,
        })
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    fn make_status(&self, now: f64) -> Arc<Status> {
        Arc::new(Status {
            spec: self.spec.clone(),
            free_gpus: self.free.clone(),
            incarnation: self.incarnation,
            version: self.version,
            observed_at: now,
        })
    }

    fn reserve(&mut self, sender: NodeId, request: &ReserveRequest, now: f64, out: &mut Vec<Action>) {
        let job = &request.job;
        // to make sure that requests are idempotent
        if let Some(&existing) = self.granted.get(&(sender, request.request_id)) {
            let held = &self.reservations[&existing];
            out.push(Action::send(sender, self.grant_reply(request, existing, held, now)));
            return;
        }

        let (group, reason) = if self.leaving {
            (None, Some("node is leaving"))
        } else {
            self.choose_group(job, request.group, now)
        };
        let Some(group) = group else {
            out.push(Action::send(
                sender,
                ReserveReply {
                    request_id: request.request_id,
                    job_id: job.job_id,
                    granted: false,
                    reservation_id: None,
                    group: None,
                    reason,
                    order_key: None,
                    status: Some(self.make_status(now)),
                },
            ));
            return;
        };

        self.free[group] -= job.gpu_count;
        self.version += 1;
        let reservation_id = Tag::new(self.node_id, (self.incarnation << 40) | self.next_id);
        self.next_id += 1;
        let held = Reservation {
            job: job.clone(),
            group,
            holder: sender,
            request_id: request.request_id,
            granted_key: (self.incarnation, self.version),
            running: false,
        };
        let reply = self.grant_reply(request, reservation_id, &held, now);
        self.reservations.insert(reservation_id, held);
        self.granted.insert((sender, request.request_id), reservation_id);
        out.push(Action::send(sender, reply));
        out.push(Action::set_timer(lease_key(reservation_id), self.lease_seconds));
        out.push(self.changed(now));
    }

    fn choose_group(
        &self,
        job: &Job,
        requested: Option<GroupIndex>,
        now: f64,
    ) -> (Option<GroupIndex>, Option<&'static str>) {
        let Some(requested) = requested else {
            let status = self.make_status(now);
            return match status.fitting_groups(job).next() {
                Some(g) => (Some(g), None),
                None => (None, Some("no GPU group has room for the job")),
            };
        };
        let groups = &self.spec.gpus;
        if requested >= groups.len() || !job.can_use(&groups[requested]) {
            return (None, Some("requested GPU group cannot run the job"));
        }
        if self.free[requested] < job.gpu_count {
            return (None, Some("requested GPU group lacks free GPUs"));
        }
        (Some(requested), None)
    }

    fn start(&mut self, sender: NodeId, request: &StartRequest, out: &mut Vec<Action>) {
        let reservation_id = request.reservation_id;
        let Some(held) = self.reservations.get_mut(&reservation_id).filter(|h| h.holder == sender) else {
            out.push(Action::send(
                sender,
                StartReply { reservation_id, started: false, reason: Some("unknown or expired reservation") },
            ));
            return;
        };
        // check to make sure haven't already seen this msg
        if held.running {
            out.push(Action::send(sender, StartReply { reservation_id, started: true, reason: None }));
            return;
        }
        held.running = true;
        let gpu_type = self.spec.gpus[held.group].gpu_type;
        out.push(Action::cancel_timer(lease_key(reservation_id)));
        out.push(Action::Execute { reservation_id, job: held.job.clone(), group: held.group, gpu_type });
        out.push(Action::send(sender, StartReply { reservation_id, started: true, reason: None }));
        if let Some(interval) = self.heartbeat_interval {
            if !self.heartbeat_armed {
                self.heartbeat_armed = true;
                out.push(Action::set_timer(TimerKey::local(KIND_HEARTBEAT), interval));
            }
        }
    }

    fn heartbeat(&mut self, out: &mut Vec<Action>) {
        let mut running: OrdMap<NodeId, Vec<ReservationId>> = ord_map();
        for (id, held) in &self.reservations {
            if held.running {
                running.entry(held.holder).or_default().push(*id);
            }
        }
        if running.is_empty() {
            self.heartbeat_armed = false;
            return;
        }
        for (holder, ids) in running {
            out.push(Action::send(holder, Heartbeat { reservation_ids: ids }));
        }
        out.push(Action::set_timer(
            TimerKey::local(KIND_HEARTBEAT),
            self.heartbeat_interval.expect("heartbeat armed without interval"),
        ));
    }

    fn finished(
        &mut self,
        id: ReservationId,
        succeeded: bool,
        reason: Option<&'static str>,
        now: f64,
        out: &mut Vec<Action>,
    ) {
        if !matches!(self.reservations.get(&id), Some(h) if h.running) {
            return;
        }
        let held = self.release(id);
        let notice = JobFinished {
            job_id: held.job.job_id,
            reservation_id: id,
            succeeded,
            order_key: (self.incarnation, self.version),
            reason,
        };
        self.outbox.send(RtKey::tag(RT_FINISHED, id), held.holder, Message::from(notice), out);
        out.push(self.changed(now));
    }

    fn expire(&mut self, id: ReservationId, now: f64, out: &mut Vec<Action>) {
        if !matches!(self.reservations.get(&id), Some(h) if !h.running) {
            return;
        }
        self.release(id);
        out.push(self.changed(now));
    }

    fn release_request(&mut self, sender: NodeId, id: ReservationId, now: f64, out: &mut Vec<Action>) {
        out.push(Action::send(sender, ReleaseReply { reservation_id: id }));
        if matches!(self.reservations.get(&id), Some(h) if h.holder == sender && !h.running) {
            self.release(id);
            out.push(Action::cancel_timer(lease_key(id)));
            out.push(self.changed(now));
        }
    }

    fn release(&mut self, id: ReservationId) -> Reservation {
        let held = self.reservations.shift_remove(&id).expect("release of unknown reservation");
        self.granted.remove(&(held.holder, held.request_id));
        self.free[held.group] += held.job.gpu_count;
        self.version += 1;
        held
    }

    fn grant_reply(&self, request: &ReserveRequest, id: ReservationId, held: &Reservation, now: f64) -> ReserveReply {
        ReserveReply {
            request_id: request.request_id,
            job_id: held.job.job_id,
            granted: true,
            reservation_id: Some(id),
            group: Some(held.group),
            reason: None,
            order_key: Some(held.granted_key),
            status: if request.group.is_none() { Some(self.make_status(now)) } else { None },
        }
    }

    fn changed(&self, now: f64) -> Action {
        Action::send(self.node_id, StatusChanged { status: self.make_status(now) })
    }
}

impl Component for Worker {
    fn accepts(&self) -> &'static [EventKind] {
        &[
            EventKind::Msg(MsgKind::ReleaseRequest),
            EventKind::Msg(MsgKind::ReserveRequest),
            EventKind::Msg(MsgKind::StartRequest),
            EventKind::ExecutionFinished,
            EventKind::Msg(MsgKind::FinishedAck),
        ]
    }

    fn handle(&mut self, event: &Event, now: f64, _ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        match event {
            Event::Leave => self.leaving = true,
            Event::Received { sender, msg } => match msg {
                Message::ReleaseRequest(ReleaseRequest { reservation_id }) => {
                    self.release_request(*sender, *reservation_id, now, out)
                }
                Message::ReserveRequest(request) => self.reserve(*sender, request, now, out),
                Message::StartRequest(request) => self.start(*sender, request, out),
                Message::FinishedAck(FinishedAck { reservation_id }) => {
                    self.outbox.acknowledged(&RtKey::tag(RT_FINISHED, *reservation_id), out)
                }
                _ => {}
            },
            Event::ExecutionFinished { reservation_id, succeeded, reason } => {
                self.finished(*reservation_id, *succeeded, *reason, now, out)
            }
            Event::TimerFired(key) => {
                if let Some(rt) = RtKey::from_timer(key) {
                    // A scheduler that never acknowledges is gone; stop resending.
                    self.outbox.timed_out(&rt, out);
                } else if key.kind == KIND_LEASE {
                    self.expire(Tag::new(NodeId(key.a as u32), key.b), now, out)
                } else if key.kind == KIND_HEARTBEAT {
                    self.heartbeat(out)
                }
            }
            _ => {}
        }
    }
}

impl WorkerRole for Worker {
    fn status(&self, now: f64) -> Arc<Status> {
        self.make_status(now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ids::{GpuType, JobId};
    use crate::retransmit::RESEND_KIND_BASE;
    use crate::testkit::{info, StubMembership};
    use crate::types::GpuGroup;

    fn spec() -> NodeSpec {
        NodeSpec::new(
            NodeId::new("w1"),
            vec![
                GpuGroup { gpu_type: GpuType::new("L40"), count: 2, vram_gb: 48.0 },
                GpuGroup { gpu_type: GpuType::new("A100"), count: 4, vram_gb: 80.0 },
            ],
        )
    }

    struct H {
        info: NodeInfo,
        stub: StubMembership,
        w: Worker,
    }

    impl H {
        fn new(lease: f64) -> H {
            let mut i = info(spec());
            i.incarnation = 3;
            let w = Worker::new(&i, WorkerConfig { lease_seconds: lease, ..Default::default() }).unwrap();
            H { info: i, stub: StubMembership::new(&[], &[]), w }
        }
        fn handle(&mut self, ev: Event, now: f64) -> Vec<Action> {
            let ctx = self.info.ctx(Some(&self.stub), None);
            let mut out = Vec::new();
            self.w.handle(&ev, now, &ctx, &mut out);
            out
        }
        fn recv(&mut self, sender: &str, msg: impl Into<Message>, now: f64) -> Vec<Action> {
            self.handle(Event::Received { sender: NodeId::new(sender), msg: msg.into() }, now)
        }
        fn reserve(&mut self, rid: u64, j: Arc<Job>, group: Option<usize>, sender: &str, now: f64) -> Vec<Action> {
            let request = ReserveRequest { request_id: Tag::new(NodeId::new("sched"), rid), job: j, group };
            self.recv(sender, request, now)
        }
    }

    fn job(id: &str, gpus: u32, vram: f64, runtimes: &[(&str, f64)]) -> Arc<Job> {
        Arc::new(Job {
            job_id: JobId::new(id),
            gpu_count: gpus,
            min_vram_gb: vram,
            runtime_by_gpu: runtimes.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(),
        })
    }
    fn j1() -> Arc<Job> {
        job("j1", 2, 40.0, &[("L40", 4.0), ("A100", 2.0)])
    }
    fn j2() -> Arc<Job> {
        job("j2", 2, 40.0, &[("L40", 4.0), ("A100", 2.0)])
    }

    fn replies(actions: &[Action]) -> Vec<ReserveReply> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { msg: Message::ReserveReply(r), .. } => Some(r.clone()),
                _ => None,
            })
            .collect()
    }
    fn changes(actions: &[Action]) -> Vec<Arc<Status>> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { msg: Message::StatusChanged(c), .. } => Some(c.status.clone()),
                _ => None,
            })
            .collect()
    }
    fn start_replies(actions: &[Action]) -> Vec<StartReply> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { msg: Message::StartReply(r), .. } => Some(r.clone()),
                _ => None,
            })
            .collect()
    }
    fn dests(actions: &[Action]) -> Vec<&'static str> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { to, .. } => Some(to.name()),
                _ => None,
            })
            .collect()
    }
    fn one<T>(mut v: Vec<T>) -> T {
        assert_eq!(v.len(), 1);
        v.pop().unwrap()
    }
    fn granted(h: &mut H, rid: u64, group: Option<usize>) -> ReservationId {
        one(replies(&h.reserve(rid, j1(), group, "sched", 0.0))).reservation_id.unwrap()
    }
    fn has_timer(actions: &[Action], key: TimerKey, delay: f64) -> bool {
        actions.iter().any(|a| matches!(a, Action::SetTimer { key: k, delay: d } if *k == key && *d == delay))
    }

    #[test]
    fn reserve_grants_atomically_and_reports_the_change() {
        let mut h = H::new(10.0);
        let actions = h.reserve(1, j1(), Some(1), "sched", 0.0);
        let reply = one(replies(&actions));
        assert!(reply.granted && reply.group == Some(1) && reply.job_id == JobId::new("j1"));
        let rid = reply.reservation_id.unwrap();
        assert_eq!((rid.node, rid.n), (NodeId::new("w1"), 3 << 40));
        assert_eq!(reply.order_key, Some((3, 1)));
        assert!(has_timer(&actions, lease_key(rid), 10.0));
        assert_eq!(one(changes(&actions)).free_gpus, vec![2, 2]);
        assert_eq!(h.w.status(1.0).free_gpus, vec![2, 2]);
        assert_eq!(h.w.status(1.0).order_key(), (3, 1));
        let mut d = dests(&actions);
        d.sort();
        d.dedup();
        assert_eq!(d, vec!["sched", "w1"]);
    }

    #[test]
    fn reserve_rejects_without_changing_state() {
        let mut h = H::new(10.0);
        let cases: Vec<(Arc<Job>, Option<usize>, &str)> = vec![
            (job("j1", 3, 40.0, &[("L40", 4.0), ("A100", 2.0)]), Some(0), "cannot run"),
            (job("j1", 2, 64.0, &[("L40", 4.0), ("A100", 2.0)]), Some(0), "cannot run"),
            (job("j1", 2, 40.0, &[("H100", 1.0)]), None, "no GPU group"),
            (j1(), Some(7), "cannot run"),
        ];
        for (j, group, reason) in cases {
            let actions = h.reserve(1, j, group, "sched", 0.0);
            let reply = one(replies(&actions));
            assert!(!reply.granted && reply.reason.unwrap().contains(reason));
            assert!(changes(&actions).is_empty());
        }
        assert_eq!(h.w.status(0.0).free_gpus, vec![2, 4]);
        assert_eq!(h.w.version(), 0);

        h.reserve(1, j1(), Some(0), "sched", 0.0);
        let reply = one(replies(&h.reserve(2, j2(), Some(0), "sched", 0.0)));
        assert!(!reply.granted && reply.reason.unwrap().contains("lacks free GPUs"));
    }

    #[test]
    fn rejection_carries_current_status_and_grant_does_not() {
        let mut h = H::new(10.0);
        let grant = one(replies(&h.reserve(1, j1(), Some(0), "sched", 1.0)));
        assert!(grant.granted && grant.status.is_none());
        let reject = one(replies(&h.reserve(2, j2(), Some(0), "sched", 2.0)));
        assert!(!reject.granted);
        let status = reject.status.unwrap();
        assert_eq!(*status, *h.w.status(2.0));
        assert_eq!(status.free_gpus, vec![0, 4]);
        assert_eq!(status.order_key(), (3, 1));
    }

    #[test]
    fn unspecified_group_takes_the_first_that_fits() {
        let mut h = H::new(10.0);
        let first = one(replies(&h.reserve(1, j1(), None, "sched", 0.0)));
        let second = one(replies(&h.reserve(2, j2(), None, "sched", 0.0)));
        assert_eq!((first.group, second.group), (Some(0), Some(1)));
        assert!(first.status.is_some());
    }

    #[test]
    fn duplicate_request_repeats_the_grant() {
        let mut h = H::new(10.0);
        let first = one(replies(&h.reserve(1, j1(), None, "sched", 0.0)));
        let again = h.reserve(1, j1(), None, "sched", 0.0);
        let again_reply = one(replies(&again));
        assert_eq!(again_reply.reservation_id, first.reservation_id);
        assert_eq!(again_reply.order_key, first.order_key);
        assert!(changes(&again).is_empty());
        assert_eq!(h.w.status(0.0).free_gpus, vec![0, 4]);
        // The same request id from another scheduler is a different request.
        let other = one(replies(&h.reserve(1, j1(), Some(1), "sched-2", 0.0)));
        assert_ne!(other.reservation_id, first.reservation_id);
    }

    #[test]
    fn start_runs_the_job_and_finishing_releases_gpus() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, Some(1));

        let actions = h.recv("sched", StartRequest { reservation_id: rid }, 1.0);
        assert!(actions.iter().any(|a| matches!(a, Action::CancelTimer { key } if *key == lease_key(rid))));
        assert!(actions.iter().any(|a| matches!(a,
            Action::Execute { reservation_id, job, group: 1, gpu_type }
                if *reservation_id == rid && **job == *j1() && *gpu_type == GpuType::new("A100"))));
        let sr = one(start_replies(&actions));
        assert!(sr.started && sr.reservation_id == rid);
        // Starting twice is harmless.
        let again = h.recv("sched", StartRequest { reservation_id: rid }, 1.5);
        assert_eq!(again.len(), 1);
        assert!(one(start_replies(&again)).started);

        let actions = h.handle(Event::ExecutionFinished { reservation_id: rid, succeeded: true, reason: None }, 3.0);
        let notice = actions
            .iter()
            .find_map(|a| match a {
                Action::Send { msg: Message::JobFinished(n), .. } => Some(n.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(notice.job_id, JobId::new("j1"));
        assert_eq!((notice.reservation_id, notice.succeeded, notice.order_key), (rid, true, (3, 2)));
        assert_eq!(dests(&actions), vec!["sched", "w1"]);
        assert_eq!(h.w.status(3.0).free_gpus, vec![2, 4]);
        // A duplicate finish is ignored.
        let dup = h.handle(Event::ExecutionFinished { reservation_id: rid, succeeded: true, reason: None }, 3.0);
        assert!(dup.is_empty());
    }

    #[test]
    fn only_the_holder_can_start_a_reservation() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        let actions = h.recv("intruder", StartRequest { reservation_id: rid }, 1.0);
        assert!(!one(start_replies(&actions)).started);
        assert!(!actions.iter().any(|a| matches!(a, Action::Execute { .. })));
    }

    #[test]
    fn lease_expiry_releases_and_blocks_a_late_start() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        let actions = h.handle(Event::TimerFired(lease_key(rid)), 10.0);
        assert_eq!(one(changes(&actions)).free_gpus, vec![2, 4]);
        let late = one(start_replies(&h.recv("sched", StartRequest { reservation_id: rid }, 11.0)));
        assert!(!late.started && late.reason.unwrap().contains("expired"));
        // Once released, the request id can be granted again.
        let fresh = one(replies(&h.reserve(1, j1(), None, "sched", 11.0)));
        assert!(fresh.granted && fresh.reservation_id != Some(rid));
    }

    #[test]
    fn lease_timer_after_start_does_nothing() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        h.recv("sched", StartRequest { reservation_id: rid }, 1.0);
        assert!(h.handle(Event::TimerFired(lease_key(rid)), 10.0).is_empty());
        assert_eq!(h.w.status(10.0).free_gpus, vec![0, 4]);
    }

    #[test]
    fn worker_requires_gpus_and_a_positive_lease() {
        let none = info(NodeSpec::new(NodeId::new("coordinator"), vec![]));
        assert!(Worker::new(&none, WorkerConfig::default()).is_err());
        let i = info(spec());
        assert!(Worker::new(&i, WorkerConfig { lease_seconds: 0.0, ..Default::default() }).is_err());
        assert!(Worker::new(&i, WorkerConfig { heartbeat_interval: Some(0.0), ..Default::default() }).is_err());
    }

    #[test]
    fn finished_is_resent_until_acked_and_heartbeats_stop() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        let actions = h.recv("sched", StartRequest { reservation_id: rid }, 1.0);
        assert!(has_timer(&actions, TimerKey::local(KIND_HEARTBEAT), 1.0));
        let hb = h.handle(Event::TimerFired(TimerKey::local(KIND_HEARTBEAT)), 2.0);
        assert!(matches!(&hb[0], Action::Send { msg: Message::Heartbeat(b), .. } if b.reservation_ids == vec![rid]));
        assert!(has_timer(&hb, TimerKey::local(KIND_HEARTBEAT), 1.0));

        h.handle(Event::ExecutionFinished { reservation_id: rid, succeeded: false, reason: Some("boom") }, 3.0);
        let rt = TimerKey::with2(RESEND_KIND_BASE + RT_FINISHED, rid.node.0 as u64, rid.n);
        let resend = h.handle(Event::TimerFired(rt), 4.0);
        assert!(matches!(&resend[0], Action::Send { msg: Message::JobFinished(_), .. }));
        let ack = h.recv("sched", FinishedAck { reservation_id: rid }, 4.5);
        assert!(matches!(ack[0], Action::CancelTimer { .. }));
        assert!(h.handle(Event::TimerFired(rt), 5.0).is_empty());
        // No jobs running: the heartbeat timer disarms itself.
        assert!(h.handle(Event::TimerFired(TimerKey::local(KIND_HEARTBEAT)), 6.0).is_empty());
    }

    #[test]
    fn release_request_and_leave() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        let wrong = h.recv("intruder", ReleaseRequest { reservation_id: rid }, 1.0);
        assert_eq!(wrong.len(), 1);
        let ok = h.recv("sched", ReleaseRequest { reservation_id: rid }, 1.0);
        assert_eq!(ok.len(), 3);
        assert_eq!(h.w.status(1.0).free_gpus, vec![2, 4]);
        h.handle(Event::Leave, 2.0);
        let reply = one(replies(&h.reserve(2, j2(), None, "sched", 2.0)));
        assert!(!reply.granted && reply.reason == Some("node is leaving"));
    }

    // ---- error paths beyond the Python suite ----------------------------

    #[test]
    fn release_of_a_running_or_unknown_reservation_is_acknowledged_but_changes_nothing() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        h.recv("sched", StartRequest { reservation_id: rid }, 1.0);
        let free = h.w.status(1.0).free_gpus.clone();
        let version = h.w.version();
        let a = h.recv("sched", ReleaseRequest { reservation_id: rid }, 2.0);
        assert!(matches!(&a[..], [Action::Send { msg: Message::ReleaseReply(_), .. }]));
        let unknown = Tag::new(NodeId::new("w1"), 999);
        let a = h.recv("sched", ReleaseRequest { reservation_id: unknown }, 2.0);
        assert!(matches!(&a[..], [Action::Send { msg: Message::ReleaseReply(_), .. }]));
        assert_eq!((h.w.status(2.0).free_gpus.clone(), h.w.version()), (free, version));
        // Releasing twice after a real release is harmless as well.
        let rid2 = granted(&mut h, 2, None);
        assert_eq!(h.recv("sched", ReleaseRequest { reservation_id: rid2 }, 3.0).len(), 3);
        assert_eq!(h.recv("sched", ReleaseRequest { reservation_id: rid2 }, 3.0).len(), 1);
    }

    #[test]
    fn same_request_id_from_different_schedulers_is_not_a_duplicate() {
        let mut h = H::new(10.0);
        let a = one(replies(&h.reserve(1, j1(), None, "s1", 0.0)));
        let b = one(replies(&h.reserve(1, j2(), None, "s2", 0.0)));
        assert!(a.granted && b.granted && a.reservation_id != b.reservation_id);
        // Only the holder can start its own reservation.
        let wrong = h.recv("s2", StartRequest { reservation_id: a.reservation_id.unwrap() }, 1.0);
        assert!(!one(start_replies(&wrong)).started);
    }

    #[test]
    fn a_retried_request_is_still_answered_while_leaving_but_new_ones_are_not() {
        let mut h = H::new(10.0);
        let rid = granted(&mut h, 1, None);
        h.handle(Event::Leave, 1.0);
        let again = one(replies(&h.reserve(1, j1(), None, "sched", 2.0)));
        assert!(again.granted && again.reservation_id == Some(rid));
        let fresh = one(replies(&h.reserve(2, j2(), None, "sched", 2.0)));
        assert!(!fresh.granted);
        // The granted work can still start and run.
        let s = h.recv("sched", StartRequest { reservation_id: rid }, 3.0);
        assert!(one(start_replies(&s)).started);
    }

    #[test]
    fn a_rejected_request_is_not_remembered_so_a_retry_can_succeed_later() {
        let mut h = H::new(10.0);
        let held = granted(&mut h, 1, Some(0));
        let big = job("j3", 2, 40.0, &[("L40", 1.0)]);
        let no = one(replies(&h.reserve(7, big.clone(), Some(0), "sched", 1.0)));
        assert!(!no.granted);
        h.recv("sched", ReleaseRequest { reservation_id: held }, 2.0);
        let yes = one(replies(&h.reserve(7, big, Some(0), "sched", 3.0)));
        assert!(yes.granted);
    }

    #[test]
    fn finished_notice_is_sent_at_most_max_sends_times() {
        let i = info(spec());
        let w = Worker::new(&i, WorkerConfig { max_sends: 3, ..Default::default() }).unwrap();
        let mut h = H { info: i, stub: StubMembership::new(&[], &[]), w };
        let rid = granted(&mut h, 1, None);
        h.recv("sched", StartRequest { reservation_id: rid }, 1.0);
        let first = h.handle(Event::ExecutionFinished { reservation_id: rid, succeeded: true, reason: None }, 2.0);
        let mut sent = first.iter().filter(|a| matches!(a, Action::Send { msg: Message::JobFinished(_), .. })).count();
        let rt = TimerKey::with2(RESEND_KIND_BASE + RT_FINISHED, rid.node.0 as u64, rid.n);
        for step in 0..6 {
            let a = h.handle(Event::TimerFired(rt), 3.0 + step as f64);
            sent += a.iter().filter(|a| matches!(a, Action::Send { msg: Message::JobFinished(_), .. })).count();
        }
        assert_eq!(sent, 3);
    }

    #[test]
    fn heartbeats_rearm_after_the_worker_goes_idle() {
        let mut h = H::new(10.0);
        let r1 = granted(&mut h, 1, None);
        h.recv("sched", StartRequest { reservation_id: r1 }, 1.0);
        h.handle(Event::ExecutionFinished { reservation_id: r1, succeeded: true, reason: None }, 2.0);
        assert!(h.handle(Event::TimerFired(TimerKey::local(KIND_HEARTBEAT)), 2.5).is_empty());
        let r2 = granted(&mut h, 2, None);
        let a = h.recv("sched", StartRequest { reservation_id: r2 }, 3.0);
        assert!(has_timer(&a, TimerKey::local(KIND_HEARTBEAT), 1.0));
    }

    #[test]
    fn heartbeats_list_each_holders_reservations_separately() {
        let mut h = H::new(10.0);
        let a = one(replies(&h.reserve(1, job("x", 1, 40.0, &[("A100", 1.0)]), None, "s1", 0.0))).reservation_id.unwrap();
        let b = one(replies(&h.reserve(2, job("y", 1, 40.0, &[("A100", 1.0)]), None, "s2", 0.0))).reservation_id.unwrap();
        h.recv("s1", StartRequest { reservation_id: a }, 1.0);
        h.recv("s2", StartRequest { reservation_id: b }, 1.0);
        let hb = h.handle(Event::TimerFired(TimerKey::local(KIND_HEARTBEAT)), 2.0);
        let beats: Vec<_> = hb
            .iter()
            .filter_map(|x| match x {
                Action::Send { to, msg: Message::Heartbeat(m) } => Some((to.name(), m.reservation_ids.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(beats, vec![("s1", vec![a]), ("s2", vec![b])]);
    }
}
