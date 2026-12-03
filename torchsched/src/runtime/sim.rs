//! A deterministic discrete-event runtime for experiments and tests.
//!
//! Events are processed in time order, ties broken by scheduling order, so
//! runs are deterministic. Every network message takes `latency` seconds;
//! a message a node sends to itself arrives at the same time and is not
//! counted as network traffic.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::Arc;

use crate::types::events::{Action, Event, TimerKey};
use crate::types::ids::{GroupIndex, JobId, NodeId, ReservationId};
use crate::types::messages::{wire_size, Message, MsgKind};
use crate::types::metrics::Metric;
use crate::node::Node;
use crate::scenarios::{is_dropped, MessageLoss, Partition};
use crate::types::Job;
use crate::util::{ord_map, ord_set, FxMap, OrdMap, OrdSet, Rng};

#[derive(Clone, Debug)]
pub struct Observation {
    pub time: f64,
    pub node_id: NodeId,
    pub metric: Metric,
}

/// When a job actually ran, as seen by the worker that ran it.
#[derive(Clone, Debug)]
pub struct Execution {
    pub node_id: NodeId,
    pub job_id: JobId,
    pub group: GroupIndex,
    pub gpu_count: u32,
    pub start: f64,
    pub end: f64,
    /// Its worker crashed before it finished.
    pub interrupted: bool,
}

/// Counts by message kind, indexable by `MsgKind`.
#[derive(Clone, Debug)]
pub struct KindCounter(pub Vec<u64>);

impl Default for KindCounter {
    fn default() -> Self {
        KindCounter(vec![0; MsgKind::ALL.len()])
    }
}

impl KindCounter {
    pub fn add(&mut self, kind: MsgKind, n: u64) {
        self.0[kind as usize] += n;
    }
    pub fn get(&self, kind: MsgKind) -> u64 {
        self.0[kind as usize]
    }
    pub fn total(&self) -> u64 {
        self.0.iter().sum()
    }
    /// Nonzero entries by kind name.
    pub fn named(&self) -> Vec<(&'static str, u64)> {
        MsgKind::ALL.iter().filter(|k| self.get(**k) > 0).map(|k| (k.name(), self.get(*k))).collect()
    }
}

#[derive(Default)]
pub struct SimResult {
    pub end_time: f64,
    pub observations: Vec<Observation>,
    /// In finish order.
    pub executions: Vec<Execution>,
    /// Network messages by type (includes dropped ones).
    pub messages: KindCounter,
    /// Encoded size of network messages by type.
    pub message_bytes: KindCounter,
    /// Messages addressed to unknown nodes.
    pub undeliverable: u64,
    /// Seconds each node spent handling events, under a `ServiceModel`.
    pub busy_seconds: OrdMap<NodeId, f64>,
    /// Network messages dropped by loss/partition or a down receiver.
    pub dropped: KindCounter,
    /// Jobs lost with a crashed scheduler (or submitted to a down node),
    /// unless another scheduler later completed a copy.
    pub lost_jobs: OrdSet<JobId>,
}

/// How long a node is busy handling one event, in seconds. A request that
/// arrives over the network (a message from another node, or a submitted job)
/// takes `per_event`, plus `per_status` for every `Status` record it carries.
/// Scheduling takes `per_check` for every time the node examined a candidate
/// while handling the event. A node's timers and messages to itself stay in
/// process (as in the HTTP runtime), so they pay for scheduling only, though
/// they still wait their turn on a busy node.
#[derive(Clone, Copy, Debug)]
pub struct ServiceModel {
    pub per_event: f64,
    pub per_status: f64,
    pub per_check: f64,
}

impl ServiceModel {
    /// Validated constructor (times must be nonnegative).
    pub fn new(per_event: f64, per_status: f64, per_check: f64) -> Result<ServiceModel, String> {
        if !(per_event >= 0.0) || !(per_status >= 0.0) || !(per_check >= 0.0) {
            return Err("service times must be non-negative".into());
        }
        Ok(ServiceModel { per_event, per_status, per_check })
    }

    pub fn cost(&self, node: NodeId, event: &Event, checks: u64) -> f64 {
        let remote = match event {
            Event::Received { sender, .. } => *sender != node,
            Event::JobSubmitted(_) => true,
            _ => false,
        };
        let request =
            if remote { self.per_event + self.per_status * status_count(event) as f64 } else { 0.0 };
        request + self.per_check * checks as f64
    }
}

fn status_count(event: &Event) -> usize {
    let Event::Received { msg, .. } = event else { return 0 };
    match msg {
        Message::StatusPush(m) => m.statuses.len(),
        Message::LookupReply(m) => m.candidates.len(),
        Message::StatusChanged(_) | Message::ProbeReply(_) => 1,
        Message::ReserveReply(m) if m.status.is_some() => 1,
        _ => 0,
    }
}

enum Item {
    Node(Event),
    Crash { restart_at: Option<f64> },
    Restart,
    /// A node added with `add_node` comes up for the first time.
    Start,
}

struct Queued {
    time: f64,
    seq: u64,
    node: NodeId,
    item: Item,
    timer_token: Option<u64>,
}

impl PartialEq for Queued {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Queued {}
impl PartialOrd for Queued {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Queued {
    // BinaryHeap is a max-heap: reverse so the earliest (time, seq) pops first.
    fn cmp(&self, o: &Self) -> Ordering {
        o.time.total_cmp(&self.time).then(o.seq.cmp(&self.seq))
    }
}

pub struct Simulator {
    pub nodes: OrdMap<NodeId, Node>,
    pub latency: f64,
    pub losses: Vec<MessageLoss>,
    pub partitions: Vec<Partition>,
    pub now: f64,
    pub result: SimResult,
    pub service: Option<ServiceModel>,
    loss_rng: Rng,
    pq: BinaryHeap<Queued>,
    seq: u64,
    timers: FxMap<(NodeId, TimerKey), u64>,
    /// Submitted jobs not yet completed or failed.
    unfinished: OrdSet<JobId>,
    running: FxMap<(NodeId, ReservationId), (Arc<Job>, GroupIndex, u32, f64)>,
    down: OrdSet<NodeId>,
    busy: FxMap<NodeId, f64>,
    buf: Vec<Action>,
}

impl Simulator {
    pub fn new(nodes: Vec<Node>, latency: f64, seed: u64, service: Option<ServiceModel>) -> Simulator {
        assert!(latency >= 0.0, "latency must be nonnegative");
        let mut map = ord_map();
        for node in nodes {
            let id = node.node_id();
            assert!(map.insert(id, node).is_none(), "duplicate node {id}");
        }
        let mut sim = Simulator {
            nodes: map,
            latency,
            losses: Vec::new(),
            partitions: Vec::new(),
            now: 0.0,
            result: SimResult::default(),
            service,
            loss_rng: Rng::seeded(seed, &[], "loss"),
            pq: BinaryHeap::new(),
            seq: 0,
            timers: FxMap::default(),
            unfinished: ord_set(),
            running: FxMap::default(),
            down: ord_set(),
            busy: FxMap::default(),
            buf: Vec::new(),
        };
        let ids: Vec<NodeId> = sim.nodes.keys().copied().collect();
        for id in ids {
            sim.schedule(0.0, id, Item::Node(Event::Boot), None);
        }
        sim
    }

    pub fn submit(&mut self, job: Arc<Job>, at: f64, node_id: NodeId) {
        assert!(self.nodes.contains_key(&node_id), "unknown node {node_id}");
        assert!(at >= self.now, "cannot submit a job in the past");
        self.unfinished.insert(job.job_id);
        self.schedule(at, node_id, Item::Node(Event::JobSubmitted(job)), None);
    }

    /// Bring `node` up at `at`. Until then it is down: messages to it are lost.
    pub fn add_node(&mut self, node: Node, at: f64) {
        let id = node.node_id();
        assert!(!self.nodes.contains_key(&id), "duplicate node {id}");
        assert!(at >= self.now, "cannot add a node in the past");
        self.nodes.insert(id, node);
        self.down.insert(id);
        self.schedule(at, id, Item::Start, None);
    }

    /// Deliver `Leave` at `at`, and take the node down at `at + grace`.
    pub fn leave(&mut self, node_id: NodeId, at: f64, grace: f64) {
        assert!(self.nodes.contains_key(&node_id), "unknown node {node_id}");
        assert!(at >= self.now && grace >= 0.0);
        self.schedule(at, node_id, Item::Node(Event::Leave), None);
        self.schedule(at + grace, node_id, Item::Crash { restart_at: None }, None);
    }

    /// Crash `node_id` at `at`, restarting it at `restart_at` if given.
    pub fn crash(&mut self, node_id: NodeId, at: f64, restart_at: Option<f64>) {
        let node = self.nodes.get(&node_id).unwrap_or_else(|| panic!("unknown node {node_id}"));
        assert!(at >= self.now, "cannot crash a node in the past");
        if let Some(r) = restart_at {
            assert!(r > at, "restart_at must be after at");
            assert!(node.rebuild.is_some(), "node {node_id} cannot be rebuilt");
        }
        self.schedule(at, node_id, Item::Crash { restart_at }, None);
    }

    /// Process events until none remain or the next one is after `until`.
    /// With `until_jobs_done` also stop once every submitted job completed
    /// or failed (periodic protocols never run out of events).
    pub fn run(&mut self, until: Option<f64>, until_jobs_done: bool) -> &SimResult {
        while let Some(top) = self.pq.peek() {
            if until.map_or(false, |u| top.time > u) {
                break;
            }
            if until_jobs_done && self.unfinished.is_empty() {
                break;
            }
            let Queued { time, node, item, timer_token, .. } = self.pq.pop().unwrap();
            let serviced = self.service.is_some()
                && matches!(&item, Item::Node(ev) if !matches!(ev, Event::ExecutionFinished { .. }));
            if serviced {
                if let Some(&b) = self.busy.get(&node) {
                    if b > time {
                        // The node is busy: wait in line, keeping arrival order.
                        self.schedule(b, node, item, timer_token);
                        continue;
                    }
                }
            }
            let event = match item {
                Item::Node(Event::TimerFired(key)) => {
                    let k = (node, key);
                    if self.timers.get(&k) != timer_token.as_ref() {
                        continue; // cancelled or replaced
                    }
                    self.timers.remove(&k);
                    Event::TimerFired(key)
                }
                Item::Node(ev) => ev,
                other => {
                    self.now = time;
                    self.crash_or_restart(node, other);
                    continue;
                }
            };
            self.now = time;
            if self.down.contains(&node) {
                self.lost_while_down(&event);
                continue;
            }
            if let Event::ExecutionFinished { reservation_id, .. } = &event {
                if !self.running.contains_key(&(node, *reservation_id)) {
                    continue; // a run that a crash already ended
                }
                self.record_execution(node, *reservation_id, false);
            }
            let mut buf = std::mem::take(&mut self.buf);
            buf.clear();
            let handler = self.nodes.get_mut(&node).expect("node exists");
            handler.handle(&event, time, &mut buf);
            let checks = handler.take_checks();
            if serviced {
                let cost = self.service.unwrap().cost(node, &event, checks);
                if cost > 0.0 {
                    // The node's output leaves when the work is done.
                    self.now = time + cost;
                    self.busy.insert(node, self.now);
                    *self.result.busy_seconds.entry(node).or_insert(0.0) += cost;
                }
            }
            self.apply_actions(node, &mut buf);
            self.buf = buf;
        }
        self.result.end_time = self.now;
        &self.result
    }

    fn crash_or_restart(&mut self, node_id: NodeId, item: Item) {
        match item {
            Item::Start => {
                self.down.shift_remove(&node_id);
                self.schedule(self.now, node_id, Item::Node(Event::Boot), None);
            }
            Item::Restart => {
                let node = &self.nodes[&node_id];
                let rebuild = node.rebuild.clone().expect("restartable node");
                let fresh = rebuild(node.info.incarnation + 1);
                self.nodes.insert(node_id, fresh);
                self.down.shift_remove(&node_id);
                self.schedule(self.now, node_id, Item::Node(Event::Boot), None);
            }
            Item::Crash { restart_at } => {
                if self.down.contains(&node_id) {
                    return;
                }
                self.down.insert(node_id);
                self.busy.remove(&node_id);
                self.timers.retain(|(n, _), _| *n != node_id);
                let running: Vec<_> =
                    self.running.keys().filter(|(n, _)| *n == node_id).copied().collect();
                for (n, r) in running {
                    self.record_execution(n, r, true);
                }
                if let Some(s) = &self.nodes[&node_id].scheduler {
                    for job_id in s.owned_jobs() {
                        if self.unfinished.shift_remove(&job_id) {
                            self.result.lost_jobs.insert(job_id);
                        }
                    }
                }
                if let Some(r) = restart_at {
                    self.schedule(r, node_id, Item::Restart, None);
                }
            }
            Item::Node(_) => unreachable!(),
        }
    }

    fn lost_while_down(&mut self, event: &Event) {
        match event {
            Event::Received { msg, .. } => self.result.dropped.add(msg.kind(), 1),
            Event::JobSubmitted(job) => {
                if self.unfinished.shift_remove(&job.job_id) {
                    self.result.lost_jobs.insert(job.job_id);
                }
            }
            _ => {}
        }
    }

    fn schedule(&mut self, time: f64, node: NodeId, item: Item, timer_token: Option<u64>) {
        let seq = self.seq;
        self.seq += 1;
        self.pq.push(Queued { time, seq, node, item, timer_token });
    }

    fn apply_actions(&mut self, node_id: NodeId, actions: &mut Vec<Action>) {
        for action in actions.drain(..) {
            match action {
                Action::Send { to, msg } => {
                    if !self.nodes.contains_key(&to) {
                        self.result.undeliverable += 1;
                    } else if to == node_id {
                        self.schedule(self.now, to, Item::Node(Event::Received { sender: node_id, msg }), None);
                    } else {
                        let kind = msg.kind();
                        self.result.messages.add(kind, 1);
                        self.result.message_bytes.add(kind, wire_size(&msg) as u64);
                        if is_dropped(
                            &self.losses,
                            &self.partitions,
                            &mut self.loss_rng,
                            self.now,
                            node_id,
                            to,
                            kind.name(),
                        ) {
                            self.result.dropped.add(kind, 1);
                            continue;
                        }
                        let at = self.now + self.latency;
                        self.schedule(at, to, Item::Node(Event::Received { sender: node_id, msg }), None);
                    }
                }
                Action::SetTimer { key, delay } => {
                    let token = self.seq;
                    self.seq += 1;
                    self.timers.insert((node_id, key), token);
                    self.schedule(self.now + delay, node_id, Item::Node(Event::TimerFired(key)), Some(token));
                }
                Action::CancelTimer { key } => {
                    self.timers.remove(&(node_id, key));
                }
                Action::Execute { reservation_id, job, group, gpu_type } => {
                    let runtime = job.runtime_on(gpu_type).expect("job runs on its group's GPU type");
                    let gpus = job.gpus_on(gpu_type);
                    self.running.insert((node_id, reservation_id), (job, group, gpus, self.now));
                    self.schedule(
                        self.now + runtime,
                        node_id,
                        Item::Node(Event::ExecutionFinished { reservation_id, succeeded: true, reason: None }),
                        None,
                    );
                }
                Action::Observe(metric) => {
                    if let Metric::JobCompleted { job_id, .. } | Metric::JobFailed { job_id, .. } = &metric {
                        self.unfinished.shift_remove(job_id);
                        self.result.lost_jobs.shift_remove(job_id);
                    }
                    self.result.observations.push(Observation { time: self.now, node_id, metric });
                }
            }
        }
    }

    fn record_execution(&mut self, node_id: NodeId, reservation_id: ReservationId, interrupted: bool) {
        let (job, group, gpu_count, start) = self.running.remove(&(node_id, reservation_id)).unwrap();
        self.result.executions.push(Execution {
            node_id,
            job_id: job.job_id,
            group,
            gpu_count,
            start,
            end: self.now,
            interrupted,
        });
    }
}
