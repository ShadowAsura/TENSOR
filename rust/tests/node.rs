//! Ports of the Node composition / NodeContext / purity tests in
//! `tests/test_core_types.py`.

use std::sync::Arc;

use torch::interfaces::*;
use torch::types::events::*;
use torch::types::ids::*;
use torch::types::messages::*;
use torch::node::*;
use torch::types::*;
use torch::util::{ord_set, Rng};

fn n(s: &str) -> NodeId {
    NodeId::new(s)
}
fn mixed() -> NodeSpec {
    NodeSpec::new(
        n("ws-1"),
        vec![
            GpuGroup::new(GpuType::new("RTX4090"), 1, 24.0).unwrap(),
            GpuGroup::new(GpuType::new("A6000"), 2, 48.0).unwrap(),
        ],
    )
}
fn job() -> Arc<Job> {
    Arc::new(Job::checked(JobId::new("j1"), 1, 16.0, vec![(GpuType::new("A6000"), 3.0)]).unwrap())
}
fn tag(k: u64) -> Tag {
    Tag::new(n("ws-1"), k)
}

/// Records every event; replies to each non-boot event with `reply`, to Boot with `on_boot`.
struct Fake {
    accepts: &'static [EventKind],
    on_boot: Vec<Action>,
    reply: Vec<Action>,
    handled: std::rc::Rc<std::cell::RefCell<Vec<Event>>>,
}
type Log = std::rc::Rc<std::cell::RefCell<Vec<Event>>>;

fn fake(accepts: &'static [EventKind], on_boot: Vec<Action>, reply: Vec<Action>) -> (Fake, Log) {
    let log: Log = Default::default();
    (Fake { accepts, on_boot, reply, handled: log.clone() }, log)
}
impl Component for Fake {
    fn accepts(&self) -> &'static [EventKind] {
        self.accepts
    }
    fn handle(&mut self, ev: &Event, _: f64, _: &Ctx<'_>, out: &mut Vec<Action>) {
        self.handled.borrow_mut().push(ev.clone());
        let src = if matches!(ev, Event::Boot) { &self.on_boot } else { &self.reply };
        out.extend(src.iter().cloned());
    }
}
impl WorkerRole for Fake {
    fn status(&self, now: f64) -> Arc<Status> {
        Arc::new(Status { spec: mixed(), free_gpus: vec![1, 2], incarnation: 1, version: 0, observed_at: now })
    }
}
impl SchedulerRole for Fake {
    fn owned_jobs(&self) -> Vec<JobId> {
        vec![]
    }
}
impl DisseminationRole for Fake {}

struct FakeMembership {
    log: Log,
    live: NodeSet,
    neighbors: NodeSet,
    links: NodeSet,
    dir: usize,
}
impl Component for FakeMembership {
    fn accepts(&self) -> &'static [EventKind] {
        &[]
    }
    fn handle(&mut self, ev: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {
        self.log.borrow_mut().push(ev.clone());
    }
}
impl MembershipRole for FakeMembership {
    fn view_len(&self) -> usize {
        0
    }
    fn member(&self, _: NodeId) -> Option<&Member> {
        None
    }
    fn view_version(&self) -> u64 {
        0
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
    fn directory_len(&self) -> usize {
        self.dir
    }
}

const WORKER: &[EventKind] = &[EventKind::Msg(MsgKind::ReserveRequest), EventKind::ExecutionFinished];
const DISS: &[EventKind] = &[EventKind::Msg(MsgKind::LookupRequest)];
const SCHED: &[EventKind] = &[EventKind::JobSubmitted];

struct Parts {
    node: Node,
    worker: Option<Log>,
    membership: Log,
    dissemination: Log,
    scheduler: Log,
}

#[derive(Default)]
struct Opts {
    no_worker: bool,
    diss_boot: Vec<Action>,
    diss_reply: Vec<Action>,
    sched_boot: Vec<Action>,
    worker_reply: Vec<Action>,
    sched_accepts: Option<&'static [EventKind]>,
    dir: usize,
}

fn build(o: Opts) -> Parts {
    let mut nb = ord_set();
    nb.insert(n("n2"));
    nb.insert(n("n3"));
    let mut live = nb.clone();
    live.insert(n("ws-1"));
    let mut links = ord_set();
    links.insert(n("far"));
    let mlog: Log = Default::default();
    let membership = FakeMembership { log: mlog.clone(), live, neighbors: nb, links, dir: o.dir };
    let (d, dlog) = fake(DISS, o.diss_boot, o.diss_reply);
    let (s, slog) = fake(o.sched_accepts.unwrap_or(SCHED), o.sched_boot, vec![]);
    let (w, wlog) = fake(WORKER, vec![], o.worker_reply);
    let info = NodeInfo { spec: mixed(), incarnation: 1, seed: 42, address: None };
    let worker: Option<Box<dyn WorkerRole>> = if o.no_worker { None } else { Some(Box::new(w)) };
    let node = Node::new(info, Box::new(membership), Box::new(d), Some(Box::new(s)), worker);
    Parts {
        worker: (!o.no_worker).then_some(wlog),
        node,
        membership: mlog,
        dissemination: dlog,
        scheduler: slog,
    }
}

fn handle(node: &mut Node, ev: Event, now: f64) -> Vec<Action> {
    let mut out = Vec::new();
    node.handle(&ev, now, &mut out);
    out
}

#[test]
fn boot_reaches_every_component_and_timer_keys_are_namespaced() {
    let mut p = build(Opts {
        no_worker: true,
        diss_boot: vec![Action::set_timer(TimerKey::local(1), 0.5)],
        sched_boot: vec![Action::cancel_timer(TimerKey::with(2, 7))],
        ..Default::default()
    });
    let out = handle(&mut p.node, Event::Boot, 0.0);
    assert_eq!(out.len(), 2);
    match (&out[0], &out[1]) {
        (Action::SetTimer { key: a, delay }, Action::CancelTimer { key: b }) => {
            assert_eq!((a.comp, a.kind, *delay), (Comp::Dissemination, 1, 0.5));
            assert_eq!((b.comp, b.kind, b.a), (Comp::Scheduler, 2, 7));
        }
        other => panic!("{other:?}"),
    }
    for log in [&p.membership, &p.dissemination, &p.scheduler] {
        assert!(matches!(log.borrow().as_slice(), [Event::Boot]));
    }
    // Leave also reaches everyone.
    handle(&mut p.node, Event::Leave, 1.0);
    for log in [&p.membership, &p.dissemination, &p.scheduler] {
        assert!(matches!(log.borrow().last(), Some(Event::Leave)));
    }
}

#[test]
fn timer_fires_only_at_its_owner_and_rearming_is_namespaced_again() {
    let mut p = build(Opts { diss_reply: vec![Action::set_timer(TimerKey::local(1), 0.5)], ..Default::default() });
    let key = TimerKey { comp: Comp::Dissemination, kind: 1, a: 0, b: 0 };
    let out = handle(&mut p.node, Event::TimerFired(key), 1.0);
    assert_eq!(p.dissemination.borrow().len(), 1);
    assert!(p.scheduler.borrow().is_empty() && p.worker.as_ref().unwrap().borrow().is_empty());
    match &out[..] {
        [Action::SetTimer { key, delay }] => assert_eq!((key.comp, key.kind, *delay), (Comp::Dissemination, 1, 0.5)),
        other => panic!("{other:?}"),
    }
}

#[test]
fn messages_and_events_route_by_type() {
    let probe = Action::send(n("n2"), ProbeRequest { request_id: tag(1) });
    let mut p = build(Opts { worker_reply: vec![probe], ..Default::default() });
    let reserve = Event::Received {
        sender: n("n2"),
        msg: ReserveRequest { request_id: tag(1), job: job(), group: None }.into(),
    };
    let out = handle(&mut p.node, reserve, 2.0);
    assert!(matches!(&out[..], [Action::Send { to, msg: Message::ProbeRequest(_) }] if *to == n("n2")));
    assert_eq!(p.worker.as_ref().unwrap().borrow().len(), 1);

    handle(&mut p.node, Event::Received { sender: n("ws-1"), msg: LookupRequest { lookup_id: tag(2) }.into() }, 2.0);
    assert!(matches!(p.dissemination.borrow().last(), Some(Event::Received { msg: Message::LookupRequest(_), .. })));

    handle(&mut p.node, Event::JobSubmitted(job()), 3.0);
    handle(&mut p.node, Event::ExecutionFinished { reservation_id: tag(9), succeeded: true, reason: None }, 4.0);
    assert!(matches!(p.scheduler.borrow().last(), Some(Event::JobSubmitted(_))));
    assert!(matches!(p.worker.as_ref().unwrap().borrow().last(), Some(Event::ExecutionFinished { .. })));
}

#[test]
fn unhandled_messages_are_dropped() {
    let mut p = build(Opts::default());
    let ev = Event::Received { sender: n("n9"), msg: ProbeRequest { request_id: tag(1) }.into() };
    assert!(handle(&mut p.node, ev, 0.0).is_empty());
    assert!(p.worker.unwrap().borrow().is_empty());
    assert!(p.dissemination.borrow().is_empty() && p.scheduler.borrow().is_empty());
    assert!(p.membership.borrow().is_empty());
}

#[test]
#[should_panic(expected = "accepted by two components")]
fn conflicting_components_are_rejected() {
    const BOTH: &[EventKind] = &[EventKind::Msg(MsgKind::LookupRequest)];
    build(Opts { sched_accepts: Some(BOTH), ..Default::default() });
}

#[test]
fn context_reads_are_bound_by_node() {
    let info = NodeInfo { spec: mixed(), incarnation: 1, seed: 42, address: None };
    // Unbound: neighbors() panics (Python RuntimeError).
    let unbound = info.ctx(None, None);
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unbound.neighbors().len())).is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unbound.links().len())).is_err());
    assert_eq!(unbound.node_id(), n("ws-1"));

    let p = build(Opts::default());
    assert_eq!(p.node.node_id(), n("ws-1"));
    let m = &*p.node.membership;
    let w = p.node.worker.as_deref();
    let ctx = info.ctx(Some(m), w);
    let ns: Vec<_> = ctx.neighbors().iter().copied().collect();
    assert_eq!(ns, vec![n("n2"), n("n3")]);
    assert_eq!(ctx.links().iter().copied().collect::<Vec<_>>(), vec![n("far")]);
    assert_eq!(ctx.local_status(5.0).unwrap().observed_at, 5.0);

    let sched_only = build(Opts { no_worker: true, ..Default::default() });
    let ctx = info.ctx(Some(&*sched_only.node.membership), None);
    assert!(ctx.local_status(5.0).is_none());
}

#[test]
fn random_streams_are_deterministic_and_independent() {
    let draws = |r: &mut Rng| [r.uniform(0.0, 1.0), r.uniform(0.0, 1.0), r.uniform(0.0, 1.0)];
    let h = n("ws-1").hash();
    let mut a_gossip = Rng::seeded(42, &[h, 1], "gossip");
    a_gossip.uniform(0.0, 1.0);
    let mut a = Rng::seeded(42, &[h, 1], "sample");
    let mut b = Rng::seeded(42, &[h, 1], "sample");
    // extra draws from another stream do not shift this one
    assert_eq!(draws(&mut a), draws(&mut b));
    let mut other_inc = Rng::seeded(42, &[h, 2], "sample");
    let mut same_inc = Rng::seeded(42, &[h, 1], "sample");
    assert_ne!(draws(&mut other_inc), draws(&mut same_inc));
    let mut other_purpose = Rng::seeded(42, &[h, 1], "gossip");
    let mut same = Rng::seeded(42, &[h, 1], "sample");
    assert_ne!(draws(&mut other_purpose), draws(&mut same));
    let mut other_seed = Rng::seeded(43, &[h, 1], "sample");
    let mut same = Rng::seeded(42, &[h, 1], "sample");
    assert_ne!(draws(&mut other_seed), draws(&mut same));
}

#[test]
fn state_size_counts_the_records_a_node_holds() {
    let p = build(Opts::default());
    assert_eq!(p.node.state_size(), StateSize { members: 0, links: 1, statuses: 0, directory: 0 });
    assert_eq!(p.node.state_size().total(), 1);
}

#[test]
fn state_size_counts_the_join_directory() {
    let p = build(Opts { dir: 7, ..Default::default() });
    let s = p.node.state_size();
    assert_eq!(s.directory, 7);
    assert_eq!(s.total(), s.links + s.members + 7);
}

/// Core rule: no I/O, real clocks, threads, or global randomness in the
/// sans-I/O core (everything in `src/` except `src/bin`, `http.rs` and `config.rs`).
#[test]
fn core_does_not_use_io_clocks_or_global_randomness() {
    const FORBIDDEN: [&str; 12] = [
        "std::net", "std::thread", "std::time", "std::process", "tokio", "SystemTime", "Instant::now", "rand::",
        "thread_rng", "reqwest", "hyper", "axum",
    ];
    // Files allowed to touch the filesystem or threads (runtime-ish drivers).
    const ALLOWED_THREADS: [&str; 1] = ["runner.rs"];
    // Runtime layers around the core: the HTTP node runtime and the cluster
    // config loader (which stamps a boot time as the node's incarnation).
    const RUNTIME_LAYERS: [&str; 2] = ["http.rs", "config.rs"];
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                if p.file_name().unwrap() != "bin" {
                    walk(&p, out);
                }
            } else if p.extension().map_or(false, |x| x == "rs") {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    let mut violations = Vec::new();
    for f in files {
        let name = f.file_name().unwrap().to_str().unwrap().to_string();
        if RUNTIME_LAYERS.contains(&name.as_str()) {
            continue;
        }
        let text = std::fs::read_to_string(&f).unwrap();
        for (i, line) in text.lines().enumerate() {
            let t = line.trim_start();
            if t.starts_with("//") {
                continue;
            }
            for bad in FORBIDDEN {
                if line.contains(bad) && !(ALLOWED_THREADS.contains(&name.as_str()) && bad == "std::thread") {
                    violations.push(format!("{}:{}: {bad}", name, i + 1));
                }
            }
        }
    }
    assert!(violations.is_empty(), "{violations:?}");
}
