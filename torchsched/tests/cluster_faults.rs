//! Ports of test_crashes.py, the random-loss part of test_message_loss.py and
//! test_dynamic_membership.py (end to end).

mod common;

use std::sync::Arc;

use common::*;
use torch::clusters::{self, ForwardingSpec, Layout, PlacementKind, SwimSetup, TopologyKind};
use torch::types::ids::{JobId, NodeId};
use torch::types::messages::MsgKind;
use torch::types::metrics::Metric;
use torch::scenarios::{MessageLoss, NodeJoin, NodeLeave, Scenario};
use torch::runtime::sim::{SimResult, Simulator};
use torch::topology::{self, ring_order};
use torch::types::{Job, NodeSpec};
use torch::util::FxSet;
use torch::workloads::poisson_workload;

// ---- crashes ---------------------------------------------------------------------

fn crash_cluster(names: &[&str], forwarding: bool) -> Simulator {
    let ids = ids(names);
    let specs: Vec<NodeSpec> = names.iter().map(|n| spec(n, vec![gpu("A100", 1, 80.0)])).collect();
    let fwd = forwarding.then(|| ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 });
    let nodes = clusters::gossip(
        &specs,
        static_layout(topology::full_mesh(&ids)),
        &options(PlacementKind::Backfill, fwd, 0),
        0.5,
        3.0,
    )
    .unwrap();
    Simulator::new(nodes, 0.02, 0, None)
}

fn metrics<'a>(result: &'a SimResult, f: impl Fn(&Metric) -> bool + 'a) -> impl Iterator<Item = &'a torch::runtime::sim::Observation> + 'a {
    result.observations.iter().filter(move |o| f(&o.metric))
}

fn long(name: &str, runtime: f64) -> Arc<Job> {
    a100_job(name, runtime)
}

#[test]
fn job_on_a_crashed_worker_is_rerun_elsewhere() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.submit(long("j1", 10.0), 1.0, id("a")); // runs on a
    sim.submit(long("j2", 10.0), 1.0, id("a")); // runs on b
    sim.crash(id("b"), 2.0, None);
    sim.run(Some(100.0), true);
    let result = &sim.result;

    let interrupted: Vec<_> = metrics(result, |m| matches!(m, Metric::JobInterrupted { .. })).collect();
    assert_eq!(interrupted.len(), 1);
    match &interrupted[0].metric {
        Metric::JobInterrupted { job_id, worker, reason } => {
            assert_eq!((job_id.name(), worker.name(), reason.as_ref()), ("j2", "b", "no heartbeat"));
        }
        _ => unreachable!(),
    }
    assert!(4.0 < interrupted[0].time && interrupted[0].time < 4.2, "{}", interrupted[0].time);
    assert_eq!(started_on(result, "j2"), vec![id("b"), id("c")]);
    assert_eq!(completed(result), job_ids(["j1".to_string(), "j2".to_string()]));
    let lost_runs: Vec<_> = result.executions.iter().filter(|e| e.interrupted).collect();
    assert_eq!(lost_runs.len(), 1);
    assert_eq!((lost_runs[0].node_id, lost_runs[0].job_id, lost_runs[0].end), (id("b"), JobId::new("j2"), 2.0));
    assert!(result.lost_jobs.is_empty());
    assert_eq!(result.dropped.get(MsgKind::Heartbeat), 0);
}

#[test]
fn restart_is_noticed_from_the_new_incarnation_before_heartbeats_time_out() {
    // Without forwarding, j3 waits at a, so a keeps looking up candidates.
    let mut sim = crash_cluster(&["a", "b"], false);
    for j in ["j1", "j2", "j3"] {
        sim.submit(long(j, 10.0), 1.0, id("a"));
    }
    sim.crash(id("b"), 2.0, Some(2.5));
    sim.run(Some(100.0), true);
    let interrupted: Vec<_> = metrics(&sim.result, |m| matches!(m, Metric::JobInterrupted { .. })).collect();
    assert_eq!(interrupted.len(), 1);
    match &interrupted[0].metric {
        Metric::JobInterrupted { job_id, worker, reason } => {
            assert_eq!((job_id.name(), worker.name(), reason.as_ref()), ("j2", "b", "worker restarted"));
        }
        _ => unreachable!(),
    }
    assert!(interrupted[0].time < 3.0);
    assert_eq!(sim.nodes[&id("b")].info.incarnation, 2);
    assert_eq!(completed(&sim.result), job_ids(["j1", "j2", "j3"].map(String::from)));
}

#[test]
fn long_jobs_stay_alive_on_heartbeats() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.submit(long("j1", 10.0), 1.0, id("a"));
    sim.submit(long("j2", 30.0), 1.0, id("a")); // on b
    sim.run(Some(100.0), true);
    assert_eq!(metrics(&sim.result, |m| matches!(m, Metric::JobInterrupted { .. })).count(), 0);
    assert!(sim.result.messages.get(MsgKind::Heartbeat) >= 29);
}

fn crash_scheduler(until: f64, until_done: bool) -> SimResult {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.submit(long("j1", 10.0), 1.0, id("a")); // runs on a
    sim.submit(long("j2", 10.0), 1.0, id("a")); // runs on b
    sim.submit(long("j3", 10.0), 1.0, id("b")); // runs on c
    sim.crash(id("a"), 2.0, None);
    sim.submit(long("j4", 10.0), 3.0, id("a")); // a is down
    sim.run(Some(until), until_done);
    std::mem::take(&mut sim.result)
}

#[test]
fn crashed_scheduler_loses_its_jobs() {
    let result = crash_scheduler(100.0, true);
    let lost: FxSet<JobId> = result.lost_jobs.iter().copied().collect();
    assert_eq!(lost, job_ids(["j1", "j2", "j4"].map(String::from)));
    assert_eq!(completed(&result), job_ids(["j3".to_string()]));
    assert!(result.end_time < 100.0);
    // Running on: b finishes j2 and resends JobFinished to the down a.
    let result = crash_scheduler(30.0, false);
    assert_eq!(result.dropped.get(MsgKind::JobFinished), 5);
}

#[test]
fn a_node_can_crash_and_restart_repeatedly() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.crash(id("c"), 1.0, Some(2.0));
    sim.crash(id("c"), 3.0, Some(4.0));
    sim.submit(long("j1", 1.0), 6.0, id("c"));
    sim.run(Some(100.0), true);
    assert_eq!(sim.nodes[&id("c")].info.incarnation, 3);
    let done: Vec<_> = sim
        .result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobCompleted { job_id, worker } => Some((job_id.name(), worker.name())),
            _ => None,
        })
        .collect();
    assert_eq!(done, vec![("j1", "c")]);
}

#[test]
#[should_panic(expected = "cannot be rebuilt")]
fn a_restart_needs_a_rebuildable_node() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.nodes.get_mut(&id("a")).unwrap().rebuild = None;
    sim.crash(id("a"), 1.0, Some(2.0));
}

#[test]
fn crashing_for_good_needs_no_rebuild() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.nodes.get_mut(&id("a")).unwrap().rebuild = None;
    sim.crash(id("a"), 1.0, None);
}

// ---- random message loss -----------------------------------------------------------

fn lossy_run(seed: u64, probability: f64) -> (Vec<(Arc<Job>, f64)>, SimResult) {
    let specs = mixed(6, 3);
    let ids = node_ids(&specs);
    let nodes = clusters::gossip(
        &specs,
        static_layout(topology::ring_with_shortcuts(&ids, 1, seed).unwrap()),
        &options(
            PlacementKind::Backfill,
            Some(ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 }),
            seed,
        ),
        0.5,
        3.0,
    )
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, seed, None);
    sim.losses = vec![MessageLoss { probability, ..Default::default() }];
    let jobs: Vec<_> = poisson_workload(seed, 80, 4.0).into_iter().map(|s| (s.job, s.at)).collect();
    for (i, (j, at)) in jobs.iter().enumerate() {
        sim.submit(j.clone(), *at, ids[i % ids.len()]);
    }
    sim.run(Some(5000.0), true);
    (jobs, std::mem::take(&mut sim.result))
}

#[test]
fn every_job_completes_despite_random_loss() {
    for (seed, probability) in [(3, 0.1), (5, 0.2)] {
        let (jobs, result) = lossy_run(seed, probability);
        assert!(result.dropped.total() > 100);
        let counts = completion_counts(&result);
        let want: FxSet<JobId> = jobs.iter().map(|(j, _)| j.job_id).collect();
        assert_eq!(counts.keys().copied().collect::<FxSet<_>>(), want);
        // Only a wrong guess that a message or a run was lost can duplicate a job.
        let guessed: FxSet<JobId> = result
            .observations
            .iter()
            .filter_map(|o| match &o.metric {
                Metric::RequestAbandoned { job_id, .. } | Metric::JobInterrupted { job_id, .. } => Some(*job_id),
                _ => None,
            })
            .collect();
        for (job, n) in &counts {
            assert!(*n == 1 || guessed.contains(job), "{job} completed {n} times");
        }
        assert_never_overbooked(&result, 2);
    }
}

#[test]
fn lossy_runs_are_deterministic() {
    let (_, a) = lossy_run(8, 0.1);
    let (_, b) = lossy_run(8, 0.1);
    assert!(same_observations(&a, &b));
    assert_eq!(a.dropped.0, b.dropped.0);
}

// ---- dynamic membership --------------------------------------------------------------

const SEED: u64 = 0;

fn n_ids() -> Vec<NodeId> {
    (0..8).map(|i| id(&format!("n{i}"))).collect()
}

fn swim_membership() -> clusters::MembershipFactory {
    let ids = n_ids();
    clusters::swim(SwimSetup::new(
        TopologyKind::StableRing { radius: 1, seed: SEED },
        Some(ids[..2].to_vec()),
        ids,
    ))
    .unwrap()
}

fn swim_spec() -> clusters::PeerSpec {
    clusters::PeerSpec {
        membership: swim_membership(),
        dissemination: clusters::DisseminationSpec::Gossip { interval: 0.5, max_staleness: 3.0 },
        placement: PlacementKind::Backfill,
        forwarding: Some(ForwardingSpec::Ring { order: None, seed: SEED, hold: 0.0, jitter: 0.0 }),
        retry_interval: 0.25,
        seed: SEED,
        lease_seconds: 30.0,
        addresses: Default::default(),
        heartbeats: false,
        beehive: None,
    }
}

fn swim_sim() -> Simulator {
    let specs: Vec<NodeSpec> = n_ids().iter().map(|n| spec(n.name(), vec![gpu("A100", 1, 80.0)])).collect();
    let opts = clusters::PeerOptions {
        placement: PlacementKind::Backfill,
        forwarding: Some(ForwardingSpec::Ring { order: None, seed: SEED, hold: 0.0, jitter: 0.0 }),
        retry_interval: 0.25,
        seed: SEED,
        lease_seconds: 30.0,
        addresses: Default::default(),
    };
    let nodes = clusters::gossip(&specs, Layout::Dynamic(swim_membership()), &opts, 0.5, 3.0).unwrap();
    Simulator::new(nodes, 0.02, 0, None)
}

#[test]
fn a_permanently_crashed_node_no_longer_blocks_the_ring() {
    let mut sim = swim_sim();
    let order = ring_order(n_ids(), SEED);
    let (crashed, submitter) = (order[3], order[2]);
    for index in 0..12 {
        sim.submit(a100_job(&format!("j{index}"), 5.0), 2.0 + index as f64 * 0.1, submitter);
    }
    sim.crash(crashed, 1.0, None);
    sim.run(Some(200.0), true);
    assert_eq!(completed(&sim.result), job_ids((0..12).map(|i| format!("j{i}"))));
    assert!(sim.result.lost_jobs.is_empty());
    assert!(sim.result.observations.iter().all(|o| !matches!(&o.metric, Metric::JobStarted { worker, .. } if *worker == crashed)));
}

#[test]
fn membership_interrupts_jobs_on_a_dead_worker_without_heartbeats() {
    let mut sim = swim_sim();
    for index in 0..8 {
        sim.submit(a100_job(&format!("j{index}"), 20.0), 1.0, id("n0"));
    }
    sim.run(Some(1.5), false);
    let started: Vec<(NodeId, NodeId)> = sim
        .result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobStarted { worker, .. } => Some((o.node_id, *worker)),
            _ => None,
        })
        .collect();
    // A job running on another node than its scheduler, so the crash loses
    // only the run and not the job's owner; and no scheduler runs there.
    let schedulers: FxSet<NodeId> = started.iter().map(|(s, _)| *s).collect();
    let worker = started.iter().find(|(s, w)| s != w && !schedulers.contains(w)).map(|(_, w)| *w).expect("a remote worker");
    sim.crash(worker, 2.0, None);
    sim.run(Some(200.0), true);
    let interrupted: Vec<_> = metrics(&sim.result, |m| matches!(m, Metric::JobInterrupted { .. })).collect();
    assert_eq!(interrupted.len(), 1);
    match &interrupted[0].metric {
        Metric::JobInterrupted { worker: w, reason, .. } => {
            assert_eq!(*w, worker);
            assert_eq!(reason.as_ref(), "member dead");
        }
        _ => unreachable!(),
    }
    assert_eq!(sim.result.messages.get(MsgKind::Heartbeat), 0);
    assert_eq!(completed(&sim.result), job_ids((0..8).map(|i| format!("j{i}"))));
}

#[test]
fn random_workload_with_a_join_and_a_leave_loses_nothing() {
    for seed in 0..3 {
        let mut sim = swim_sim();
        let ids = n_ids();
        for (index, s) in poisson_workload(seed, 60, 4.0).into_iter().enumerate() {
            sim.submit(s.job, s.at, ids[index % 4]);
        }
        let late = spec("late", vec![gpu("A100", 2, 80.0), gpu("L40", 2, 48.0)]);
        let scenario = Scenario::new(
            vec![],
            None,
            vec![],
            vec![],
            vec![NodeJoin::new(late, 3.0).unwrap()],
            vec![NodeLeave::new(id("n6"), 5.0).unwrap()],
        )
        .unwrap();
        let build = clusters::peer_node(swim_spec());
        sim.apply(&scenario, Some(&*build), 2.0).unwrap();
        sim.run(Some(1000.0), true);
        let r = &sim.result;
        assert!(r.lost_jobs.is_empty(), "seed {seed}");
        assert_eq!(completed(r).len(), 60, "seed {seed}");
        assert!(r.observations.iter().any(|o| matches!(&o.metric, Metric::JobStarted { worker, .. } if worker.name() == "late")));
        assert!(!r
            .observations
            .iter()
            .any(|o| matches!(&o.metric, Metric::JobStarted { worker, .. } if worker.name() == "n6") && o.time > 5.0));
    }
}

#[test]
fn a_leaving_scheduler_hands_off_its_queue() {
    let mut sim = swim_sim();
    for index in 0..10 {
        sim.submit(a100_job(&format!("j{index}"), 8.0), 1.0, id("n5"));
    }
    sim.leave(id("n5"), 1.5, 2.0);
    sim.run(Some(500.0), true);
    assert!(sim.result.lost_jobs.is_empty());
    assert_eq!(completed(&sim.result), job_ids((0..10).map(|i| format!("j{i}"))));
    assert!(sim
        .result
        .observations
        .iter()
        .all(|o| !(matches!(o.metric, Metric::JobCompleted { .. }) && o.node_id == id("n5"))));
}

#[test]
#[should_panic(expected = "unknown node")]
fn crashing_an_unknown_node_is_rejected() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.crash(id("zz"), 1.0, None);
}

#[test]
#[should_panic(expected = "restart_at must be after")]
fn restart_must_follow_the_crash() {
    let mut sim = crash_cluster(&["a", "b", "c"], true);
    sim.crash(id("a"), 2.0, Some(1.0));
}

// ---- extra: every design under random loss, and a crash on top --------------

fn lossy_design(design: &str, seed: u64, probability: f64, crash: bool) -> (Vec<(Arc<Job>, f64)>, SimResult) {
    let specs = mixed(3, 3);
    let ids = node_ids(&specs);
    let layout = static_layout(topology::full_mesh(&ids));
    let fwd = Some(ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 });
    let opts = options(PlacementKind::Backfill, fwd, seed);
    let nodes = match design {
        "periodic" => clusters::periodic(&specs, layout, &opts, 0.5, 3.0),
        "sampling" => clusters::sampling(&specs, layout, &opts, 3, 1.0),
        "beehive" => clusters::beehive(&specs, layout, &opts, clusters::BeehiveOptions::default()),
        _ => unreachable!(),
    }
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, seed, None);
    sim.losses = vec![MessageLoss { probability, ..Default::default() }];
    if crash {
        sim.crash(ids[4], 3.0, Some(8.0));
    }
    let jobs: Vec<_> = poisson_workload(seed, 40, 3.0).into_iter().map(|s| (s.job, s.at)).collect();
    for (i, (j, at)) in jobs.iter().enumerate() {
        sim.submit(j.clone(), *at, ids[i % ids.len()]);
    }
    sim.run(Some(5000.0), true);
    (jobs, std::mem::take(&mut sim.result))
}

#[test]
fn every_design_completes_everything_under_loss_without_overbooking() {
    for design in ["periodic", "sampling", "beehive"] {
        for (seed, p) in [(1, 0.05), (2, 0.15)] {
            let (jobs, result) = lossy_design(design, seed, p, false);
            let want: FxSet<JobId> = jobs.iter().map(|(j, _)| j.job_id).collect();
            assert_eq!(completed(&result), want, "{design} seed {seed}");
            assert!(result.dropped.total() > 0, "{design}");
            assert_never_overbooked(&result, 2);
        }
    }
}

#[test]
fn designs_survive_a_worker_crash_and_restart_under_loss() {
    for design in ["periodic", "sampling", "beehive"] {
        let (jobs, result) = lossy_design(design, 3, 0.05, true);
        let done = completed(&result);
        // Jobs queued at the crashed scheduler may be lost; everything else completes.
        for (j, _) in &jobs {
            assert!(done.contains(&j.job_id) || result.lost_jobs.contains(&j.job_id), "{design}: {} neither done nor lost", j.job_id);
        }
        assert_never_overbooked(&result, 2);
    }
}
