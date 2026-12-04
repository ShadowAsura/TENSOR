//! Scenarios applied to simulated clusters: crashes, partitions, joins and
//! leaves, and the edge cases around them.

use super::common::*;
use tensor::clusters::{self, ForwardingSpec, PlacementKind};
use tensor::types::ids::{JobId, NodeId};
use tensor::types::messages::MsgKind;
use tensor::types::metrics::Metric;
use tensor::scenarios::*;
use tensor::runtime::sim::{Observation, SimResult, Simulator};
use tensor::types::NodeSpec;
use tensor::util::FxSet;

fn gossip_sim(specs: &[NodeSpec], losses: Vec<MessageLoss>) -> Simulator {
    let ids = node_ids(specs);
    let fwd = Some(ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 });
    let nodes = clusters::gossip(
        specs,
        static_layout(tensor::topology::full_mesh(&ids)),
        &options(PlacementKind::Backfill, fwd, 0), Default::default(),
    )
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    sim.losses = losses;
    sim
}

fn observed<'a>(r: &'a SimResult, f: impl Fn(&Metric) -> bool + 'a) -> Vec<&'a Observation> {
    r.observations.iter().filter(|o| f(&o.metric)).collect()
}

fn three() -> Vec<NodeSpec> {
    vec![
        spec("a", vec![gpu("L40", 1, 48.0)]),
        spec("b", vec![gpu("L40", 1, 48.0)]),
        spec("c", vec![gpu("A100", 1, 80.0)]),
    ]
}

fn a100_job_64(name: &str, runtime: f64) -> std::sync::Arc<tensor::types::Job> {
    job(name, 1, 64.0, &[("A100", runtime)])
}

#[test]
fn stale_views_compete_and_the_worker_settles_it() {
    let mut sim = gossip_sim(&three(), vec![]);
    sim.submit(a100_job_64("j1", 5.0), 2.0, id("a"));
    sim.submit(a100_job_64("j2", 5.0), 2.0, id("b"));
    sim.run(Some(100.0), true);
    let r = &sim.result;

    let rejected = observed(r, |m| matches!(m, Metric::ReservationRejected { .. }));
    assert_eq!(rejected.len(), 1);
    let Metric::ReservationRejected { job_id: rejected_job, worker, .. } = &rejected[0].metric else { unreachable!() };
    assert_eq!(*worker, id("c"));
    assert!(rejected[0].time < 2.1);
    let mut starts: Vec<(JobId, f64)> = observed(r, |m| matches!(m, Metric::JobStarted { .. }))
        .iter()
        .map(|o| match &o.metric {
            Metric::JobStarted { job_id, .. } => (*job_id, o.time),
            _ => unreachable!(),
        })
        .collect();
    starts.sort_by(|a, b| a.1.total_cmp(&b.1));
    let (first, second) = (starts[0].0, starts[1].0);
    assert_eq!(*rejected_job, second);
    let run = |j: JobId| r.executions.iter().find(|e| e.job_id == j).unwrap();
    assert!(run(second).start >= run(first).end);
    assert_eq!(completed(r), job_ids(["j1".to_string(), "j2".to_string()]));
}

#[test]
fn crashed_worker_job_is_rerun_on_another_worker() {
    let mut specs = three();
    specs.push(spec("d", vec![gpu("A100", 1, 80.0)]));
    let mut sim = gossip_sim(&specs, vec![]);
    sim.submit(a100_job_64("j1", 10.0), 3.0, id("a")); // runs on c
    sim.crash(id("c"), 5.0, None);
    sim.run(Some(100.0), true);
    let r = &sim.result;

    let interrupted = observed(r, |m| matches!(m, Metric::JobInterrupted { .. }));
    assert_eq!(interrupted.len(), 1);
    assert!(matches!(&interrupted[0].metric, Metric::JobInterrupted { worker, .. } if *worker == id("c")));
    assert_eq!(started_on(r, "j1"), vec![id("c"), id("d")]);
    let done: Vec<_> = observed(r, |m| matches!(m, Metric::JobCompleted { .. }))
        .iter()
        .map(|o| match &o.metric {
            Metric::JobCompleted { job_id, worker } => (job_id.name(), worker.name()),
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(done, vec![("j1", "d")]);
    let runs: Vec<_> = r.executions.iter().map(|e| (e.node_id, e.interrupted)).collect();
    assert_eq!(runs, vec![(id("c"), true), (id("d"), false)]);
}

#[test]
fn lost_status_messages_are_bridged_by_forwarding() {
    let loss = MessageLoss { end: Some(5.0), kinds: Some(["StatusPush"].into_iter().collect()), ..Default::default() };
    let mut sim = gossip_sim(&three(), vec![loss]);
    sim.submit(a100_job_64("j1", 5.0), 1.0, id("a"));
    sim.run(Some(4.0), false);

    let started = observed(&sim.result, |m| matches!(m, Metric::JobStarted { .. }));
    assert_eq!(started.len(), 1);
    assert!(matches!(&started[0].metric, Metric::JobStarted { worker, .. } if *worker == id("c")));
    assert!(started[0].time < 1.1);
    assert_eq!(sim.nodes[&id("a")].dissemination.view_len(), 0);
    assert!(sim.result.dropped.get(MsgKind::StatusPush) > 0);

    // Rumors are not repeated: the next full sync brings what was lost.
    sim.run(Some(100.0), false);
    assert_eq!(sim.nodes[&id("a")].dissemination.view_len(), 2); // b and c
}

// ---- simulator + scenario --------------------------------

fn abc_a100() -> Simulator {
    let specs: Vec<NodeSpec> = ["a", "b", "c"].iter().map(|n| spec(n, vec![gpu("A100", 1, 80.0)])).collect();
    gossip_sim(&specs, vec![])
}

fn crash(node: &str, at: f64, restart_at: Option<f64>) -> Crash {
    Crash::new(id(node), at, restart_at).unwrap()
}

fn dump(r: &SimResult) -> String {
    let obs: Vec<String> = r.observations.iter().map(|o| format!("{} {} {:?}", o.time, o.node_id, o.metric)).collect();
    let runs: Vec<String> = r.executions.iter().map(|e| format!("{e:?}")).collect();
    format!("{obs:?}{runs:?}{:?}{:?}", r.lost_jobs.iter().collect::<Vec<_>>(), r.end_time)
}

#[test]
fn simulator_applies_crashes_like_direct_calls() {
    let run = |apply: &dyn Fn(&mut Simulator)| {
        let mut sim = abc_a100();
        sim.submit(job("j1", 1, 40.0, &[("A100", 10.0)]), 1.0, id("a")); // runs on a
        sim.submit(job("j2", 1, 40.0, &[("A100", 30.0)]), 1.0, id("b")); // runs on b
        apply(&mut sim);
        sim.run(Some(100.0), true);
        sim
    };
    let applied = run(&|sim| {
        let s = Scenario::new(vec![crash("a", 3.0, Some(8.0)), crash("a", 12.0, Some(14.0))], None, vec![], vec![], vec![], vec![])
            .unwrap();
        sim.apply(&s, None, 2.0).unwrap();
    });
    let direct = run(&|sim| {
        sim.crash(id("a"), 3.0, Some(8.0));
        sim.crash(id("a"), 12.0, Some(14.0));
    });
    assert_eq!(dump(&applied.result), dump(&direct.result));
    // a owned j1, so the job is lost with a's scheduler; j2 keeps running.
    let lost: FxSet<JobId> = applied.result.lost_jobs.iter().copied().collect();
    assert_eq!(lost, job_ids(["j1".to_string()]));
    assert_eq!(applied.nodes[&id("a")].info.incarnation, 3);
}

#[test]
fn a_partitioned_worker_keeps_running_and_the_job_runs_twice() {
    let mut sim = abc_a100();
    sim.submit(job("j0", 1, 40.0, &[("A100", 30.0)]), 1.0, id("a")); // fills a
    sim.submit(job("j1", 1, 40.0, &[("A100", 10.0)]), 2.0, id("a")); // runs on c
    let p = Partition::new([id("c")], 4.0, Some(20.0)).unwrap();
    sim.apply(&Scenario::new(vec![], None, vec![p], vec![], vec![], vec![]).unwrap(), None, 2.0).unwrap();
    sim.run(Some(100.0), true);
    let r = &sim.result;

    let interrupted = observed(r, |m| matches!(m, Metric::JobInterrupted { .. }));
    assert_eq!(interrupted.len(), 1);
    assert!(matches!(&interrupted[0].metric, Metric::JobInterrupted { job_id, worker, .. }
        if job_id.name() == "j1" && *worker == id("c")));
    let started = started_on(r, "j1");
    assert_eq!(started.iter().filter(|w| **w == id("c")).count(), 1);
    assert_eq!(started.iter().filter(|w| **w == id("b")).count(), 1);
    // c was cut off, not crashed: its run finished too, so j1 ran twice.
    let mut runs: Vec<(&str, bool)> =
        r.executions.iter().filter(|e| e.job_id.name() == "j1").map(|e| (e.node_id.name(), e.interrupted)).collect();
    runs.sort();
    assert_eq!(runs, vec![("b", false), ("c", false)]);
    let mut done: Vec<&str> = observed(r, |m| matches!(m, Metric::JobCompleted { .. }))
        .iter()
        .map(|o| match &o.metric {
            Metric::JobCompleted { job_id, .. } => job_id.name(),
            _ => unreachable!(),
        })
        .collect();
    done.sort();
    assert_eq!(done, vec!["j0", "j1"]);
    assert!(r.dropped.get(MsgKind::Heartbeat) > 0);
}

#[test]
fn simulator_rejects_joins_of_existing_nodes() {
    let mut sim = abc_a100();
    let join = NodeJoin::new(spec("a", vec![]), 1.0).unwrap();
    let s = Scenario::new(vec![], None, vec![], vec![], vec![join], vec![]).unwrap();
    let build = |_: &NodeSpec| -> tensor::node::Node { unreachable!() };
    assert!(sim.apply(&s, Some(&build), 2.0).unwrap_err().0.contains("already exist"));
}

// ---- extra edge cases -------------------------------------------------------------

fn parse(text: &str) -> Result<Scenario, ScenarioError> {
    from_json(text)
}

#[test]
fn constructors_reject_bad_values() {
    let a = NodeId::new("a");
    assert!(Crash::new(a, -0.1, None).is_err());
    assert!(Crash::new(a, 2.0, Some(1.0)).is_err());
    assert!(Crash::new(a, 0.0, None).is_ok());
    assert!(RandomCrashes::new(1, Some(0.0), None).is_err());
    assert!(RandomCrashes::new(1, None, Some((3.0, 2.0))).is_err());
    assert!(RandomCrashes::new(1, None, Some((-1.0, 2.0))).is_err());
    assert!(RandomCrashes::new(1, None, Some((2.0, 2.0))).is_ok());
    assert!(Partition::new([a], -1.0, None).is_err());
    assert!(Partition::new([a], 1.0, Some(1.0)).is_err());
    assert!(NodeJoin::new(spec("z", vec![]), -1.0).is_err());
    assert!(NodeLeave::new(a, -1.0).is_err());
    for p in [-0.1, 1.1, f64::NAN] {
        assert!(MessageLoss { probability: p, ..Default::default() }.validate().is_err());
    }
    assert!(MessageLoss { probability: 0.0, ..Default::default() }.validate().is_ok());
    assert!(MessageLoss { start: 2.0, end: Some(2.0), ..Default::default() }.validate().is_err());
}

#[test]
fn parsing_rejects_malformed_documents() {
    for bad in [
        "[]",
        r#"{"crashes": {"node": "a"}}"#,
        r#"{"crashes": [5]}"#,
        r#"{"crashes": [{"node": 1, "at": 1}]}"#,
        r#"{"crashes": [{"node": "a", "at": "soon"}]}"#,
        r#"{"partitions": [{"nodes": "ab", "at": 1}]}"#,
        r#"{"losses": [{"senders": "a"}]}"#,
        r#"{"joins": [{"node": "z", "at": 1, "gpus": [{"gpu_type": "A100", "count": 0, "vram_gb": 80}]}]}"#,
        r#"{"joins": [{"node": "z", "at": 1, "gpus": [{"gpu_type": "A100", "count": 1, "vram_gb": 0}]}]}"#,
        r#"{"joins": [{"node": "", "at": 1, "gpus": []}]}"#,
        r#"{"joins": [{"node": "z", "at": 1, "gpus": []}, {"node": "z", "at": 2, "gpus": []}]}"#,
        r#"{"joins": [{"node": "z", "at": -1, "gpus": []}]}"#,
        r#"{"leaves": [{"node": "a", "at": -1}]}"#,
        r#"{"leaves": [{"node": "a", "at": 1, "extra": 1}]}"#,
    ] {
        assert!(parse(bad).is_err(), "{bad} should be rejected");
    }
    assert!(parse(r#"{"joins": [{"node": "z", "at": 1, "gpus": []}]}"#).is_ok());
}

#[test]
fn crash_overlap_boundary_and_sorting() {
    // a restart exactly at the next crash's time still counts as down
    let e = Scenario::new(vec![crash("a", 1.0, Some(3.0)), crash("a", 3.0, None)], None, vec![], vec![], vec![], vec![])
        .unwrap_err();
    assert!(e.0.contains("while already down"));
    // input order does not matter; output is sorted by time
    let s = Scenario::new(vec![crash("a", 5.0, None), crash("b", 1.0, None)], None, vec![], vec![], vec![], vec![]).unwrap();
    assert_eq!(s.crashes[0].node, id("b"));
    // a healed partition may be joined by the same node again
    let p1 = Partition::new([id("a")], 1.0, Some(3.0)).unwrap();
    let p2 = Partition::new([id("a")], 3.0, None).unwrap();
    Scenario::new(vec![], None, vec![p1, p2], vec![], vec![], vec![]).unwrap();
}

#[test]
fn partition_drop_is_deterministic_and_loss_probability_one_never_draws() {
    use tensor::util::Rng;
    let mut r1 = Rng::new(0);
    let mut r2 = Rng::new(0);
    let loss = [MessageLoss::default()];
    for _ in 0..10 {
        assert!(is_dropped(&loss, &[], &mut r1, 1.0, id("a"), id("b"), "X"));
    }
    // the stream is untouched by probability-1 losses
    assert_eq!(r1.f64(), r2.f64());
}
