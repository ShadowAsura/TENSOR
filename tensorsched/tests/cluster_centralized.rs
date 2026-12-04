//! The centralized design end to end, the service model, and message loss.

mod common;

use common::*;
use tensor::clusters::{centralized, CentralizedOptions, PlacementKind};
use tensor::types::events::{Event, TimerKey};
use tensor::types::ids::{JobId, NodeId};
use tensor::types::messages::{LookupReply, Message, MsgKind, StatusChanged, StatusPush};
use tensor::types::metrics::Metric;
use tensor::scenarios::MessageLoss;
use tensor::runtime::sim::{ServiceModel, SimResult, Simulator};
use tensor::types::{NodeSpec, Status};
use tensor::util::{FxMap, FxSet};

fn run_centralized(
    specs: &[NodeSpec],
    jobs: &[(std::sync::Arc<tensor::types::Job>, f64)],
    placement: PlacementKind,
    latency: f64,
) -> Simulator {
    let nodes = centralized(specs, placement, &CentralizedOptions::default()).unwrap();
    let mut sim = Simulator::new(nodes, latency, 0, None);
    for (j, at) in jobs {
        sim.submit(j.clone(), *at, id("coordinator"));
    }
    sim.run(None, false);
    sim
}

/// job -> (start, finish, worker)
fn timeline(result: &SimResult) -> FxMap<JobId, (f64, f64, NodeId)> {
    let mut starts = FxMap::default();
    let mut finishes = FxMap::default();
    for o in &result.observations {
        match &o.metric {
            Metric::JobStarted { job_id, worker, .. } => {
                starts.insert(*job_id, (o.time, *worker));
            }
            Metric::JobCompleted { job_id, .. } => {
                finishes.insert(*job_id, o.time);
            }
            _ => {}
        }
    }
    starts.into_iter().map(|(j, (s, w))| (j, (s, finishes[&j], w))).collect()
}

fn workload(seed: u64, count: usize, rate: f64) -> Vec<(std::sync::Arc<tensor::types::Job>, f64)> {
    poisson_workload(seed, count, rate).into_iter().map(|s| (s.job, s.at)).collect()
}

#[test]
fn backfill_never_delays_this_workload_relative_to_strict_fifo() {
    let specs = mixed(2, 2);
    let jobs = workload(42, 100, 5.0);
    let strict = timeline(&run_centralized(&specs, &jobs, PlacementKind::Strict, 0.0).result);
    let backfill = timeline(&run_centralized(&specs, &jobs, PlacementKind::Backfill, 0.0).result);
    let arrival: FxMap<JobId, f64> = jobs.iter().map(|(j, at)| (j.job_id, *at)).collect();
    let mean_delay = |t: &FxMap<JobId, (f64, f64, NodeId)>| {
        t.iter().map(|(k, (s, _, _))| s - arrival[k]).sum::<f64>() / t.len() as f64
    };
    assert_eq!((backfill.len(), strict.len()), (100, 100));
    assert!(mean_delay(&backfill) < mean_delay(&strict));
}

#[test]
fn mixed_gpu_node_runs_jobs_on_the_right_groups() {
    let ws = spec("ws", vec![gpu("RTX4090", 1, 24.0), gpu("A6000", 2, 48.0)]);
    let jobs = vec![
        (job("small", 1, 16.0, &[("RTX4090", 1.0), ("A6000", 2.0)]), 0.0),
        (job("big", 2, 40.0, &[("A6000", 3.0)]), 0.0),
        (job("next", 1, 16.0, &[("RTX4090", 1.0)]), 0.5),
    ];
    let sim = run_centralized(&[ws], &jobs, PlacementKind::Strict, 0.0);
    let types: FxMap<JobId, &str> = sim
        .result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobStarted { job_id, gpu_type, .. } => Some((*job_id, gpu_type.name())),
            _ => None,
        })
        .collect();
    assert_eq!(types[&JobId::new("small")], "RTX4090");
    assert_eq!(types[&JobId::new("big")], "A6000");
    assert_eq!(types[&JobId::new("next")], "RTX4090");
    assert_eq!(timeline(&sim.result)[&JobId::new("next")].0, 1.0); // waits for the 4090
}

#[test]
fn network_latency_delays_but_never_double_books() {
    let sim = run_centralized(&mixed(2, 2), &workload(5, 120, 4.0), PlacementKind::Strict, 0.05);
    let accepted = sim.result.observations.iter().filter(|o| matches!(o.metric, Metric::JobAccepted { .. })).count();
    assert_eq!(accepted, 120);
    assert_eq!(timeline(&sim.result).len(), 120);
    assert_eq!(sim.result.messages.get(MsgKind::ReserveRequest), 120);
    assert_eq!(sim.result.undeliverable, 0);
}

#[test]
fn registry_membership_runs_a_workload_and_never_overbooks() {
    let opts = CentralizedOptions {
        membership: tensor::clusters::CentralizedMembership::Registry,
        ..CentralizedOptions::default()
    };
    let nodes = centralized(&mixed(2, 2), PlacementKind::Backfill, &opts).unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    let jobs = workload(3, 60, 4.0);
    for (j, at) in &jobs {
        sim.submit(j.clone(), *at, id("coordinator"));
    }
    sim.run(Some(1000.0), true);
    assert_eq!(completed(&sim.result).len(), 60);
    assert_eq!(sim.result.messages.get(MsgKind::Heartbeat), 0);
    assert_never_overbooked(&sim.result, 2);
}

// ---- service model --------------------------------------------------------

fn status(name: &str) -> std::sync::Arc<Status> {
    std::sync::Arc::new(Status {
        spec: spec(name, vec![gpu("A100", 2, 80.0)]),
        free_gpus: vec![2],
        incarnation: 1,
        version: 0,
        observed_at: 0.0,
    })
}

#[test]
fn service_cost_is_per_network_request_plus_per_status_it_carries() {
    let model = ServiceModel { per_event: 0.001, per_status: 0.0001 };
    let (one, two) = (status("a"), status("b"));
    let cost = |event: &Event| model.cost(id("me"), event);
    let recv = |from: &str, msg: Message| Event::Received { sender: id(from), msg };
    assert_eq!(cost(&Event::JobSubmitted(a100_job("j", 1.0))), 0.001);
    assert!((cost(&recv("x", StatusChanged { status: one.clone() }.into())) - 0.0011).abs() < 1e-12);
    assert!((cost(&recv("x", StatusPush { statuses: vec![one.clone(), two] }.into())) - 0.0012).abs() < 1e-12);
    let lookup = || LookupReply { lookup_id: tensor::types::ids::Tag::new(id("me"), 1), candidates: vec![one.clone(); 10] };
    assert!((cost(&recv("x", lookup().into())) - 0.002).abs() < 1e-12);
    // In process: free.
    assert_eq!(cost(&recv("me", lookup().into())), 0.0);
    assert_eq!(cost(&Event::TimerFired(TimerKey::local(1))), 0.0);
    assert_eq!(cost(&Event::Boot), 0.0);
}

fn run_service(workers: usize, jobs: usize, service: Option<ServiceModel>) -> SimResult {
    let specs: Vec<NodeSpec> = (0..workers).map(|i| spec(&format!("w{i}"), vec![gpu("A100", 2, 80.0)])).collect();
    let nodes = centralized(&specs, PlacementKind::Backfill, &CentralizedOptions::default()).unwrap();
    let mut sim = Simulator::new(nodes, 0.01, 0, service);
    for i in 0..jobs {
        sim.submit(a100_job(&format!("j{i}"), 1.0), 0.01 * i as f64, id("coordinator"));
    }
    sim.run(Some(1000.0), true);
    assert_eq!(completed(&sim.result).len(), jobs);
    std::mem::take(&mut sim.result)
}

#[test]
fn no_service_model_means_instant_handling() {
    assert!(run_service(4, 8, None).busy_seconds.is_empty());
}

#[test]
fn busy_node_queues_work_and_finishes_later_than_instant_handling() {
    let instant = run_service(4, 8, None);
    let slow = run_service(4, 8, Some(ServiceModel { per_event: 0.02, per_status: 0.001 }));
    assert!(slow.end_time > instant.end_time);
    assert!(slow.busy_seconds[&id("coordinator")] > 0.0);
    assert!(slow.busy_seconds.values().all(|s| *s <= slow.end_time));
}

#[test]
fn busy_time_is_also_totalled_inside_the_window() {
    // Ten submissions of 1 s each, back to back from t = 0.
    let mut sim = backlogged_coordinator(10);
    sim.busy_window = (2.5, 4.0);
    sim.run(Some(1000.0), true);
    assert!((sim.result.window_busy_seconds[&id("coordinator")] - 1.5).abs() < 1e-9);
    assert!(sim.result.busy_seconds[&id("coordinator")] >= 10.0);
}

#[test]
fn service_model_runs_are_deterministic() {
    let service = Some(ServiceModel { per_event: 0.001, per_status: 0.0001 });
    let (a, b) = (run_service(6, 12, service), run_service(6, 12, service));
    assert_eq!(a.end_time, b.end_time);
    assert_eq!(a.busy_seconds, b.busy_seconds);
}

/// Submit `jobs` to a coordinator that takes 1 s per submission, all at once
/// but 1 ms apart, so that all but the first wait in line.
fn backlogged_coordinator(jobs: usize) -> Simulator {
    let worker = spec("w", vec![gpu("A100", 1, 80.0)]);
    let nodes = centralized(&[worker], PlacementKind::Strict, &CentralizedOptions::default()).unwrap();
    let service = ServiceModel { per_event: 1.0, per_status: 0.0 };
    let mut sim = Simulator::new(nodes, 0.01, 0, Some(service));
    for i in 0..jobs {
        sim.submit(a100_job(&format!("j{i}"), 1.0), 0.001 * i as f64, id("coordinator"));
    }
    sim
}

#[test]
fn events_waiting_for_a_busy_node_are_handled_in_arrival_order() {
    let mut sim = backlogged_coordinator(20);
    sim.run(Some(1000.0), true);
    let accepted: Vec<(String, f64)> = sim
        .result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobAccepted { job_id, .. } => Some((job_id.name().to_string(), o.time)),
            _ => None,
        })
        .collect();
    let names: Vec<&str> = accepted.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, (0..20).map(|i| format!("j{i}")).collect::<Vec<_>>());
    // One submission per second of service time.
    assert!(accepted.windows(2).all(|w| w[1].1 - w[0].1 >= 1.0 - 1e-9));
}

#[test]
fn a_crash_loses_waiting_events_even_if_the_node_restarts_before_it_was_free() {
    let mut sim = backlogged_coordinator(5);
    // Down and up again while still inside the first submission's second.
    sim.crash(id("coordinator"), 0.1, Some(0.2));
    sim.run(Some(100.0), false);
    let lost: Vec<&str> = sim.result.lost_jobs.iter().map(|j| j.name()).collect();
    assert!(["j1", "j2", "j3", "j4"].iter().all(|j| lost.contains(j)), "{lost:?}");
    assert!(completed(&sim.result).len() <= 1);
}

// ---- lost messages: one coordinator, one worker -------------------------------

fn loss(kinds: &[&'static str], end: Option<f64>) -> MessageLoss {
    MessageLoss { end, kinds: Some(kinds.iter().copied().collect::<FxSet<_>>()), ..MessageLoss::default() }
}

fn lossy_centralized(losses: Vec<MessageLoss>, runtime: f64, until: Option<f64>) -> SimResult {
    let worker = spec("w", vec![gpu("A100", 1, 80.0)]);
    let nodes = centralized(&[worker], PlacementKind::Strict, &CentralizedOptions::default()).unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    sim.losses = losses;
    sim.submit(a100_job("j1", runtime), 1.0, id("coordinator"));
    match until {
        None => sim.run(Some(200.0), true),
        Some(u) => sim.run(Some(u), false),
    };
    std::mem::take(&mut sim.result)
}

fn completed_by(result: &SimResult) -> Vec<(String, String)> {
    result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobCompleted { job_id, worker } => Some((job_id.name().to_string(), worker.name().to_string())),
            _ => None,
        })
        .collect()
}

#[test]
fn lost_reserve_reply_is_resent_and_granted_once() {
    let r = lossy_centralized(vec![loss(&["ReserveReply"], Some(1.5))], 10.0, None);
    assert_eq!(r.dropped.named(), vec![("ReserveReply", 1)]);
    assert_eq!(r.messages.get(MsgKind::ReserveRequest), 2);
    assert_eq!(r.executions.len(), 1);
    assert_eq!(completed_by(&r), vec![("j1".to_string(), "w".to_string())]);
}

#[test]
fn unconfirmed_start_is_abandoned_but_its_finish_still_counts() {
    let r = lossy_centralized(vec![loss(&["StartReply"], None)], 10.0, None);
    assert_eq!(r.messages.get(MsgKind::StartRequest), 5);
    let abandoned: Vec<_> = r
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::RequestAbandoned { job_id, to, request } => Some((job_id.name(), to.name(), *request)),
            _ => None,
        })
        .collect();
    assert_eq!(abandoned, vec![("j1", "w", "StartRequest")]);
    assert_eq!(r.executions.len(), 1);
    assert_eq!(completed_by(&r).len(), 1);
}

#[test]
fn a_worker_whose_first_report_is_lost_is_asked_again() {
    // Both the boot report (t=0) and the answer to the first ask (t=1) are lost.
    let r = lossy_centralized(vec![loss(&["StatusPush"], Some(1.5))], 10.0, None);
    assert_eq!(r.dropped.named(), vec![("StatusPush", 2)]);
    assert_eq!(r.messages.get(MsgKind::ReportStatus), 2);
    assert_eq!(completed_by(&r), vec![("j1".to_string(), "w".to_string())]);
}

#[test]
fn lost_job_finished_is_resent_until_acknowledged() {
    let r = lossy_centralized(vec![loss(&["JobFinished"], Some(11.5))], 10.0, None);
    assert_eq!(r.dropped.named(), vec![("JobFinished", 1)]);
    assert_eq!(r.messages.get(MsgKind::JobFinished), 2);
    assert_eq!(r.messages.get(MsgKind::FinishedAck), 1);
    assert_eq!(completed_by(&r).len(), 1);
}

#[test]
fn worker_stops_resending_when_acks_never_arrive() {
    let r = lossy_centralized(vec![loss(&["FinishedAck"], None)], 1.0, Some(100.0));
    assert_eq!(r.messages.get(MsgKind::JobFinished), 5);
    assert_eq!(r.messages.get(MsgKind::FinishedAck), 5);
    assert_eq!(completed_by(&r).len(), 1);
}

#[test]
fn centralized_rejects_a_worker_named_like_the_coordinator() {
    let clash = spec("coordinator", vec![gpu("A100", 1, 80.0)]);
    assert!(centralized(&[clash], PlacementKind::Strict, &CentralizedOptions::default()).is_err());
}

// ---- strict FIFO invariants --------------------------------------------------
//
// Run the recorded cases (seed, job count, rate, cluster) and assert what any
// strict-FIFO run must satisfy.

#[test]
fn strict_fifo_keeps_its_invariants() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/strict_fifo_cases.json");
    let data: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let cases = data["data"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let n = |k: &str| case[k].as_u64().unwrap();
        let (seed, count) = (n("seed"), n("jobs") as usize);
        let rate = case["arrival_rate"].as_f64().unwrap();
        let specs = mixed(n("l40_nodes") as usize, n("a100_nodes") as usize);
        let jobs = workload(seed, count, rate);
        let sim = run_centralized(&specs, &jobs, PlacementKind::Strict, 0.0);
        let result = &sim.result;
        let label = format!("seed{seed}-{count}jobs");

        assert_eq!(completed(result).len(), count, "{label}");
        assert_eq!(completion_counts(result).values().filter(|c| **c != 1).count(), 0, "{label}");
        assert_never_overbooked(result, 2);

        let tl = timeline(result);
        let arrival: FxMap<JobId, f64> = jobs.iter().map(|(j, at)| (j.job_id, *at)).collect();
        let by_job: FxMap<JobId, _> = jobs.iter().map(|(j, _)| (j.job_id, j.clone())).collect();
        let mut types = FxMap::default();
        for o in &result.observations {
            if let Metric::JobStarted { job_id, gpu_type, .. } = &o.metric {
                types.insert(*job_id, *gpu_type);
            }
        }
        for (job_id, (start, finish, worker)) in &tl {
            assert!(*start >= arrival[job_id] - 1e-9, "{label}: {job_id} started before arriving");
            let runtime = by_job[job_id].runtime_by_gpu.iter().find(|(t, _)| *t == types[job_id]).unwrap().1;
            assert!((finish - start - runtime).abs() < 1e-9, "{label}: {job_id} ran {} not {runtime}", finish - start);
            assert!(worker.name().starts_with(&types[job_id].name().to_lowercase()), "{label}");
        }
        // Strict FIFO: jobs start in arrival order.
        let mut order: Vec<_> = tl.iter().map(|(j, (s, _, _))| (arrival[j], *s)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(order.windows(2).all(|w| w[0].1 <= w[1].1 + 1e-9), "{label}: FIFO order violated");
    }
}

#[test]
fn negative_service_times_are_rejected() {
    assert!(ServiceModel::new(-1.0, 0.0).is_err());
    assert!(ServiceModel::new(0.0, -1.0).is_err());
    assert!(ServiceModel::new(f64::NAN, 0.0).is_err());
    assert!(ServiceModel::new(0.0, 0.0).is_ok());
}
