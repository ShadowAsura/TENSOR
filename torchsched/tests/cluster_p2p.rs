//! End-to-end ports of test_gossip.py, test_periodic.py, test_sampling.py,
//! test_beehive.py and test_forwarding.py.

mod common;

use std::sync::Arc;

use common::*;
use torch::clusters::{self, BeehiveOptions, ForwardingSpec, PeerOptions, PlacementKind};
use torch::types::ids::{JobId, NodeId};
use torch::types::messages::MsgKind;
use torch::types::metrics::Metric;
use torch::scenarios::MessageLoss;
use torch::runtime::sim::{SimResult, Simulator};
use torch::topology;
use torch::types::{Job, NodeSpec};
use torch::util::Rng;
use torch::workloads::poisson_workload;

fn submit_round_robin(sim: &mut Simulator, jobs: &[(Arc<Job>, f64)], ids: &[NodeId]) {
    for (i, (j, at)) in jobs.iter().enumerate() {
        sim.submit(j.clone(), *at, ids[i % ids.len()]);
    }
}

fn all_ids(jobs: &[(Arc<Job>, f64)]) -> torch::util::FxSet<JobId> {
    jobs.iter().map(|(j, _)| j.job_id).collect()
}

fn poisson(seed: u64, count: usize, rate: f64) -> Vec<(Arc<Job>, f64)> {
    poisson_workload(seed, count, rate).into_iter().map(|s| (s.job, s.at)).collect()
}

// ---- gossip -------------------------------------------------------------

fn gossip_cluster() -> Vec<NodeSpec> {
    mixed(4, 4)
}

/// Jobs every node can run, so placement never depends on forwarding.
fn gossip_workload(count: usize, seed: u64) -> Vec<(Arc<Job>, f64)> {
    let mut rng = Rng::new(seed);
    let mut at = 0.0;
    (0..count)
        .map(|i| {
            at += rng.expovariate(3.0);
            let runtime = rng.uniform(1.0, 5.0);
            let gpus = if rng.f64() < 0.5 { 1 } else { 2 };
            (job(&format!("j{i}"), gpus, 24.0, &[("L40", runtime), ("A100", runtime * 0.75)]), at)
        })
        .collect()
}

fn run_gossip(neighborhoods: torch::util::OrdMap<NodeId, torch::interfaces::NodeSet>, jobs: &[(Arc<Job>, f64)], seed: u64) -> SimResult {
    let specs = gossip_cluster();
    let nodes = clusters::gossip(
        &specs,
        static_layout(neighborhoods),
        &options(PlacementKind::Strict, None, seed),
        0.5,
        3.0,
    )
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    submit_round_robin(&mut sim, jobs, &node_ids(&specs));
    sim.run(Some(1000.0), true);
    std::mem::take(&mut sim.result)
}

#[test]
fn gossip_cluster_completes_every_job_without_overbooking() {
    let ids = node_ids(&gossip_cluster());
    for layout in ["ring", "full"] {
        let neighborhoods = if layout == "ring" {
            topology::ring_with_shortcuts(&ids, 1, 4).unwrap()
        } else {
            topology::full_mesh(&ids)
        };
        let jobs = gossip_workload(60, 9);
        let result = run_gossip(neighborhoods, &jobs, 1);
        assert_eq!(completed(&result), all_ids(&jobs), "{layout}");
        assert!(result.end_time < 1000.0);
        assert!(result.messages.get(MsgKind::StatusPush) > 0);
        assert_never_overbooked(&result, 2);
    }
}

#[test]
fn gossip_runs_are_deterministic() {
    let ids = node_ids(&gossip_cluster());
    let jobs = gossip_workload(60, 9);
    let first = run_gossip(topology::full_mesh(&ids), &jobs, 3);
    let second = run_gossip(topology::full_mesh(&ids), &jobs, 3);
    assert!(same_observations(&first, &second));
    assert_eq!(first.messages.0, second.messages.0);
}

#[test]
fn simulator_stops_when_jobs_finish_despite_periodic_timers() {
    let ids = node_ids(&gossip_cluster());
    let only = job("only", 1, 24.0, &[("L40", 2.0), ("A100", 2.0)]);
    let result = run_gossip(topology::full_mesh(&ids), &[(only, 1.0)], 1);
    assert_eq!(result.end_time, 3.0); // placed from the local worker at t=1
}

// ---- periodic / sampling ---------------------------------------------------

fn p2p_cluster() -> Vec<NodeSpec> {
    mixed(6, 3)
}

fn run_design(design: &str, seed: u64) -> (torch::util::OrdMap<NodeId, torch::interfaces::NodeSet>, Vec<(Arc<Job>, f64)>, SimResult) {
    let specs = p2p_cluster();
    let ids = node_ids(&specs);
    let neighborhoods = topology::ring_with_shortcuts(&ids, 1, seed).unwrap();
    let opts = PeerOptions::new(
        PlacementKind::Backfill,
        Some(ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 }),
        0.25,
        seed,
    );
    let layout = static_layout(neighborhoods.clone());
    let nodes = match design {
        "periodic" => clusters::periodic(&specs, layout, &opts, 0.5, 3.0),
        "sampling" => clusters::sampling(&specs, layout, &opts, 2, 1.0),
        "gossip" => clusters::gossip(&specs, layout, &opts, 0.5, 3.0),
        other => panic!("{other}"),
    }
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    // The default workload includes 64 GB jobs only A100 nodes can run.
    let jobs = poisson(seed, 80, 4.0);
    submit_round_robin(&mut sim, &jobs, &ids);
    sim.run(Some(2000.0), true);
    (neighborhoods, jobs, std::mem::take(&mut sim.result))
}

#[test]
fn periodic_cluster_completes_every_job_without_overbooking() {
    let (neighborhoods, jobs, result) = run_design("periodic", 4);
    assert_eq!(completed(&result), all_ids(&jobs));
    // Each node pushes to every neighbor once per interval (plus at boot).
    let rounds = (result.end_time / 0.5) as i64 + 1;
    let degree: i64 = neighborhoods.values().map(|p| p.len() as i64).sum();
    let extra = result.messages.get(MsgKind::StatusPush) as i64 - degree * (rounds - 1);
    assert!(0 < extra && extra <= degree, "extra pushes {extra}");
    assert_never_overbooked(&result, 2);
}

#[test]
fn periodic_and_sampling_runs_are_deterministic() {
    for design in ["periodic", "sampling", "gossip"] {
        let (_, _, a) = run_design(design, 7);
        let (_, _, b) = run_design(design, 7);
        assert!(same_observations(&a, &b), "{design}");
        assert_eq!(a.messages.0, b.messages.0);
    }
}

#[test]
fn sampling_cluster_completes_every_job_without_overbooking() {
    let (_, jobs, result) = run_design("sampling", 4);
    assert_eq!(completed(&result), all_ids(&jobs));
    assert!(result.messages.get(MsgKind::ProbeRequest) > 0);
    assert_eq!(result.messages.get(MsgKind::ProbeRequest), result.messages.get(MsgKind::ProbeReply));
    assert_eq!(result.messages.get(MsgKind::StatusPush), 0); // no standing view to maintain
    assert_never_overbooked(&result, 2);
}

// ---- beehive -----------------------------------------------------------------

fn beehive_specs() -> Vec<NodeSpec> {
    vec![
        spec("a", vec![gpu("L40", 2, 48.0)]),
        spec("b", vec![gpu("A100", 2, 80.0)]),
        spec("c", vec![gpu("A100", 2, 80.0)]),
    ]
}

fn beehive_nodes(specs: &[NodeSpec], opts: BeehiveOptions) -> Vec<torch::node::Node> {
    let ids = node_ids(specs);
    clusters::beehive(
        specs,
        static_layout(topology::full_mesh(&ids)),
        &options(PlacementKind::Strict, None, 0),
        opts,
    )
    .unwrap()
}

#[test]
fn beehive_completes_heterogeneous_workload_without_overbooking() {
    let specs = beehive_specs();
    let ids = node_ids(&specs);
    let run = || {
        let mut sim = Simulator::new(beehive_nodes(&specs, BeehiveOptions::default()), 0.02, 0, None);
        let jobs = poisson(7, 30, 2.0);
        submit_round_robin(&mut sim, &jobs, &ids);
        sim.run(Some(2000.0), true);
        (jobs, std::mem::take(&mut sim.result))
    };
    let (jobs, result) = run();
    assert_eq!(completed(&result), all_ids(&jobs));
    assert_never_overbooked(&result, 2);
    assert!(same_observations(&run().1, &result));
}

#[test]
fn beehive_lost_release_expires_and_returns_capacity() {
    let specs = beehive_specs();
    let mut sim = Simulator::new(beehive_nodes(&specs, BeehiveOptions::default()), 0.02, 0, None);
    sim.losses = vec![MessageLoss { kinds: Some(["ReleaseRequest"].into_iter().collect()), ..Default::default() }];
    sim.submit(a100_job("j", 0.5), 0.0, id("a"));
    sim.run(Some(35.0), false);
    assert!(!completed(&sim.result).is_empty());
    assert!(sim.result.messages.get(MsgKind::ReleaseRequest) > 0);
    for node in sim.nodes.values() {
        let status = node.worker.as_ref().unwrap().status(35.0);
        assert_eq!(status.free_gpus, vec![2], "{}", node.node_id());
    }
}

#[test]
fn beehive_crashed_worker_job_is_retried() {
    let specs = beehive_specs();
    let mut sim = Simulator::new(beehive_nodes(&specs, BeehiveOptions::default()), 0.02, 0, None);
    sim.submit(a100_job("j", 10.0), 0.0, id("a"));
    sim.run(Some(0.15), false);
    let worker = started_on(&sim.result, "j")[0];
    assert!(worker == id("b") || worker == id("c"));
    sim.crash(worker, 0.2, None);
    sim.run(Some(100.0), true);
    assert!(completed(&sim.result).contains(&JobId::new("j")));
    assert!(sim.result.executions.len() >= 2);
}

// ---- forwarding ----------------------------------------------------------------

fn forwarding_cluster() -> Vec<NodeSpec> {
    let mut v = mixed(6, 0);
    for i in 1..=2 {
        v.push(spec(&format!("a100-{i}"), vec![gpu("A100", 2, 80.0)]));
    }
    v
}

/// A mix that includes 64 GB jobs only the A100 nodes can run.
fn forwarding_workload() -> Vec<(Arc<Job>, f64)> {
    let mut rng = Rng::new(2);
    let mut at = 0.0;
    (0..60)
        .map(|i| {
            at += rng.expovariate(2.0);
            let runtime = rng.uniform(1.0, 4.0);
            let big = rng.f64() < 1.0 / 3.0;
            let j = if big {
                job(&format!("j{i}"), 1, 64.0, &[("A100", runtime * 0.75)])
            } else {
                job(&format!("j{i}"), 1, 24.0, &[("L40", runtime), ("A100", runtime * 0.75)])
            };
            (j, at)
        })
        .collect()
}

fn run_forwarding(jobs: &[(Arc<Job>, f64)], forwarding: bool) -> SimResult {
    let specs = forwarding_cluster();
    let ids = node_ids(&specs);
    let seed = 5;
    let fwd = forwarding.then(|| ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 });
    let nodes = clusters::gossip(
        &specs,
        static_layout(topology::ring_with_shortcuts(&ids, 1, seed).unwrap()),
        &options(PlacementKind::Strict, fwd, seed),
        0.5,
        3.0,
    )
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    submit_round_robin(&mut sim, jobs, &ids);
    sim.run(Some(500.0), true);
    std::mem::take(&mut sim.result)
}

#[test]
fn forwarding_lets_every_job_reach_a_neighborhood_that_can_run_it() {
    let jobs = forwarding_workload();
    let stuck = run_forwarding(&jobs, false);
    assert!(completed(&stuck).len() < jobs.len()); // some never run

    let result = run_forwarding(&jobs, true);
    assert_eq!(completed(&result), all_ids(&jobs));
    assert!(result.messages.get(MsgKind::ForwardJob) > 0);
    let accepted = result.observations.iter().filter(|o| matches!(o.metric, Metric::JobAccepted { .. })).count();
    assert_eq!(accepted, jobs.len()); // forwarding never double counts arrivals

    let big: torch::util::FxSet<JobId> =
        jobs.iter().filter(|(j, _)| j.min_vram_gb == 64.0).map(|(j, _)| j.job_id).collect();
    assert!(!big.is_empty());
    for run in &result.executions {
        if big.contains(&run.job_id) {
            assert!(run.node_id.name().starts_with("a100"), "{}", run.node_id);
        }
    }
    assert_never_overbooked(&result, 2);
}

#[test]
fn forwarding_runs_are_deterministic() {
    let jobs = forwarding_workload();
    let (a, b) = (run_forwarding(&jobs, true), run_forwarding(&jobs, true));
    assert!(same_observations(&a, &b));
    assert_eq!(a.messages.0, b.messages.0);
}

#[test]
fn forward_hold_still_completes_everything() {
    let specs = forwarding_cluster();
    let ids = node_ids(&specs);
    let nodes = clusters::gossip(
        &specs,
        static_layout(topology::ring_with_shortcuts(&ids, 1, 5).unwrap()),
        &options(
            PlacementKind::Backfill,
            Some(ForwardingSpec::Ring { order: Some(ids.clone()), seed: 5, hold: 0.2, jitter: 0.5 }),
            5,
        ),
        0.5,
        3.0,
    )
    .unwrap();
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    let jobs = forwarding_workload();
    submit_round_robin(&mut sim, &jobs, &ids);
    sim.run(Some(500.0), true);
    assert_eq!(completed(&sim.result), all_ids(&jobs));
}
