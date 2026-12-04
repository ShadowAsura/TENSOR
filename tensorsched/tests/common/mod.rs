#![allow(dead_code)]
//! Helpers shared by the full-cluster tests.

use std::sync::Arc;

use tensor::clusters::{ForwardingSpec, Layout, PeerOptions, PlacementKind};
use tensor::types::ids::{GpuType, JobId, NodeId};
use tensor::types::metrics::Metric;
use tensor::runtime::sim::{SimResult, Simulator};
use tensor::types::{GpuGroup, Job, NodeSpec};
use tensor::util::Rng;
use tensor::workloads::Submission;
use tensor::util::{FxMap, FxSet};

pub fn id(s: &str) -> NodeId {
    NodeId::new(s)
}

pub fn ids(names: &[&str]) -> Vec<NodeId> {
    names.iter().map(|n| id(n)).collect()
}

pub fn gpu(kind: &str, count: u32, vram: f64) -> GpuGroup {
    GpuGroup { gpu_type: GpuType::new(kind), count, vram_gb: vram }
}

pub fn spec(name: &str, groups: Vec<GpuGroup>) -> NodeSpec {
    NodeSpec::new(id(name), groups)
}

pub fn job(name: &str, gpus: u32, vram: f64, runtimes: &[(&str, f64)]) -> Arc<Job> {
    Arc::new(Job {
        job_id: JobId::new(name),
        gpu_count: gpus,
        min_vram_gb: vram,
        runtime_by_gpu: runtimes.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(), gpus_by_type: Vec::new(),
    })
}

/// A job that runs on A100 only.
pub fn a100_job(name: &str, runtime: f64) -> Arc<Job> {
    job(name, 1, 40.0, &[("A100", runtime)])
}

pub fn completed(result: &SimResult) -> FxSet<JobId> {
    result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobCompleted { job_id, .. } => Some(*job_id),
            _ => None,
        })
        .collect()
}

pub fn job_ids(names: impl IntoIterator<Item = String>) -> FxSet<JobId> {
    names.into_iter().map(|n| JobId::new(&n)).collect()
}

pub fn completion_counts(result: &SimResult) -> FxMap<JobId, usize> {
    let mut counts = FxMap::default();
    for o in &result.observations {
        if let Metric::JobCompleted { job_id, .. } = &o.metric {
            *counts.entry(*job_id).or_insert(0) += 1;
        }
    }
    counts
}

/// Workers of every job start, in order.
pub fn started_on(result: &SimResult, job: &str) -> Vec<NodeId> {
    let job = JobId::new(job);
    result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobStarted { job_id, worker, .. } if *job_id == job => Some(*worker),
            _ => None,
        })
        .collect()
}

/// At every instant, each worker runs at most `cap` GPUs.
pub fn assert_never_overbooked(result: &SimResult, cap: i64) {
    let mut changes: FxMap<NodeId, Vec<(f64, i64)>> = FxMap::default();
    for run in &result.executions {
        let v = changes.entry(run.node_id).or_default();
        v.push((run.start, run.gpu_count as i64));
        v.push((run.end, -(run.gpu_count as i64)));
    }
    for (worker, mut deltas) in changes {
        // At a tie, the release (negative) sorts before the start.
        deltas.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut in_use = 0;
        for (_, d) in deltas {
            in_use += d;
            assert!((0..=cap).contains(&in_use), "{worker} runs {in_use} GPUs");
        }
    }
}

pub fn same_observations(a: &SimResult, b: &SimResult) -> bool {
    a.observations.len() == b.observations.len()
        && a.observations
            .iter()
            .zip(&b.observations)
            .all(|(x, y)| x.time == y.time && x.node_id == y.node_id && format!("{:?}", x.metric) == format!("{:?}", y.metric))
}

pub fn run_until_done(sim: &mut Simulator, until: f64) {
    sim.run(Some(until), true);
}

pub fn options(placement: PlacementKind, forwarding: Option<ForwardingSpec>, seed: u64) -> PeerOptions {
    PeerOptions::new(placement, forwarding, 0.25, seed)
}

pub fn static_layout(neighborhoods: tensor::util::OrdMap<NodeId, tensor::interfaces::NodeSet>) -> Layout {
    Layout::Static { neighborhoods, members: None, links: None }
}

/// L40 nodes then A100 nodes, two GPUs each.
pub fn mixed(l40: usize, a100: usize) -> Vec<NodeSpec> {
    let mut v = Vec::new();
    for i in 1..=l40 {
        v.push(spec(&format!("l40-{i}"), vec![gpu("L40", 2, 48.0)]));
    }
    for i in 1..=a100 {
        v.push(spec(&format!("a100-{i}"), vec![gpu("A100", 2, 80.0)]));
    }
    v
}

pub fn node_ids(specs: &[NodeSpec]) -> Vec<NodeId> {
    specs.iter().map(|s| s.node_id).collect()
}

/// (GPU count, minimum VRAM per GPU in GB, shortest and longest L40 runtime)
const PROFILES: [(u32, f64, f64, f64); 3] = [(1, 24.0, 2.0, 6.0), (1, 64.0, 4.0, 10.0), (2, 48.0, 6.0, 14.0)];

/// `count` jobs for L40 and A100 clusters, with exponential interarrival
/// times (`rate` jobs per second): input for the protocol tests.
pub fn poisson_workload(seed: u64, count: usize, rate: f64) -> Vec<Submission> {
    let mut rng = Rng::seeded(seed, &[], "workload");
    let mut at = 0.0;
    (0..count)
        .map(|i| {
            at += rng.expovariate(rate);
            let (gpus, vram, lo, hi) = *rng.choice(&PROFILES);
            let runtime = rng.uniform(lo, hi);
            let runtimes = vec![(GpuType::new("L40"), runtime), (GpuType::new("A100"), runtime * 0.75)];
            let job = Job::checked(JobId::new(&format!("job-{}", i + 1)), gpus, vram, runtimes).expect("valid job");
            Submission { at, job: Arc::new(job) }
        })
        .collect()
}

/// A made-up trace file for tests: 8B, 32B and 70B requests a second apart.
pub fn trace_file() -> String {
    static FILE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    FILE.get_or_init(|| {
        let path = std::env::temp_dir().join(format!("tensor-fixture-{}.tsv", std::process::id()));
        let lines: String = (0..20_000).map(|i| format!("{i}\t{}\t400\t100\n", [8, 32, 70][i % 3])).collect();
        std::fs::write(&path, lines).expect("write the fixture trace");
        path.to_str().expect("a UTF-8 path").to_string()
    })
    .clone()
}
