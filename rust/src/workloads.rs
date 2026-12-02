//! Synthetic, seeded job workloads (mirrors `torchsched/workloads.py`).
//! Streams are new (not bit-identical to Python's `random`); distributions match.

use std::sync::Arc;

use crate::ids::{GpuType, JobId};
use crate::types::Job;
use crate::util::Rng;

/// (GPU count, minimum VRAM per GPU in GB, shortest and longest L40 runtime)
pub const PROFILES: [(u32, f64, f64, f64); 3] = [(1, 24.0, 2.0, 6.0), (1, 64.0, 4.0, 10.0), (2, 48.0, 6.0, 14.0)];
/// An A100 runs a job in this fraction of its L40 time.
pub const A100_SPEEDUP: f64 = 0.75;

#[derive(Clone, Debug)]
pub struct Submission {
    pub at: f64,
    pub job: Arc<Job>,
}

/// `count` jobs with exponential interarrival times (`arrival_rate` jobs
/// per second), each drawn from `PROFILES` with a uniform L40 runtime.
pub fn poisson_workload(seed: u64, count: usize, arrival_rate: f64) -> Vec<Submission> {
    assert!(arrival_rate > 0.0);
    let mut rng = Rng::seeded(seed, &[], "workload");
    let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
    let mut at = 0.0;
    (0..count)
        .map(|i| {
            at += rng.expovariate(arrival_rate);
            let (gpu_count, min_vram, lo, hi) = *rng.choice(&PROFILES);
            let runtime = rng.uniform(lo, hi);
            let job = Job::checked(
                JobId::new(&format!("job-{}", i + 1)),
                gpu_count,
                min_vram,
                vec![(l40, runtime), (a100, runtime * A100_SPEEDUP)],
            )
            .expect("valid job");
            Submission { at, job: Arc::new(job) }
        })
        .collect()
}

/// Legacy arrivals and profiles with seeded, job-specific A100 speedups.
pub fn heterogeneous_workload(seed: u64, count: usize, arrival_rate: f64) -> Vec<Submission> {
    let mut rng = Rng::seeded(seed, &[], "heterogeneous-speedups");
    let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
    poisson_workload(seed, count, arrival_rate)
        .into_iter()
        .map(|s| {
            let l40_runtime = s.job.runtime_on(l40).unwrap();
            let speedup = *rng.choice(&[0.35, 0.6, 0.9]);
            let mut job = (*s.job).clone();
            job.runtime_by_gpu = vec![(l40, l40_runtime), (a100, l40_runtime * speedup)];
            job.validate().expect("valid job");
            Submission { at: s.at, job: Arc::new(job) }
        })
        .collect()
}

#[cfg(test)]
#[path = "workloads_tests.rs"]
mod tests;
