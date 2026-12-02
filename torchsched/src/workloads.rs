//! Synthetic, seeded job workloads.
//! Every stream is a pure function of its seed.

use std::sync::Arc;

use crate::types::ids::{GpuType, JobId, NodeId};
use crate::types::Job;
use crate::util::Rng;

/// (GPU count, minimum VRAM per GPU in GB, shortest and longest L40 runtime)
pub const PROFILES: [(u32, f64, f64, f64); 3] = [(1, 24.0, 2.0, 6.0), (1, 64.0, 4.0, 10.0), (2, 48.0, 6.0, 14.0)];
/// An A100 runs a job in this fraction of its L40 time.
pub const A100_SPEEDUP: f64 = 0.75;
/// The A100/L40 runtime ratios of the heterogeneous workload.
pub const HETEROGENEOUS_SPEEDUPS: [f64; 3] = [0.35, 0.6, 0.9];

/// Expected GPU-seconds one job needs, if the share of work that lands on
/// A100s equals `a100_share`, their share of the cluster's GPUs.
pub fn mean_gpu_seconds(heterogeneous: bool, a100_share: f64) -> f64 {
    let l40: f64 = PROFILES.iter().map(|&(count, _, lo, hi)| count as f64 * (lo + hi) / 2.0).sum::<f64>()
        / PROFILES.len() as f64;
    let speedup = if heterogeneous {
        HETEROGENEOUS_SPEEDUPS.iter().sum::<f64>() / HETEROGENEOUS_SPEEDUPS.len() as f64
    } else {
        A100_SPEEDUP
    };
    l40 * (1.0 - a100_share + a100_share * speedup)
}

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

/// The order in which jobs enter the nodes: job `i` goes to entry
/// `i % len`. A seeded shuffle, so no stretch of arrivals lands on one kind of
/// node, as it would in the order a cluster is usually listed. It depends only
/// on the seed and the names, not on the order given.
pub fn ingress_order(seed: u64, nodes: &[NodeId]) -> Vec<NodeId> {
    let mut order = nodes.to_vec();
    order.sort_unstable_by_key(|n| n.name());
    Rng::seeded(seed, &[], "ingress").shuffle(&mut order);
    order
}

/// Legacy arrivals and profiles with seeded, job-specific A100 speedups.
pub fn heterogeneous_workload(seed: u64, count: usize, arrival_rate: f64) -> Vec<Submission> {
    let mut rng = Rng::seeded(seed, &[], "heterogeneous-speedups");
    let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
    poisson_workload(seed, count, arrival_rate)
        .into_iter()
        .map(|s| {
            let l40_runtime = s.job.runtime_on(l40).unwrap();
            let speedup = *rng.choice(&HETEROGENEOUS_SPEEDUPS);
            let mut job = (*s.job).clone();
            job.runtime_by_gpu = vec![(l40, l40_runtime), (a100, l40_runtime * speedup)];
            job.validate().expect("valid job");
            Submission { at: s.at, job: Arc::new(job) }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    // The streams are this crate's own, so the tests assert the distributions
    // (interarrival gaps, profile shares, runtime means) and determinism.

    use super::*;

    fn same(a: &[Submission], b: &[Submission]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.at == y.at && *x.job == *y.job)
    }

    #[test]
    fn ingress_order_is_a_seeded_shuffle_of_the_names() {
        let listed: Vec<NodeId> =
            (0..40).map(|i| NodeId::new(&format!("{}-{i:02}", if i < 20 { "l40" } else { "a100" }))).collect();
        let reversed: Vec<NodeId> = listed.iter().rev().copied().collect();
        let order = ingress_order(3, &listed);
        assert_eq!(order, ingress_order(3, &reversed));
        assert_ne!(order, ingress_order(4, &listed));
        let names = |v: &[NodeId]| {
            let mut v: Vec<&str> = v.iter().map(|n| n.name()).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(names(&order), names(&listed));
        // Both GPU types turn up among the first arrivals.
        let early = order[..10].iter().filter(|n| n.name().starts_with("a100")).count();
        assert!((1..10).contains(&early), "{early}");
    }

    #[test]
    fn arrivals_increase_and_seeds_are_reproducible() {
        let w = poisson_workload(1, 50, 2.0);
        assert_eq!(w.len(), 50);
        assert!(w[0].at > 0.0);
        assert!(w.windows(2).all(|p| p[0].at <= p[1].at));
        assert!(same(&poisson_workload(1, 50, 2.0), &w));
        assert!(!same(&poisson_workload(2, 50, 2.0), &w));
        assert!(poisson_workload(1, 0, 2.0).is_empty());
    }

    #[test]
    #[should_panic]
    fn rejects_zero_rate() {
        poisson_workload(1, 5, 0.0);
    }

    #[test]
    #[should_panic]
    fn rejects_negative_rate() {
        poisson_workload(1, 5, -1.0);
    }

    #[test]
    fn jobs_are_valid_and_follow_the_profiles() {
        let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
        for (i, s) in poisson_workload(3, 500, 5.0).iter().enumerate() {
            let j = &s.job;
            j.validate().unwrap();
            assert_eq!(j.job_id.name(), format!("job-{}", i + 1));
            let (_, _, lo, hi) = *PROFILES
                .iter()
                .find(|p| p.0 == j.gpu_count && p.1 == j.min_vram_gb)
                .expect("profile exists");
            let rt = j.runtime_on(l40).unwrap();
            assert!(lo <= rt && rt <= hi);
            assert_eq!(j.runtime_on(a100).unwrap(), rt * A100_SPEEDUP);
            assert_eq!(j.runtime_by_gpu.len(), 2);
        }
    }

    #[test]
    fn interarrival_mean_and_profile_frequencies_match_the_distribution() {
        let rate = 4.0;
        let n = 30_000;
        let w = poisson_workload(11, n, rate);
        let mean = w.last().unwrap().at / n as f64;
        assert!((mean - 1.0 / rate).abs() < 0.01, "mean interarrival {mean}");
        // exponential: P(gap > 1/rate) = 1/e
        let mut prev = 0.0;
        let long = w
            .iter()
            .filter(|s| {
                let gap = s.at - prev;
                prev = s.at;
                gap > 1.0 / rate
            })
            .count() as f64
            / n as f64;
        assert!((long - (-1.0f64).exp()).abs() < 0.015, "tail {long}");
        for (count, vram, lo, hi) in PROFILES {
            let sel: Vec<_> = w.iter().filter(|s| s.job.gpu_count == count && s.job.min_vram_gb == vram).collect();
            let freq = sel.len() as f64 / n as f64;
            let share = if (count, vram as u32) == (1, 24) || (count, vram as u32) == (1, 64) || (count, vram as u32) == (2, 48) {
                1.0 / 3.0
            } else {
                unreachable!()
            };
            assert!((freq - share).abs() < 0.015, "profile {count}/{vram}: {freq}");
            let m = sel.iter().map(|s| s.job.runtime_on(GpuType::new("L40")).unwrap()).sum::<f64>() / sel.len() as f64;
            assert!((m - (lo + hi) / 2.0).abs() < 0.1, "runtime mean {m}");
        }
    }

    #[test]
    fn heterogeneous_keeps_arrivals_and_draws_speedups_from_the_set() {
        let base = poisson_workload(5, 3000, 2.0);
        let het = heterogeneous_workload(5, 3000, 2.0);
        assert!(same(&heterogeneous_workload(5, 3000, 2.0), &het));
        let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
        let mut counts = [0usize; 3];
        for (b, h) in base.iter().zip(&het) {
            assert_eq!(b.at, h.at);
            assert_eq!((b.job.job_id, b.job.gpu_count, b.job.min_vram_gb), (h.job.job_id, h.job.gpu_count, h.job.min_vram_gb));
            h.job.validate().unwrap();
            let l = h.job.runtime_on(l40).unwrap();
            assert_eq!(l, b.job.runtime_on(l40).unwrap());
            let ratio = h.job.runtime_on(a100).unwrap() / l;
            let i = [0.35, 0.6, 0.9].iter().position(|s| (ratio - s).abs() < 1e-9).expect("speedup in set");
            counts[i] += 1;
        }
        for c in counts {
            assert!((c as f64 / 3000.0 - 1.0 / 3.0).abs() < 0.04, "{counts:?}");
        }
    }
}
