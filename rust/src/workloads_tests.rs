//! Ports of `tests/test_workloads.py`. The legacy-recorded stream test is
//! not portable (Python `random`); its distributional content is asserted
//! statistically instead.

use super::*;

fn same(a: &[Submission], b: &[Submission]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.at == y.at && *x.job == *y.job)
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
