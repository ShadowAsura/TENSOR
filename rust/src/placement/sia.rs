//! Sia-inspired joint placement for fixed-size simulated jobs
//! (mirrors `torchsched/placement/sia.py`).
//!
//! Deviation: Python solves the 0/1 program with HiGHS (`scipy.optimize.milp`,
//! node limit 10,000). Here it is solved with `good_lp`'s pure-Rust `microlp`
//! backend, which has no node limit. Objective and constraints are identical;
//! when several optima tie, the chosen one may differ from HiGHS's.

use std::sync::Arc;

use good_lp::{constraint, default_solver, variable, Expression, ProblemVariables, Solution, SolverModel, Variable};

use crate::interfaces::PlacementPolicy;
use crate::placement::first_fit::FirstFit;
use crate::types::{Assignment, Job, Status};

/// Optimize normalized inverse-runtime utility over the current view.
///
/// Maximizes `sum(2 - 1/sqrt(utility))` over binary (job, node, group)
/// choices, where `utility = gpu_count * max_runtime / runtime_on_group`,
/// with each job placed at most once and each group's free GPUs respected.
/// Only places waiting jobs. Falls back to first-fit backfill if a utility is
/// non-finite or non-positive, or if the solver fails or returns an invalid
/// solution. Construct with `SiaPlacement::new()`.
pub struct SiaPlacement;

impl SiaPlacement {
    pub fn new() -> SiaPlacement {
        SiaPlacement
    }
}

impl Default for SiaPlacement {
    fn default() -> Self {
        SiaPlacement
    }
}

impl PlacementPolicy for SiaPlacement {
    fn name(&self) -> &'static str {
        "sia"
    }

    fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], now: f64) -> Vec<Assignment> {
        match solve(pending, candidates) {
            Solved::Fallback => FirstFit::new(true).plan(pending, candidates, now),
            Solved::Plan(p) => p,
        }
    }
}

enum Solved {
    Plan(Vec<Assignment>),
    Fallback,
}

fn solve(pending: &[Arc<Job>], candidates: &[Arc<Status>]) -> Solved {
    // (job, candidate, group)
    let mut options: Vec<(usize, usize, usize)> = Vec::new();
    let mut scores: Vec<f64> = Vec::new();
    let mut group_rows: Vec<Vec<usize>> = Vec::new();
    let mut n_rows = 0;
    for status in candidates {
        let rows: Vec<usize> = (0..status.spec.gpus.len()).map(|_| { n_rows += 1; n_rows - 1 }).collect();
        group_rows.push(rows);
    }
    for (ji, job) in pending.iter().enumerate() {
        let reference = job.runtime_by_gpu.iter().map(|(_, r)| *r).fold(f64::NEG_INFINITY, f64::max);
        for (ci, status) in candidates.iter().enumerate() {
            for gi in status.fitting_groups(job) {
                let group = &status.spec.gpus[gi];
                let utility = job.gpu_count as f64 * (reference / job.runtime_on(group.gpu_type).unwrap());
                if !utility.is_finite() || utility <= 0.0 {
                    return Solved::Fallback;
                }
                options.push((ji, ci, gi));
                scores.push(2.0 - 1.0 / utility.sqrt());
            }
        }
    }
    if options.is_empty() {
        return Solved::Plan(Vec::new());
    }

    let mut vars = ProblemVariables::new();
    let xs: Vec<Variable> = options.iter().map(|_| vars.add(variable().binary())).collect();
    let objective: Expression = xs.iter().zip(&scores).map(|(x, s)| *s * *x).sum();
    let mut job_terms: Vec<Expression> = (0..pending.len()).map(|_| Expression::from(0.0)).collect();
    let mut group_terms: Vec<Expression> = (0..n_rows).map(|_| Expression::from(0.0)).collect();
    let mut group_used = vec![false; n_rows];
    let mut job_used = vec![false; pending.len()];
    for (x, &(ji, ci, gi)) in xs.iter().zip(&options) {
        job_terms[ji] += *x;
        job_used[ji] = true;
        let row = group_rows[ci][gi];
        group_terms[row] += pending[ji].gpu_count as f64 * *x;
        group_used[row] = true;
    }
    let mut model = vars.maximise(objective).using(default_solver);
    for (ji, expr) in job_terms.into_iter().enumerate() {
        if job_used[ji] {
            model = model.with(constraint!(expr <= 1.0));
        }
    }
    let mut capacities = Vec::with_capacity(n_rows);
    for (ci, status) in candidates.iter().enumerate() {
        for gi in 0..status.spec.gpus.len() {
            capacities.push((group_rows[ci][gi], status.free_gpus[gi] as f64));
        }
    }
    let mut group_terms: Vec<Option<Expression>> = group_terms.into_iter().map(Some).collect();
    for (row, cap) in capacities {
        if group_used[row] {
            model = model.with(constraint!(group_terms[row].take().unwrap() <= cap));
        }
    }
    let Ok(solution) = model.solve() else { return Solved::Fallback };

    let mut selected = Vec::with_capacity(options.len());
    for x in &xs {
        let v = solution.value(*x);
        if !v.is_finite() || v < -1e-6 || v > 1.0 + 1e-6 || (v - v.round()).abs() > 1e-6 {
            return Solved::Fallback;
        }
        selected.push(v.round() as i64 != 0);
    }
    // Re-check feasibility independently of the solver.
    let mut job_load = vec![0.0f64; pending.len()];
    let mut group_load = vec![0.0f64; n_rows];
    for (&on, &(ji, ci, gi)) in selected.iter().zip(&options) {
        if on {
            job_load[ji] += 1.0;
            group_load[group_rows[ci][gi]] += pending[ji].gpu_count as f64;
        }
    }
    if job_load.iter().any(|&l| l > 1.0 + 1e-6) {
        return Solved::Fallback;
    }
    for (ci, status) in candidates.iter().enumerate() {
        for gi in 0..status.spec.gpus.len() {
            if group_load[group_rows[ci][gi]] > status.free_gpus[gi] as f64 + 1e-6 {
                return Solved::Fallback;
            }
        }
    }
    Solved::Plan(
        selected
            .iter()
            .zip(&options)
            .filter(|(on, _)| **on)
            .map(|(_, &(j, c, g))| Assignment {
                job_id: pending[j].job_id,
                node_id: candidates[c].node_id(),
                group: g,
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ids::{GpuType, JobId, NodeId};
    use crate::types::{GpuGroup, NodeSpec};

    fn status(node: &str, groups: &[(&str, u32, f64)], free: Option<Vec<u32>>) -> Arc<Status> {
        let gpus: Vec<GpuGroup> =
            groups.iter().map(|(t, c, v)| GpuGroup { gpu_type: GpuType::new(t), count: *c, vram_gb: *v }).collect();
        let free = free.unwrap_or_else(|| gpus.iter().map(|g| g.count).collect());
        Arc::new(Status {
            spec: NodeSpec::new(NodeId::new(node), gpus),
            free_gpus: free,
            incarnation: 1,
            version: 0,
            observed_at: 0.0,
        })
    }

    fn job(id: &str, n: u32, vram: f64, rt: &[(&str, f64)]) -> Arc<Job> {
        Arc::new(Job {
            job_id: JobId::new(id),
            gpu_count: n,
            min_vram_gb: vram,
            runtime_by_gpu: rt.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(),
        })
    }

    fn a(job: &str, node: &str, group: usize) -> Assignment {
        Assignment { job_id: JobId::new(job), node_id: NodeId::new(node), group }
    }

    #[test]
    fn joint_matching_uses_job_specific_speedups() {
        let mut candidates = vec![status("a", &[("A", 1, 40.0)], None), status("b", &[("B", 1, 40.0)], None)];
        let jobs = vec![job("weak", 1, 0.0, &[("A", 10.0), ("B", 9.0)]), job("strong", 1, 0.0, &[("A", 10.0), ("B", 2.0)])];
        // Candidate order makes first fit waste B on the weak job.
        candidates.reverse();
        let plan = SiaPlacement::new().plan(&jobs, &candidates, 0.0);
        assert_eq!(plan, vec![a("weak", "a", 0), a("strong", "b", 0)]);
        assert_ne!(FirstFit::new(false).plan(&jobs, &candidates, 0.0), plan);
        assert_eq!(SiaPlacement::new().plan(&jobs, &candidates, 0.0), plan);
    }

    #[test]
    fn capacity_compatibility_mixed_groups_and_empty_inputs() {
        let candidates = vec![status("n", &[("A", 2, 24.0), ("B", 2, 80.0)], Some(vec![1, 2]))];
        let jobs = vec![
            job("large", 2, 60.0, &[("B", 5.0)]),
            job("small", 1, 20.0, &[("A", 5.0)]),
            job("incompatible", 1, 90.0, &[("B", 1.0)]),
        ];
        let mut s = SiaPlacement::new();
        assert_eq!(s.plan(&jobs, &candidates, 0.0), vec![a("large", "n", 1), a("small", "n", 0)]);
        assert!(s.plan(&[], &candidates, 0.0).is_empty());
        assert!(s.plan(&jobs, &[], 0.0).is_empty());
        let full = vec![status("n", &[("A", 2, 24.0)], Some(vec![0]))];
        assert!(s.plan(&jobs, &full, 0.0).is_empty());
        assert_eq!(s.name(), "sia");
    }

    #[test]
    fn never_overbooks_and_places_each_job_once() {
        let candidates = vec![status("n", &[("A", 1, 40.0)], None)];
        let jobs = vec![job("one", 1, 0.0, &[("A", 1.0)]), job("two", 1, 0.0, &[("A", 1.0)])];
        assert_eq!(SiaPlacement::new().plan(&jobs, &candidates, 0.0).len(), 1);
    }

    #[test]
    fn nonpositive_utility_falls_back_to_first_fit() {
        let candidates = vec![status("n", &[("A", 1, 40.0)], None)];
        let jobs = vec![job("one", 1, 0.0, &[("A", 0.0)]), job("two", 1, 0.0, &[("A", 1.0)])];
        // reference = 1, runtime 0 -> infinite utility -> fallback (first fit backfill)
        assert_eq!(SiaPlacement::new().plan(&jobs, &candidates, 0.0), vec![a("one", "n", 0)]);
    }

    // ---- property and differential tests (the Python solver mocks are not portable) ----

    fn objective(jobs: &[Arc<Job>], candidates: &[Arc<Status>], plan: &[Assignment]) -> f64 {
        plan.iter()
            .map(|a| {
                let job = jobs.iter().find(|j| j.job_id == a.job_id).unwrap();
                let status = candidates.iter().find(|c| c.node_id() == a.node_id).unwrap();
                let group = &status.spec.gpus[a.group];
                let reference = job.runtime_by_gpu.iter().map(|(_, r)| *r).fold(f64::NEG_INFINITY, f64::max);
                let utility = job.gpu_count as f64 * reference / job.runtime_on(group.gpu_type).unwrap();
                2.0 - 1.0 / utility.sqrt()
            })
            .sum()
    }

    /// Check a plan is legal: each job once, only fitting groups, never over free GPUs.
    fn assert_valid(jobs: &[Arc<Job>], candidates: &[Arc<Status>], plan: &[Assignment]) {
        let mut used: std::collections::BTreeMap<(&str, usize), u32> = Default::default();
        let mut seen = std::collections::BTreeSet::new();
        for a in plan {
            assert!(seen.insert(a.job_id.name()), "job placed twice");
            let job = jobs.iter().find(|j| j.job_id == a.job_id).unwrap();
            let status = candidates.iter().find(|c| c.node_id() == a.node_id).unwrap();
            assert!(status.fitting_groups(job).any(|g| g == a.group), "does not fit");
            *used.entry((a.node_id.name(), a.group)).or_default() += job.gpu_count;
        }
        for c in candidates {
            for (g, free) in c.free_gpus.iter().enumerate() {
                assert!(used.get(&(c.node_id().name(), g)).copied().unwrap_or(0) <= *free, "overbooked");
            }
        }
    }

    /// Best objective over every assignment of jobs to (candidate, group) or nothing.
    fn brute_force(jobs: &[Arc<Job>], candidates: &[Arc<Status>]) -> f64 {
        fn rec(
            i: usize,
            jobs: &[Arc<Job>],
            cands: &[Arc<Status>],
            free: &mut Vec<Vec<i64>>,
            score: f64,
            best: &mut f64,
        ) {
            if i == jobs.len() {
                *best = best.max(score);
                return;
            }
            rec(i + 1, jobs, cands, free, score, best);
            let job = &jobs[i];
            let reference = job.runtime_by_gpu.iter().map(|(_, r)| *r).fold(f64::NEG_INFINITY, f64::max);
            for (ci, c) in cands.iter().enumerate() {
                for gi in c.fitting_groups(job) {
                    if free[ci][gi] >= job.gpu_count as i64 {
                        let u = job.gpu_count as f64 * reference / job.runtime_on(c.spec.gpus[gi].gpu_type).unwrap();
                        free[ci][gi] -= job.gpu_count as i64;
                        rec(i + 1, jobs, cands, free, score + 2.0 - 1.0 / u.sqrt(), best);
                        free[ci][gi] += job.gpu_count as i64;
                    }
                }
            }
        }
        let mut free: Vec<Vec<i64>> = candidates.iter().map(|c| c.free_gpus.iter().map(|f| *f as i64).collect()).collect();
        let mut best = 0.0;
        rec(0, jobs, candidates, &mut free, 0.0, &mut best);
        best
    }

    #[test]
    fn prefers_the_faster_gpu_type_when_it_can() {
        let candidates = vec![status("slow", &[("L40", 1, 48.0)], None), status("fast", &[("A100", 1, 80.0)], None)];
        let jobs = vec![job("j", 1, 0.0, &[("L40", 8.0), ("A100", 6.0)])];
        assert_eq!(SiaPlacement::new().plan(&jobs, &candidates, 0.0), vec![a("j", "fast", 0)]);
        // With the fast group full, it falls back to the slow one rather than waiting.
        let full = vec![status("slow", &[("L40", 1, 48.0)], None), status("fast", &[("A100", 1, 80.0)], Some(vec![0]))];
        assert_eq!(SiaPlacement::new().plan(&jobs, &full, 0.0), vec![a("j", "slow", 0)]);
    }

    #[test]
    fn random_instances_are_valid_deterministic_and_optimal() {
        use crate::util::Rng;
        let mut rng = Rng::new(12345);
        let mut mismatches = Vec::new();
        for case in 0..400 {
            let n_nodes = 1 + rng.below(3);
            let candidates: Vec<Arc<Status>> = (0..n_nodes)
                .map(|i| {
                    let mut groups: Vec<(&str, u32, f64)> = Vec::new();
                    if rng.below(3) != 0 {
                        groups.push(("L40", 1 + rng.below(3) as u32, 48.0));
                    }
                    if groups.is_empty() || rng.below(2) == 0 {
                        groups.push(("A100", 1 + rng.below(3) as u32, 80.0));
                    }
                    let free = groups.iter().map(|g| rng.below(g.1 as usize + 1) as u32).collect();
                    status(&format!("n{i}"), &groups, Some(free))
                })
                .collect();
            let n_jobs = 1 + rng.below(6);
            let jobs: Vec<Arc<Job>> = (0..n_jobs)
                .map(|i| {
                    let l40 = rng.uniform(1.0, 20.0);
                    let speed = rng.uniform(0.2, 1.0);
                    let vram = if rng.below(3) == 0 { 60.0 } else { 20.0 };
                    job(&format!("j{i}"), 1 + rng.below(2) as u32, vram, &[("L40", l40), ("A100", l40 * speed)])
                })
                .collect();
            let plan = SiaPlacement::new().plan(&jobs, &candidates, 0.0);
            assert_valid(&jobs, &candidates, &plan);
            assert_eq!(plan, SiaPlacement::new().plan(&jobs, &candidates, 0.0), "nondeterministic");
            let (got, best) = (objective(&jobs, &candidates, &plan), brute_force(&jobs, &candidates));
            if got < best - 1e-6 {
                mismatches.push((case, got, best));
            }
        }
        assert!(mismatches.is_empty(), "Sia is suboptimal on {} instances: {:?}", mismatches.len(), mismatches);
    }
}
