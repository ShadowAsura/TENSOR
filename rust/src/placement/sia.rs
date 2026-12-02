//! Sia-inspired joint placement for fixed-size simulated jobs
//! (mirrors `torchsched/placement/sia.py`).
//!
//! Deviation: Python solves the 0/1 program with HiGHS (`scipy.optimize.milp`,
//! node limit 10,000). Here it is solved with `good_lp`'s pure-Rust `microlp`
//! backend, which has no node limit. Objective and constraints are identical;
//! when several optima tie, the chosen one may differ from HiGHS's.

use std::sync::Arc;

use good_lp::{constraint, default_solver, variable, Expression, ProblemVariables, Solution, SolverModel, Variable};

use crate::component::PlacementPolicy;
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
    use crate::ids::{GpuType, JobId, NodeId};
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
}
