//! First-fit placement, with or without backfilling
//! (mirrors `torchsched/placement/first_fit.py`).

use std::sync::Arc;

use crate::interfaces::PlacementPolicy;
use crate::types::ids::{GpuType, NodeId};
use crate::types::{Assignment, Job, Status};
use crate::util::{FxMap, FxSet};

/// Place jobs in queue order on the first GPU group with room.
///
/// Candidates are tried in the order given, and groups in node order. With
/// `backfill == false` this is strict FIFO: the first job that does not fit
/// blocks every job behind it. With `backfill == true`, later jobs that fit
/// are placed even when an earlier one does not.
pub struct FirstFit {
    pub backfill: bool,
}

impl FirstFit {
    /// `FirstFit::new(false)` is strict FIFO, `new(true)` backfills.
    pub fn new(backfill: bool) -> FirstFit {
        FirstFit { backfill }
    }

    fn first_fit(job: &Job, candidates: &[Arc<Status>], free: &FxMap<NodeId, Vec<u32>>) -> Option<Assignment> {
        let need = job.gpu_count;
        for status in candidates {
            let room = &free[&status.node_id()];
            for (index, group) in status.spec.gpus.iter().enumerate() {
                // the cheap capacity check first: most groups are full
                if room[index] >= need && job.can_use(group) {
                    return Some(Assignment { job_id: job.job_id, node_id: status.node_id(), group: index });
                }
            }
        }
        None
    }
}

type JobKey = (u32, u64, Vec<GpuType>);

impl PlacementPolicy for FirstFit {
    fn name(&self) -> &'static str {
        if self.backfill {
            "first-fit-backfill"
        } else {
            "first-fit"
        }
    }

    fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], _now: f64) -> Vec<Assignment> {
        let mut free: FxMap<NodeId, Vec<u32>> = FxMap::default();
        for s in candidates {
            free.insert(s.node_id(), s.free_gpus.clone());
        }
        // Free GPUs only shrink during a plan, so a job that fits nowhere
        // stops any later job with the same requirements from scanning too.
        let mut unplaceable: FxSet<JobKey> = FxSet::default();
        let mut assignments = Vec::new();
        for job in pending {
            let key = || -> JobKey {
                let mut types: Vec<GpuType> = job.runtime_by_gpu.iter().map(|(t, _)| *t).collect();
                types.sort();
                (job.gpu_count, job.min_vram_gb.to_bits(), types)
            };
            let placed = if self.backfill && unplaceable.contains(&key()) {
                None
            } else {
                Self::first_fit(job, candidates, &free)
            };
            match placed {
                Some(a) => {
                    free.get_mut(&a.node_id).unwrap()[a.group] -= job.gpu_count;
                    assignments.push(a);
                }
                None if !self.backfill => break,
                None => {
                    unplaceable.insert(key());
                }
            }
        }
        assignments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{GpuGroup, NodeSpec};

    pub fn status(node: &str, groups: &[(&str, u32, f64)], free: Option<Vec<u32>>) -> Arc<Status> {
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

    pub fn job(id: &str, n: u32, vram: f64, rt: &[(&str, f64)]) -> Arc<Job> {
        Arc::new(Job {
            job_id: crate::types::ids::JobId::new(id),
            gpu_count: n,
            min_vram_gb: vram,
            runtime_by_gpu: rt.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(),
        })
    }

    fn names(plan: &[Assignment]) -> Vec<(&'static str, &'static str, usize)> {
        plan.iter().map(|a| (a.job_id.name(), a.node_id.name(), a.group)).collect()
    }

    #[test]
    fn strict_blocks_and_backfill_skips() {
        let cands = vec![status("n", &[("A", 2, 40.0)], None)];
        let jobs = vec![job("big", 3, 0.0, &[("A", 1.0)]), job("s1", 1, 0.0, &[("A", 1.0)])];
        assert!(FirstFit::new(false).plan(&jobs, &cands, 0.0).is_empty());
        assert_eq!(names(&FirstFit::new(true).plan(&jobs, &cands, 0.0)), vec![("s1", "n", 0)]);
        assert_eq!(FirstFit::new(false).name(), "first-fit");
        assert_eq!(FirstFit::new(true).name(), "first-fit-backfill");
    }

    #[test]
    fn capacity_shrinks_and_groups_in_order() {
        let cands = vec![status("a", &[("A", 1, 40.0), ("B", 2, 80.0)], Some(vec![0, 2]))];
        let jobs = vec![
            job("j1", 1, 0.0, &[("A", 1.0), ("B", 1.0)]),
            job("j2", 1, 0.0, &[("A", 1.0), ("B", 1.0)]),
            job("j3", 1, 0.0, &[("A", 1.0), ("B", 1.0)]),
        ];
        let plan = FirstFit::new(true).plan(&jobs, &cands, 0.0);
        assert_eq!(names(&plan), vec![("j1", "a", 1), ("j2", "a", 1)]);
    }
}
