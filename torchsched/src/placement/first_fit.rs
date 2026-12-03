//! First-fit placement, with or without backfilling.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::interfaces::PlacementPolicy;
use crate::types::ids::{GpuType, NodeId};
use crate::types::{Assignment, Job, Status};
use crate::util::{hash_combine, FxMap, FxSet};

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

    fn first_fit(job: &Job, candidates: &[Arc<Status>], free: &FxMap<NodeId, Vec<u32>>) -> Option<(Assignment, u32)> {
        for status in candidates {
            let room = &free[&status.node_id()];
            for (index, group) in status.spec.gpus.iter().enumerate() {
                // the cheap capacity check first: most groups are full
                let need = job.gpus_on(group.gpu_type);
                if room[index] >= need && job.can_use(group) {
                    return Some((Assignment { job_id: job.job_id, node_id: status.node_id(), group: index }, need));
                }
            }
        }
        None
    }
}

/// A job as far as where it can go: its GPU count, VRAM floor, and the types
/// it runs on with the GPUs it takes on each. Two jobs with equal
/// `Requirements` fit the same groups. Borrows the job, so a policy can key
/// every queued job without allocating.
#[derive(Clone, Copy)]
pub(super) struct Requirements<'a>(pub(super) &'a Job);

impl Requirements<'_> {
    fn types(&self) -> impl Iterator<Item = (GpuType, u32)> + '_ {
        self.0.runtime_by_gpu.iter().map(|(t, _)| (*t, self.0.gpus_on(*t)))
    }
}

impl PartialEq for Requirements<'_> {
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = (self.0, other.0);
        a.gpu_count == b.gpu_count
            && a.min_vram_gb.to_bits() == b.min_vram_gb.to_bits()
            && a.runtime_by_gpu.len() == b.runtime_by_gpu.len()
            && self.types().all(|(t, n)| b.runtime_on(t).is_some() && b.gpus_on(t) == n)
    }
}

impl Eq for Requirements<'_> {}

impl Hash for Requirements<'_> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.gpu_count.hash(state);
        self.0.min_vram_gb.to_bits().hash(state);
        // a sum, so the order the types are listed in does not matter
        let types = self.types().map(|(t, n)| hash_combine(t.0 as u64, n as u64));
        types.fold(0u64, u64::wrapping_add).hash(state);
    }
}

/// Free GPUs across all candidates. Every job takes at least one, so once a
/// plan has used them all up no later job can be placed.
pub(super) fn total_free(candidates: &[Arc<Status>]) -> u64 {
    candidates.iter().flat_map(|s| s.free_gpus.iter()).map(|&free| free as u64).sum()
}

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
        let mut unplaceable: FxSet<Requirements> = FxSet::default();
        let mut assignments = Vec::new();
        let mut left = total_free(candidates);
        for job in pending {
            if left == 0 {
                break;
            }
            if self.backfill && unplaceable.contains(&Requirements(job)) {
                continue;
            }
            let placed = Self::first_fit(job, candidates, &free);
            match placed {
                Some((a, need)) => {
                    free.get_mut(&a.node_id).unwrap()[a.group] -= need;
                    assignments.push(a);
                    left -= need as u64;
                }
                None if !self.backfill => break,
                None => {
                    unplaceable.insert(Requirements(job));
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
            runtime_by_gpu: rt.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(), gpus_by_type: Vec::new(),
        })
    }

    fn names(plan: &[Assignment]) -> Vec<(&'static str, &'static str, usize)> {
        plan.iter().map(|a| (a.job_id.name(), a.node_id.name(), a.group)).collect()
    }

    #[test]
    fn requirements_ignore_names_runtimes_and_type_order() {
        let base = job("a", 2, 40.0, &[("A", 1.0), ("B", 2.0)]);
        let same = job("b", 2, 40.0, &[("B", 9.0), ("A", 9.0)]);
        let mut seen: FxSet<Requirements> = FxSet::default();
        seen.insert(Requirements(&base));
        assert!(seen.contains(&Requirements(&same)));
        let mut split = (*base).clone();
        split.gpus_by_type = vec![(GpuType::new("B"), 4)];
        for other in [
            job("c", 1, 40.0, &[("A", 1.0), ("B", 2.0)]),
            job("d", 2, 80.0, &[("A", 1.0), ("B", 2.0)]),
            job("e", 2, 40.0, &[("A", 1.0)]),
            job("f", 2, 40.0, &[("A", 1.0), ("C", 2.0)]),
            Arc::new(split),
        ] {
            assert!(!seen.contains(&Requirements(&other)), "{other:?}");
        }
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
