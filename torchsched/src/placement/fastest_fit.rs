//! Backfilling placement on the fastest GPU with room.

use std::sync::Arc;

use crate::interfaces::PlacementPolicy;
use crate::placement::first_fit::{total_free, Requirements};
use crate::types::ids::NodeId;
use crate::types::{Assignment, Job, Status};
use crate::util::{FxMap, FxSet};

/// Backfilling placement that knows GPU speeds: each job in queue order takes,
/// among the groups with room, the one that runs it fastest (the first such in
/// candidate order). It never holds a job back for a faster GPU to free up.
pub struct FastestFit;

impl PlacementPolicy for FastestFit {
    fn name(&self) -> &'static str {
        "fastest-fit"
    }

    fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], _now: f64) -> Vec<Assignment> {
        let mut free: FxMap<NodeId, Vec<u32>> =
            candidates.iter().map(|s| (s.node_id(), s.free_gpus.clone())).collect();
        let mut unplaceable: FxSet<Requirements> = FxSet::default();
        let mut assignments = Vec::new();
        let mut left = total_free(candidates);
        for job in pending {
            if left == 0 {
                break;
            }
            if unplaceable.contains(&Requirements(job)) {
                continue;
            }
            // (runtime, GPUs taken, where)
            let mut best: Option<(f64, u32, Assignment)> = None;
            for status in candidates {
                let room = &free[&status.node_id()];
                for (index, group) in status.spec.gpus.iter().enumerate() {
                    let need = job.gpus_on(group.gpu_type);
                    if room[index] < need || !job.can_use(group) {
                        continue;
                    }
                    let Some(runtime) = job.runtime_on(group.gpu_type) else { continue };
                    if best.as_ref().is_none_or(|(fastest, ..)| runtime < *fastest) {
                        let a = Assignment { job_id: job.job_id, node_id: status.node_id(), group: index };
                        best = Some((runtime, need, a));
                    }
                }
            }
            match best {
                Some((_, need, a)) => {
                    free.get_mut(&a.node_id).unwrap()[a.group] -= need;
                    assignments.push(a);
                    left -= need as u64;
                }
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
    use crate::types::ids::GpuType;
    use crate::types::{GpuGroup, NodeSpec};

    fn node(name: &str, gpu: &str) -> Arc<Status> {
        let spec = NodeSpec::new(NodeId::new(name), vec![GpuGroup::new(GpuType::new(gpu), 1, 48.0).unwrap()]);
        Arc::new(Status { spec, free_gpus: vec![1], incarnation: 1, version: 1, observed_at: 0.0 })
    }

    #[test]
    fn takes_the_fastest_group_with_room_and_then_the_next() {
        let job = |id: &str| {
            let runtimes = vec![(GpuType::new("T4"), 9.0), (GpuType::new("H100"), 1.0)];
            Arc::new(Job::checked(crate::types::ids::JobId::new(id), 1, 16.0, runtimes).unwrap())
        };
        let candidates = [node("slow-1", "T4"), node("fast", "H100"), node("slow-2", "T4")];
        let plan = FastestFit.plan(&[job("a"), job("b"), job("c"), job("d")], &candidates, 0.0);
        let nodes: Vec<&str> = plan.iter().map(|a| a.node_id.name()).collect();
        assert_eq!(nodes, ["fast", "slow-1", "slow-2"]);
    }
}
