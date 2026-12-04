//! Backfilling placement on a node picked at random, adapted from OpenTela's
//! default request routing.

use std::sync::Arc;

use crate::interfaces::PlacementPolicy;
use crate::placement::first_fit::{total_free, Requirements};
use crate::types::ids::NodeId;
use crate::types::{Assignment, Job, Status};
use crate::util::{FxMap, FxSet, Rng};

/// Backfilling placement that picks uniformly among the nodes in view with
/// room for the job, then takes the first fitting group on that node.
///
/// Nodes are equally likely however many GPUs they have free, and GPU speed is
/// ignored. OpenTela instead picks among the nodes serving the requested model
/// and lets requests queue there; here free capacity decides who is eligible.
pub struct RandomFit {
    rng: Rng,
}

impl RandomFit {
    /// Give each scheduler its own stream, or schedulers with similar views
    /// make the same picks.
    pub fn new(rng: Rng) -> RandomFit {
        RandomFit { rng }
    }
}

impl PlacementPolicy for RandomFit {
    fn name(&self) -> &'static str {
        "random-fit"
    }

    fn plan(&mut self, pending: &[Arc<Job>], candidates: &[Arc<Status>], _now: f64) -> Vec<Assignment> {
        let mut free: FxMap<NodeId, Vec<u32>> =
            candidates.iter().map(|s| (s.node_id(), s.free_gpus.clone())).collect();
        let mut unplaceable: FxSet<Requirements> = FxSet::default();
        let mut assignments = Vec::new();
        // each eligible node once: (node, its first fitting group, GPUs taken)
        let mut eligible: Vec<(NodeId, usize, u32)> = Vec::new();
        let mut left = total_free(candidates);
        for job in pending {
            if left == 0 {
                break;
            }
            if unplaceable.contains(&Requirements(job)) {
                continue;
            }
            eligible.clear();
            for status in candidates {
                let room = &free[&status.node_id()];
                let fitting = status.spec.gpus.iter().enumerate().find_map(|(index, group)| {
                    let need = job.gpus_on(group.gpu_type);
                    (room[index] >= need && job.can_use(group)).then_some((status.node_id(), index, need))
                });
                eligible.extend(fitting);
            }
            if eligible.is_empty() {
                unplaceable.insert(Requirements(job));
                continue;
            }
            let (node_id, group, need) = *self.rng.choice(&eligible);
            free.get_mut(&node_id).unwrap()[group] -= need;
            left -= need as u64;
            assignments.push(Assignment { job_id: job.job_id, node_id, group });
        }
        assignments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ids::{GpuType, JobId};
    use crate::types::{GpuGroup, NodeSpec};

    fn node(name: &str, gpu: &str, count: u32) -> Arc<Status> {
        let spec = NodeSpec::new(NodeId::new(name), vec![GpuGroup::new(GpuType::new(gpu), count, 48.0).unwrap()]);
        Arc::new(Status { spec, free_gpus: vec![count], incarnation: 1, version: 1, observed_at: 0.0 })
    }

    fn job(id: &str) -> Arc<Job> {
        let runtimes = vec![(GpuType::new("A"), 1.0)];
        Arc::new(Job::checked(JobId::new(id), 1, 16.0, runtimes).unwrap())
    }

    #[test]
    fn picks_nodes_uniformly_whatever_they_have_free() {
        // "other" cannot run the job, and the large node counts only once
        let candidates = [node("one", "A", 1), node("other", "B", 8), node("eight", "A", 8)];
        let mut policy = RandomFit::new(Rng::new(1));
        let mut picks: FxMap<&str, u32> = FxMap::default();
        for _ in 0..2000 {
            let plan = policy.plan(&[job("a")], &candidates, 0.0);
            *picks.entry(plan[0].node_id.name()).or_default() += 1;
        }
        assert_eq!(picks.len(), 2);
        assert!((900..1100).contains(&picks["one"]), "{picks:?}");
    }

    #[test]
    fn never_overfills_a_view_and_repeats_with_the_same_stream() {
        let candidates = [node("x", "A", 2), node("y", "A", 1)];
        let jobs = [job("a"), job("b"), job("c"), job("d")];
        let plan = |seed| RandomFit::new(Rng::new(seed)).plan(&jobs, &candidates, 0.0);
        for seed in 0..50 {
            let placed = plan(seed);
            assert_eq!(placed.len(), 3);
            assert_eq!(placed.iter().filter(|a| a.node_id.name() == "x").count(), 2);
            assert_eq!(placed, plan(seed));
        }
    }
}
