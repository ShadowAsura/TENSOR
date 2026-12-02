//! Forward jobs to the next scheduler around a ring
//! (mirrors `torchsched/forwarding/ring.py`).

use crate::interfaces::{ForwardingPolicy, NodeSet};
use crate::types::ids::NodeId;
use crate::topology::ring_order;
use crate::types::Job;
use crate::util::{FxMap, Rng};

/// Send a job to the next live node on the ring, wrapping around.
///
/// By default the ring is [`ring_order`] over the live members, so the ring
/// closes around dead and departed nodes and takes in new ones. Built with
/// `StableRing` and the same seed, the next node is always a neighbor. With
/// an explicit `order` (the legacy layout, with static membership) the ring
/// is that fixed order instead.
///
/// A lap ends when the next node has already tried the job on this lap, or
/// is not a neighbor. With `hold > 0`, a node keeps a job that fits nowhere
/// for about `hold` seconds before passing it on; `jitter` spreads the hold
/// uniformly over `hold * (1 +- jitter)`.
pub struct RingForwarding {
    seed: u64,
    hold: f64,
    jitter: f64,
    rng: Rng,
    successor: Option<FxMap<NodeId, NodeId>>,
}

impl RingForwarding {
    /// `order`: `Some(fixed ring)` or `None` for the dynamic hash ring over
    /// the live set (with `seed`). Errors if `hold < 0`, `jitter` is outside
    /// `[0, 1]`, or `order` repeats a node.
    pub fn new(order: Option<&[NodeId]>, seed: u64, hold: f64, jitter: f64) -> Result<RingForwarding, String> {
        if hold < 0.0 {
            return Err("hold must be nonnegative".into());
        }
        if !(0.0..=1.0).contains(&jitter) {
            return Err("jitter must be between 0 and 1".into());
        }
        let successor = match order {
            None => None,
            Some(order) => {
                let mut map: FxMap<NodeId, NodeId> = FxMap::default();
                for (i, &n) in order.iter().enumerate() {
                    map.insert(n, order[(i + 1) % order.len()]);
                }
                if map.len() != order.len() {
                    return Err("ring order must not repeat nodes".into());
                }
                Some(map)
            }
        };
        Ok(RingForwarding { seed, hold, jitter, rng: Rng::seeded(seed, &[], "ring-hold"), successor })
    }

    /// The dynamic ring over live members (no hold).
    pub fn dynamic(seed: u64) -> RingForwarding {
        RingForwarding::new(None, seed, 0.0, 0.0).unwrap()
    }

    /// A fixed ring in the given order (no hold).
    pub fn fixed(order: &[NodeId]) -> Result<RingForwarding, String> {
        RingForwarding::new(Some(order), 0, 0.0, 0.0)
    }
}

impl ForwardingPolicy for RingForwarding {
    fn name(&self) -> &'static str {
        "ring"
    }

    fn hold(&mut self, _job: &Job) -> f64 {
        if self.jitter == 0.0 {
            return self.hold;
        }
        self.hold * (1.0 + self.jitter * (2.0 * self.rng.f64() - 1.0))
    }

    fn next_hop(
        &mut self,
        _job: &Job,
        visited: &[NodeId],
        neighbors: &NodeSet,
        live: &NodeSet,
        _links: &NodeSet,
    ) -> Option<NodeId> {
        let here = *visited.last()?;
        let successor = match &self.successor {
            Some(map) => map.get(&here).copied(),
            None => {
                let order = ring_order(live.iter().copied().chain(std::iter::once(here)), self.seed);
                let at = order.iter().position(|&n| n == here).unwrap();
                Some(order[(at + 1) % order.len()])
            }
        }?;
        if visited.contains(&successor) || !neighbors.contains(&successor) {
            return None;
        }
        Some(successor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interfaces::TopologyPolicy;
    use crate::types::ids::{GpuType, JobId};
    use crate::topology::StableRing;
    use crate::util::ord_set;

    fn set(v: &[NodeId]) -> NodeSet {
        let mut s = ord_set();
        s.extend(v.iter().copied());
        s
    }
    fn job() -> Job {
        Job { job_id: JobId::new("j"), gpu_count: 1, min_vram_gb: 1.0, runtime_by_gpu: vec![(GpuType::new("A100"), 1.0)] }
    }
    fn ids(n: usize) -> Vec<NodeId> {
        (0..n).map(|i| NodeId::new(&format!("n{i}"))).collect()
    }
    fn without(live: &NodeSet, x: NodeId) -> NodeSet {
        live.iter().copied().filter(|&n| n != x).collect()
    }

    #[test]
    fn fixed_ring_follows_the_ring_and_ends_laps() {
        let ring_ids = [NodeId::new("a"), NodeId::new("b"), NodeId::new("c")];
        let (a, b, c) = (ring_ids[0], ring_ids[1], ring_ids[2]);
        let mut ring = RingForwarding::fixed(&ring_ids).unwrap();
        let everyone = set(&ring_ids);
        let none = ord_set();
        assert_eq!(ring.next_hop(&job(), &[a], &without(&everyone, a), &everyone, &none), Some(b));
        assert_eq!(ring.next_hop(&job(), &[b, c], &without(&everyone, c), &everyone, &none), Some(a));
        // The successor has already tried the job: the lap ends.
        assert_eq!(ring.next_hop(&job(), &[a, b, c], &without(&everyone, c), &everyone, &none), None);
        // Successor is not a neighbor.
        assert_eq!(ring.next_hop(&job(), &[a], &set(&[c]), &everyone, &none), None);
        // A node outside the ring has no successor.
        assert_eq!(ring.next_hop(&job(), &[NodeId::new("zz")], &everyone, &everyone, &none), None);
        assert!(RingForwarding::fixed(&[a, a]).is_err());
    }

    #[test]
    fn hold_is_validated_and_jitter_stays_in_range() {
        assert!(RingForwarding::new(None, 0, -1.0, 0.0).is_err());
        assert!(RingForwarding::new(None, 0, 1.0, 1.5).is_err());
        let mut fixed = RingForwarding::new(None, 0, 0.2, 0.0).unwrap();
        assert_eq!(fixed.hold(&job()), 0.2);
        let mut jittered = RingForwarding::new(None, 3, 0.2, 0.5).unwrap();
        let holds: Vec<f64> = (0..200).map(|_| jittered.hold(&job())).collect();
        assert!(holds.iter().all(|h| (0.1..=0.3).contains(h)));
        let mut distinct = holds.iter().map(|h| h.to_bits()).collect::<Vec<_>>();
        distinct.sort();
        distinct.dedup();
        assert!(distinct.len() > 100);
        let mut again = RingForwarding::new(None, 3, 0.2, 0.5).unwrap();
        let again: Vec<f64> = (0..200).map(|_| again.hold(&job())).collect();
        assert_eq!(again, holds);
    }

    #[test]
    fn dynamic_ring_follows_live_members_and_matches_stable_ring() {
        let all = ids(12);
        for seed in 0..5u64 {
            let mut forwarding = RingForwarding::dynamic(seed);
            let policy = StableRing::new(1, seed).unwrap();
            let lives = [set(&all), set(&all[..5]), without(&set(&all), all[seed as usize])];
            for live in &lives {
                let order = ring_order(live.iter().copied(), seed);
                for (at, &node) in order.iter().enumerate() {
                    let successor = order[(at + 1) % order.len()];
                    let neighbors = policy.neighbors(node, live);
                    assert_eq!(
                        forwarding.next_hop(&job(), &[node], &neighbors, live, &ord_set()),
                        Some(successor)
                    );
                }
            }
            let order = ring_order(all.iter().copied(), seed);
            let live = set(&all);
            let neighbors = policy.neighbors(order[1], &live);
            assert_eq!(forwarding.next_hop(&job(), &[order[2], order[1]], &neighbors, &live, &ord_set()), None);
        }
    }

    #[test]
    fn dynamic_ring_skips_a_dead_successor() {
        let all = ids(12);
        let mut forwarding = RingForwarding::dynamic(0);
        let order = ring_order(all.iter().copied(), 0);
        let everyone = set(&all);
        let live = without(&everyone, order[1]);
        let none = ord_set();
        assert_eq!(forwarding.next_hop(&job(), &[order[0]], &everyone, &live, &none), Some(order[2]));
        assert_eq!(forwarding.next_hop(&job(), &[order[0]], &everyone, &everyone, &none), Some(order[1]));
        let x = NodeId::new("x");
        assert_eq!(forwarding.next_hop(&job(), &[x], &ord_set(), &set(&[x]), &none), None);
    }
}
