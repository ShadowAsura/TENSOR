//! Forward jobs from cell to cell.

use crate::interfaces::{ForwardingPolicy, NodeSet};
use crate::forwarding::ring::RingForwarding;
use crate::types::ids::NodeId;
use crate::topology::cell_of;
use crate::types::Job;
use crate::util::{FxMap, Rng};

/// How many nodes of its own cell a design tries a job on before sending it
/// to another cell, keyed by design name. Designs with a standing view of
/// their cell (gossip, periodic) leave at once; designs without one
/// (sampling, beehive) pass the job to a couple of neighbors first.
pub const DEFAULT_CELL_HOPS: [(&str, usize); 4] = [("gossip", 0), ("periodic", 0), ("sampling", 2), ("beehive", 2)];

/// Choose a contact in a cell the job has not been to on this lap.
///
/// A job's `visited` list says which nodes tried it, so the cells it has
/// been to are their cells. A node's `links` are its contacts in the cells
/// its own cell links to. A lap ends when every linked cell was visited.
pub struct CellCrossing {
    cells: usize,
    seed: u64,
    rng: Rng,
    cache: FxMap<NodeId, usize>,
}

impl CellCrossing {
    /// `cells` must be positive.
    pub fn new(cells: usize, seed: u64) -> CellCrossing {
        CellCrossing { cells, seed, rng: Rng::seeded(seed, &[], "cell-hop"), cache: FxMap::default() }
    }

    pub fn cell(&mut self, node_id: NodeId) -> usize {
        let (cells, seed) = (self.cells, self.seed);
        *self.cache.entry(node_id).or_insert_with(|| cell_of(node_id, cells, seed).expect("cells must be positive"))
    }

    /// How many times the job has moved within the current cell: the nodes at
    /// the end of `visited` that share the last node's cell, minus the one it
    /// entered the cell at.
    pub fn hops_in_cell(&mut self, visited: &[NodeId]) -> usize {
        let here = self.cell(*visited.last().expect("visited is never empty"));
        let mut count = 0;
        for &n in visited.iter().rev() {
            if self.cell(n) != here {
                break;
            }
            count += 1;
        }
        count - 1
    }

    pub fn next_hop(&mut self, visited: &[NodeId], links: &NodeSet) -> Option<NodeId> {
        // a job visits few cells, so a list beats a set
        let mut seen: Vec<usize> = Vec::new();
        for &n in visited {
            let cell = self.cell(n);
            if !seen.contains(&cell) {
                seen.push(cell);
            }
        }
        let mut choices: Vec<NodeId> = links.iter().copied().filter(|&n| !seen.contains(&self.cell(n))).collect();
        if choices.is_empty() {
            return None;
        }
        // A uniform pick in name order, without sorting the rest.
        let at = self.rng.below(choices.len());
        Some(*choices.select_nth_unstable_by(at, |a, b| a.name().cmp(b.name())).1)
    }
}

/// Try a job on a few nodes of its cell, then pass it to another cell.
///
/// Inside the cell the job is passed on by `within`, any forwarding policy
/// (for example [`RingForwarding`]), for at most `within_hops` hops (`None`:
/// as long as `within` has a node to offer). With no `within`, or
/// `within_hops == Some(0)`, a node that cannot place the job sends it
/// straight to another cell.
///
/// Leaving the cell means going to a random contact in a linked cell the job
/// has not visited. A lap ends when no unvisited cell is linked. `hold` and
/// `jitter` are as for [`RingForwarding`].
pub struct CellForwarding {
    pub within: Option<Box<dyn ForwardingPolicy>>,
    pub within_hops: Option<usize>,
    holder: RingForwarding,
    crossing: CellCrossing,
}

impl CellForwarding {
    /// `cells` is the cell count, `within` the optional in-cell policy and
    /// `within_hops` its hop limit (`None` = unlimited). Errors if `hold < 0`
    /// or `jitter` is outside `[0, 1]`.
    pub fn new(
        cells: usize,
        seed: u64,
        within: Option<Box<dyn ForwardingPolicy>>,
        within_hops: Option<usize>,
        hold: f64,
        jitter: f64,
    ) -> Result<CellForwarding, String> {
        if cells < 1 {
            return Err("cells must be positive".into());
        }
        Ok(CellForwarding {
            within,
            within_hops,
            holder: RingForwarding::new(None, seed, hold, jitter)?,
            crossing: CellCrossing::new(cells, seed),
        })
    }

    /// Mutable access to the crossing helper (cells of nodes, hop counts).
    pub fn crossing(&mut self) -> &mut CellCrossing {
        &mut self.crossing
    }
}

impl ForwardingPolicy for CellForwarding {
    fn name(&self) -> &'static str {
        "cells"
    }

    fn hold(&mut self, job: &Job) -> f64 {
        self.holder.hold(job)
    }

    fn next_hop(
        &mut self,
        job: &Job,
        visited: &[NodeId],
        neighbors: &NodeSet,
        live: &NodeSet,
        links: &NodeSet,
    ) -> Option<NodeId> {
        if self.within.is_some() {
            let allowed = match self.within_hops {
                None => true,
                Some(limit) => self.crossing.hops_in_cell(visited) < limit,
            };
            if allowed {
                let empty = crate::util::ord_set();
                if let Some(hop) = self.within.as_mut().unwrap().next_hop(job, visited, neighbors, live, &empty) {
                    return Some(hop);
                }
            }
        }
        self.crossing.next_hop(visited, links)
    }
}

/// Pass the job around the cell's ring for `hops` hops (`None`: the whole
/// ring; `Some(0)`: not at all), then on to another cell. Errors if `hold`
/// or `jitter` is invalid.
pub fn ring_in_cells(
    cells: usize,
    seed: u64,
    hops: Option<usize>,
    hold: f64,
    jitter: f64,
) -> Result<CellForwarding, String> {
    let within: Option<Box<dyn ForwardingPolicy>> =
        if hops == Some(0) { None } else { Some(Box::new(RingForwarding::dynamic(seed))) };
    CellForwarding::new(cells, seed, within, hops, hold, jitter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ids::{GpuType, JobId};
    use crate::util::ord_set;

    const CELLS: usize = 3;
    const SEED: u64 = 0;

    fn ids() -> Vec<NodeId> {
        (0..48).map(|i| NodeId::new(&format!("n{i}"))).collect()
    }
    fn cell(n: NodeId) -> usize {
        cell_of(n, CELLS, SEED).unwrap()
    }
    fn in_cell(i: usize) -> Vec<NodeId> {
        ids().into_iter().filter(|&n| cell(n) == i).collect()
    }
    fn set(v: &[NodeId]) -> NodeSet {
        let mut s = ord_set();
        s.extend(v.iter().copied());
        s
    }
    fn job() -> Job {
        Job { job_id: JobId::new("j"), gpu_count: 1, min_vram_gb: 40.0, runtime_by_gpu: vec![(GpuType::new("H100"), 2.0)], gpus_by_type: Vec::new() }
    }
    fn without(s: &NodeSet, x: NodeId) -> NodeSet {
        s.iter().copied().filter(|&n| n != x).collect()
    }
    /// (cell 0 members, live set = cell 0, links = two nodes each of cells 1, 2)
    fn state() -> (Vec<NodeId>, NodeSet, NodeSet) {
        let mates = in_cell(0);
        let mut l: Vec<NodeId> = in_cell(1).into_iter().take(2).collect();
        l.extend(in_cell(2).into_iter().take(2));
        (mates.clone(), set(&mates), set(&l))
    }

    #[test]
    fn test_has_nodes_in_every_cell() {
        assert!(in_cell(0).len() >= 3 && in_cell(1).len() >= 2 && in_cell(2).len() >= 2);
    }

    #[test]
    fn hops_in_cell_counts_moves_since_entering_the_cell() {
        let mut c = CellForwarding::new(CELLS, SEED, None, None, 0.0, 0.0).unwrap();
        let crossing = c.crossing();
        let (a, b) = (in_cell(0)[0], in_cell(0)[1]);
        let (x, y) = (in_cell(1)[0], in_cell(1)[1]);
        assert_eq!(crossing.hops_in_cell(&[a]), 0);
        assert_eq!(crossing.hops_in_cell(&[a, b]), 1);
        assert_eq!(crossing.hops_in_cell(&[a, b, x]), 0);
        assert_eq!(crossing.hops_in_cell(&[a, b, x, y]), 1);
    }

    #[test]
    fn without_a_within_policy_a_job_leaves_the_cell_at_once() {
        let (mates, live, links) = state();
        let mut p = CellForwarding::new(CELLS, SEED, None, None, 0.0, 0.0).unwrap();
        for _ in 0..20 {
            let hop = p.next_hop(&job(), &[mates[0]], &without(&live, mates[0]), &live, &links).unwrap();
            assert!(links.contains(&hop));
        }
        assert_eq!(p.next_hop(&job(), &[mates[0]], &without(&live, mates[0]), &live, &ord_set()), None);
    }

    #[test]
    fn a_within_policy_passes_the_job_on_for_at_most_within_hops() {
        let (mates, live, links) = state();
        let mut ring = RingForwarding::dynamic(SEED);
        let mut p = CellForwarding::new(CELLS, SEED, Some(Box::new(RingForwarding::dynamic(SEED))), Some(2), 0.0, 0.0)
            .unwrap();
        let mut path = vec![mates[0]];
        for _ in 0..2 {
            let nb = without(&live, *path.last().unwrap());
            let hop = p.next_hop(&job(), &path, &nb, &live, &links).unwrap();
            assert_eq!(Some(hop), ring.next_hop(&job(), &path, &nb, &live, &ord_set()));
            assert!(live.contains(&hop));
            path.push(hop);
        }
        let nb = without(&live, *path.last().unwrap());
        assert!(ring.next_hop(&job(), &path, &nb, &live, &ord_set()).is_some());
        let hop = p.next_hop(&job(), &path, &nb, &live, &links).unwrap();
        assert!(links.contains(&hop));
    }

    #[test]
    fn within_hops_none_walks_the_whole_cell_before_leaving() {
        let (mates, live, links) = state();
        let mut p =
            CellForwarding::new(CELLS, SEED, Some(Box::new(RingForwarding::dynamic(SEED))), None, 0.0, 0.0).unwrap();
        let mut path = vec![mates[0]];
        loop {
            let nb = without(&live, *path.last().unwrap());
            let hop = p.next_hop(&job(), &path, &nb, &live, &links).unwrap();
            if !live.contains(&hop) {
                assert!(links.contains(&hop));
                break;
            }
            path.push(hop);
        }
        let mut a = path.clone();
        let mut b = mates.clone();
        a.sort_by_key(|n| n.name());
        b.sort_by_key(|n| n.name());
        assert_eq!(a, b);
    }

    struct Fixed {
        to: NodeId,
        calls: std::rc::Rc<std::cell::Cell<usize>>,
    }
    impl ForwardingPolicy for Fixed {
        fn name(&self) -> &'static str {
            "fixed"
        }
        fn next_hop(&mut self, _: &Job, _: &[NodeId], _: &NodeSet, _: &NodeSet, _: &NodeSet) -> Option<NodeId> {
            self.calls.set(self.calls.get() + 1);
            Some(self.to)
        }
    }

    #[test]
    fn any_forwarding_policy_can_be_plugged_in_within_the_cell() {
        let (mates, live, links) = state();
        let calls = std::rc::Rc::new(std::cell::Cell::new(0));
        let within = Fixed { to: mates[2], calls: calls.clone() };
        let mut p = CellForwarding::new(CELLS, SEED, Some(Box::new(within)), Some(1), 0.0, 0.0).unwrap();
        assert_eq!(p.next_hop(&job(), &[mates[0]], &live, &live, &links), Some(mates[2]));
        let hop = p.next_hop(&job(), &[mates[0], mates[2]], &live, &live, &links).unwrap();
        assert!(links.contains(&hop));
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn leaves_for_an_unvisited_cell_and_ends_the_lap_when_none_is_left() {
        let (mates, _live, links) = state();
        let mut p = CellForwarding::new(CELLS, SEED, None, None, 0.0, 0.0).unwrap();
        let mut seen = mates.clone();
        seen.push(in_cell(1)[0]);
        for _ in 0..20 {
            let hop = p.next_hop(&job(), &seen, &ord_set(), &_live, &links).unwrap();
            assert!(in_cell(2).contains(&hop));
        }
        let mut everywhere = seen.clone();
        everywhere.push(in_cell(2)[0]);
        assert_eq!(p.next_hop(&job(), &everywhere, &ord_set(), &_live, &links), None);
    }

    #[test]
    fn keeps_the_hold() {
        assert_eq!(CellForwarding::new(CELLS, SEED, None, None, 2.0, 0.0).unwrap().hold(&job()), 2.0);
        assert_eq!(ring_in_cells(CELLS, SEED, Some(0), 1.5, 0.0).unwrap().hold(&job()), 1.5);
    }

    #[test]
    fn ring_in_cells_builds_the_standard_policies() {
        assert!(ring_in_cells(CELLS, SEED, Some(0), 0.0, 0.0).unwrap().within.is_none());
        let walk = ring_in_cells(CELLS, SEED, Some(2), 0.0, 0.0).unwrap();
        assert_eq!(walk.within.as_ref().unwrap().name(), "ring");
        assert_eq!(walk.within_hops, Some(2));
        assert_eq!(ring_in_cells(CELLS, SEED, None, 0.0, 0.0).unwrap().within_hops, None);
        assert_eq!(DEFAULT_CELL_HOPS, [("gossip", 0), ("periodic", 0), ("sampling", 2), ("beehive", 2)]);
        assert!(ring_in_cells(CELLS, SEED, None, -1.0, 0.0).is_err());
    }
}
