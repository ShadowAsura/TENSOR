//! Neighborhood layouts.
//!
//! [`StableRing`], [`SmallWorld`] and [`FullMesh`] are [`TopologyPolicy`]s that
//! each node applies to its own live member set, so they follow churn.
//! [`ring_with_shortcuts`] and [`full_mesh`] lay out a fixed list once.
//!
//! [`cell_of`] and [`cell_links`] split a cluster into a fixed number of
//! cells and link the cells in a small world. Both are pure functions of the
//! node id and the cell count, so no node needs a list of the others.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::rc::Rc;

use crate::interfaces::{NodeSet, TopologyPolicy};
use crate::types::ids::NodeId;
use crate::util::{hash_combine, hash_str, ord_map, ord_set, FxMap, OrdMap, Rng};

/// A 64-bit hash of `(seed, node)` that is the same in every process.
pub fn stable_hash(seed: u64, node: NodeId) -> u64 {
    hash_combine(seed, node.hash())
}

/// Hash of an unordered pair of nodes, salted with `seed`.
fn pair_hash(seed: u64, a: NodeId, b: NodeId) -> u64 {
    let (lo, hi) = if a.name() <= b.name() { (a, b) } else { (b, a) };
    hash_combine(hash_combine(seed, lo.hash()), hi.hash())
}

/// Ordered (non-symmetric) hash of `(seed, salt, a, b)`.
fn directed_hash(seed: u64, salt: &str, a: NodeId, b: NodeId) -> u64 {
    let h = hash_combine(hash_combine(seed, hash_str(salt)), a.hash());
    hash_combine(h, b.hash())
}

fn by_name(a: NodeId, b: NodeId) -> Ordering {
    a.name().cmp(b.name())
}

/// A small-world layout: a ring plus seeded random shortcuts.
///
/// Each node is linked to the `radius` nodes on either side of it in
/// `node_ids` order. Then nodes are shuffled with `seed` and paired off, and
/// each pair is linked, so most nodes also get one long-range link. Links
/// are symmetric. Errors if `radius < 1` or ids repeat.
pub fn ring_with_shortcuts(
    node_ids: &[NodeId],
    radius: usize,
    seed: u64,
) -> Result<OrdMap<NodeId, NodeSet>, String> {
    if radius < 1 {
        return Err("radius must be positive".into());
    }
    let mut uniq = ord_set();
    uniq.extend(node_ids.iter().copied());
    if uniq.len() != node_ids.len() {
        return Err("node ids must be unique".into());
    }
    let count = node_ids.len();
    let reach = radius.min(count.saturating_sub(1));
    let mut links: Vec<BTreeSet<usize>> = (0..count)
        .map(|i| {
            let mut s = BTreeSet::new();
            for offset in 1..=reach {
                s.insert((i + offset) % count);
                s.insert((i + count - offset) % count);
            }
            s
        })
        .collect();
    let mut shuffled: Vec<usize> = (0..count).collect();
    Rng::seeded(seed, &[], "ring-shortcuts").shuffle(&mut shuffled);
    for pair in shuffled.chunks_exact(2) {
        links[pair[0]].insert(pair[1]);
        links[pair[1]].insert(pair[0]);
    }
    let mut out = ord_map();
    for (i, peers) in links.into_iter().enumerate() {
        let mut set = ord_set();
        set.extend(peers.into_iter().map(|p| node_ids[p]));
        out.insert(node_ids[i], set);
    }
    Ok(out)
}

/// Every node is a neighbor of every other node.
pub fn full_mesh(node_ids: &[NodeId]) -> OrdMap<NodeId, NodeSet> {
    let mut out = ord_map();
    for &n in node_ids {
        let mut s = ord_set();
        s.extend(node_ids.iter().copied().filter(|&o| o != n));
        out.insert(n, s);
    }
    out
}

/// The node after `here` in [`ring_order`] of `node_ids` (with `here` added),
/// found in one pass. `here` itself if there is no other node.
pub fn ring_successor<I: IntoIterator<Item = NodeId>>(node_ids: I, here: NodeId, seed: u64) -> NodeId {
    let compare = |a: &(u64, NodeId), b: &(u64, NodeId)| a.0.cmp(&b.0).then_with(|| by_name(a.1, b.1));
    let from = (stable_hash(seed, here), here);
    // (the next one up, the first of all, for wrapping around)
    let (mut after, mut first): (Option<(u64, NodeId)>, (u64, NodeId)) = (None, from);
    for node in node_ids {
        let key = (stable_hash(seed, node), node);
        if compare(&key, &first).is_lt() {
            first = key;
        }
        if compare(&key, &from).is_gt() && after.is_none_or(|best| compare(&key, &best).is_lt()) {
            after = Some(key);
        }
    }
    after.unwrap_or(first).1
}

/// Every node's position on the ring, from a hash of its id (duplicates
/// removed). Any node can compute it from the member set alone, and a join
/// or a departure moves no other node.
pub fn ring_order<I: IntoIterator<Item = NodeId>>(node_ids: I, seed: u64) -> Vec<NodeId> {
    let mut seen = ord_set();
    seen.extend(node_ids);
    let mut keyed: Vec<(u64, NodeId)> = seen.into_iter().map(|n| (stable_hash(seed, n), n)).collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| by_name(a.1, b.1)));
    keyed.into_iter().map(|(_, n)| n).collect()
}

/// Circular distance between positions on a ring of `count`.
fn ring_dist(a: usize, b: usize, count: usize) -> usize {
    let d = a.abs_diff(b);
    d.min(count - d)
}

/// The rendezvous pick among positions `0..count` for position `at`: the
/// position outside `at`'s ring links (within `reach`), other than itself,
/// with the highest `(hash, tiebreak)`.
fn pick_position(
    at: usize,
    count: usize,
    reach: usize,
    hash_of: &dyn Fn(usize, usize) -> u64,
    tie: &dyn Fn(usize, usize) -> Ordering,
) -> Option<usize> {
    let mut best: Option<(u64, usize)> = None;
    for other in 0..count {
        if other == at || ring_dist(at, other, count) <= reach {
            continue;
        }
        let h = hash_of(at, other);
        best = match best {
            Some((bh, bo)) if h < bh || (h == bh && tie(other, bo) != Ordering::Greater) => Some((bh, bo)),
            _ => Some((h, other)),
        };
    }
    best.map(|(_, o)| o)
}

/// A ring in [`ring_order`] plus one rendezvous-hashed shortcut per node.
///
/// Ring links: the `radius` nearest members on either side. Shortcut: each
/// node picks the member outside its ring links with the highest pair hash
/// for the unordered pair. A node's neighbors are its ring links, its pick,
/// and every node whose pick it is. Links are symmetric when views agree,
/// and a join or leave changes only links touching the changed node, its
/// ring neighbors and picks that pointed at it.
pub struct StableRing {
    pub radius: usize,
    pub seed: u64,
}

impl StableRing {
    /// `radius` nearest members on each side; errors if `radius < 1`.
    pub fn new(radius: usize, seed: u64) -> Result<StableRing, String> {
        if radius < 1 {
            return Err("radius must be positive".into());
        }
        Ok(StableRing { radius, seed })
    }
}

impl TopologyPolicy for StableRing {
    fn name(&self) -> &'static str {
        "stable-ring"
    }

    fn neighbors(&self, node_id: NodeId, live: &NodeSet) -> NodeSet {
        let order = ring_order(live.iter().copied().chain(std::iter::once(node_id)), self.seed);
        let count = order.len();
        let mut out = ord_set();
        if count < 2 {
            return out;
        }
        let me = order.iter().position(|&n| n == node_id).unwrap();
        let reach = self.radius.min(count - 1);
        let hash_of = |a: usize, b: usize| pair_hash(self.seed, order[a], order[b]);
        let tie = |a: usize, b: usize| by_name(order[a], order[b]);
        for offset in 1..=reach {
            out.insert(order[(me + offset) % count]);
            out.insert(order[(me + count - offset) % count]);
        }
        if let Some(p) = pick_position(me, count, reach, &hash_of, &tie) {
            out.insert(order[p]);
        }
        for other in 0..count {
            if other != me && pick_position(other, count, reach, &hash_of, &tie) == Some(me) {
                out.insert(order[other]);
            }
        }
        out
    }
}

/// Beehive's small world (Watts-Strogatz). Members sit on a ring in
/// [`ring_order`]; each has an edge to the `reach` members after it (so
/// K = 2 * `reach` neighbors on average), and each of those edges is, with
/// probability `rewire`, moved to a random member instead. Links are
/// symmetric. Which edges move, and where to, depends on hashes of the ids,
/// so every node computes the same graph and churn moves few links.
pub struct SmallWorld {
    pub reach: usize,
    pub rewire: f64,
    pub seed: u64,
}

/// The last graph computed on this thread: nodes with the same view share it.
type Graph = Rc<FxMap<NodeId, Vec<NodeId>>>;
thread_local!(static GRAPH: RefCell<Option<((u64, usize, u64, usize, u64), Graph)>> = const { RefCell::new(None) });

impl SmallWorld {
    pub fn new(reach: usize, rewire: f64, seed: u64) -> Result<SmallWorld, String> {
        if reach < 1 {
            return Err("a small world needs at least one neighbor on each side".into());
        }
        if !(0.0..=1.0).contains(&rewire) {
            return Err("the rewiring probability must be between 0 and 1".into());
        }
        Ok(SmallWorld { reach, rewire, seed })
    }

    /// Every member's neighbors.
    pub fn graph(&self, members: impl IntoIterator<Item = NodeId>) -> FxMap<NodeId, Vec<NodeId>> {
        let order = ring_order(members, self.seed);
        let points: Vec<u64> = order.iter().map(|&n| stable_hash(self.seed, n)).collect();
        let count = order.len();
        let reach = self.reach.min(count.saturating_sub(1));
        let salt = hash_combine(self.seed, hash_str("rewire"));
        let threshold = (self.rewire * u64::MAX as f64) as u64;
        let mut edges: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); count];
        for i in 0..count {
            let mut out: Vec<usize> = Vec::with_capacity(reach);
            for offset in 1..=reach {
                let draw = hash_combine(hash_combine(salt, order[i].hash()), offset as u64);
                let mut to = (i + offset) % count;
                if self.rewire > 0.0 && draw <= threshold {
                    let point = hash_combine(draw, salt);
                    let start = points.partition_point(|&p| p < point) % count;
                    // The first member from there that is not already linked.
                    to = (0..count)
                        .map(|step| (start + step) % count)
                        .find(|&t| t != i && !out.contains(&t) && ring_dist(i, t, count) > reach)
                        .unwrap_or(to);
                }
                out.push(to);
            }
            for to in out {
                if to != i {
                    edges[i].insert(to);
                    edges[to].insert(i);
                }
            }
        }
        edges.into_iter().enumerate().map(|(i, peers)| (order[i], peers.into_iter().map(|p| order[p]).collect())).collect()
    }
}

impl TopologyPolicy for SmallWorld {
    fn name(&self) -> &'static str {
        "small-world"
    }

    fn neighbors(&self, node_id: NodeId, live: &NodeSet) -> NodeSet {
        let (mut sum, mut mix, mut count) = (0u64, 0u64, 0usize);
        for &n in live.iter().chain((!live.contains(&node_id)).then_some(&node_id)) {
            let h = stable_hash(self.seed, n);
            sum = sum.wrapping_add(h);
            mix ^= h.rotate_left(29).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            count += 1;
        }
        let key = (self.seed, self.reach, self.rewire.to_bits(), count, sum ^ mix.rotate_left(1));
        let graph = GRAPH.with(|cached| {
            let mut cached = cached.borrow_mut();
            match &*cached {
                Some((k, graph)) if *k == key => graph.clone(),
                _ => {
                    let graph = Rc::new(self.graph(live.iter().copied().chain(std::iter::once(node_id))));
                    *cached = Some((key, graph.clone()));
                    graph
                }
            }
        });
        let mut out = ord_set();
        out.extend(graph[&node_id].iter().copied());
        out
    }
}

/// Every live member is a neighbor.
pub struct FullMesh;

impl TopologyPolicy for FullMesh {
    fn name(&self) -> &'static str {
        "full"
    }
    fn neighbors(&self, node_id: NodeId, live: &NodeSet) -> NodeSet {
        let mut s = ord_set();
        s.extend(live.iter().copied().filter(|&n| n != node_id));
        s
    }
}

/// The cell a node belongs to, from a hash of its id. Errors if
/// `cells == 0`. A join or departure moves no one.
pub fn cell_of(node_id: NodeId, cells: usize, seed: u64) -> Result<usize, String> {
    if cells < 1 {
        return Err("cells must be positive".into());
    }
    let h = hash_combine(hash_combine(seed, hash_str("cell")), node_id.hash());
    Ok((h % cells as u64) as usize)
}

/// Each node's whole cell, itself included, for static membership.
pub fn cell_members(node_ids: &[NodeId], cells: usize, seed: u64) -> Result<OrdMap<NodeId, NodeSet>, String> {
    let groups = cell_groups(node_ids.iter().copied(), cells, seed)?;
    let mut out = ord_map();
    for &n in node_ids {
        let mut s = ord_set();
        s.extend(groups[&cell_of(n, cells, seed)?].iter().copied());
        out.insert(n, s);
    }
    Ok(out)
}

/// The given nodes grouped by cell, each group in the order given.
pub fn cell_groups<I: IntoIterator<Item = NodeId>>(
    node_ids: I,
    cells: usize,
    seed: u64,
) -> Result<OrdMap<usize, Vec<NodeId>>, String> {
    let mut groups: OrdMap<usize, Vec<NodeId>> = ord_map();
    for n in node_ids {
        groups.entry(cell_of(n, cells, seed)?).or_default().push(n);
    }
    Ok(groups)
}

/// One node's contacts in the cells its own cell links to: up to `contacts`
/// per linked cell, chosen from `groups` (`cell_groups` of the nodes it may
/// pick from, which need not include `node_id`). The node ranks a linked
/// cell's members by a hash of `(seed, node, member)`, so different nodes of
/// one cell reach different members. A linked cell with no nodes yields none.
pub fn node_contacts(
    node_id: NodeId,
    groups: &OrdMap<usize, Vec<NodeId>>,
    cells: usize,
    radius: usize,
    contacts: usize,
    seed: u64,
) -> Result<NodeSet, String> {
    if contacts < 1 {
        return Err("contacts must be positive".into());
    }
    let mine = cell_of(node_id, cells, seed)?;
    let mut chosen = ord_set();
    for other in cell_links(mine, cells, radius, seed)? {
        let Some(members) = groups.get(&other) else { continue };
        let mut ranked: Vec<(u64, NodeId)> =
            members.iter().map(|&m| (directed_hash(seed, "contact", node_id, m), m)).collect();
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| by_name(a.1, b.1)));
        chosen.extend(ranked.into_iter().take(contacts).map(|(_, m)| m));
    }
    Ok(chosen)
}

/// Every node's [`node_contacts`], picked from among the nodes themselves.
pub fn cell_contacts(
    node_ids: &[NodeId],
    cells: usize,
    radius: usize,
    contacts: usize,
    seed: u64,
) -> Result<OrdMap<NodeId, NodeSet>, String> {
    let groups = cell_groups(node_ids.iter().copied(), cells, seed)?;
    let mut out = ord_map();
    for &n in node_ids {
        out.insert(n, node_contacts(n, &groups, cells, radius, contacts, seed)?);
    }
    Ok(out)
}

type LinkKey = (usize, usize, usize, u64);

thread_local! {
    static CELL_LINKS: RefCell<FxMap<LinkKey, Vec<usize>>> = RefCell::new(FxMap::default());
}

/// The cells that `cell` links to (sorted): a small world over cell numbers.
///
/// Ring links: the `radius` nearest cells on either side, wrapping around.
/// Shortcut: each cell picks the cell outside its ring links with the highest
/// pair hash. A cell links to its own pick and to every cell whose pick it
/// is, so links are symmetric. Depends only on the arguments (cached).
pub fn cell_links(cell: usize, cells: usize, radius: usize, seed: u64) -> Result<Vec<usize>, String> {
    if radius < 1 {
        return Err("radius must be positive".into());
    }
    if cell >= cells {
        return Err(format!("cell {cell} is not in range({cells})"));
    }
    let key = (cell, cells, radius, seed);
    if let Some(v) = CELL_LINKS.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(v);
    }
    let reach = radius.min(cells - 1);
    let salt = hash_combine(seed, hash_str("cell-link"));
    let hash_of = |a: usize, b: usize| {
        let (lo, hi) = (a.min(b) as u64, a.max(b) as u64);
        hash_combine(hash_combine(salt, lo), hi)
    };
    let tie = |a: usize, b: usize| a.cmp(&b);
    let mut links = BTreeSet::new();
    for offset in 1..=reach {
        links.insert((cell + offset) % cells);
        links.insert((cell + cells - offset) % cells);
    }
    if let Some(p) = pick_position(cell, cells, reach, &hash_of, &tie) {
        links.insert(p);
    }
    for other in 0..cells {
        if other != cell && pick_position(other, cells, reach, &hash_of, &tie) == Some(cell) {
            links.insert(other);
        }
    }
    let v: Vec<usize> = links.into_iter().collect();
    CELL_LINKS.with(|c| c.borrow_mut().insert(key, v.clone()));
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(n: usize) -> Vec<NodeId> {
        (0..n).map(|i| NodeId::new(&format!("n{i}"))).collect()
    }
    fn set(v: &[NodeId]) -> NodeSet {
        let mut s = ord_set();
        s.extend(v.iter().copied());
        s
    }
    fn layout(p: &dyn TopologyPolicy, live: &NodeSet) -> OrdMap<NodeId, NodeSet> {
        live.iter().map(|&n| (n, p.neighbors(n, live))).collect()
    }
    fn eq(a: &NodeSet, b: &NodeSet) -> bool {
        a.len() == b.len() && a.iter().all(|x| b.contains(x))
    }

    #[test]
    fn ring_successor_follows_ring_order() {
        for count in [1usize, 2, 3, 12, 40] {
            let a = ids(count);
            for seed in 0..5 {
                let order = ring_order(a.clone(), seed);
                for (at, &here) in order.iter().enumerate() {
                    let next = order[(at + 1) % count];
                    assert_eq!(ring_successor(a.iter().copied(), here, seed), next);
                    let others = a.iter().copied().filter(|&n| n != here);
                    assert_eq!(ring_successor(others, here, seed), next);
                }
            }
        }
    }

    #[test]
    fn ring_order_independent_of_input_order() {
        let a = ids(12);
        let mut r = a.clone();
        r.reverse();
        assert_eq!(ring_order(a.clone(), 3), ring_order(r, 3));
        assert_ne!(ring_order(a.clone(), 3), ring_order(a.clone(), 4));
        assert_eq!(stable_hash(0, a[0]), stable_hash(0, a[0]));
        assert_ne!(stable_hash(0, a[0]), stable_hash(1, a[0]));
    }

    #[test]
    fn stable_ring_symmetric_and_includes_ring() {
        let a = ids(12);
        let live = set(&a);
        for seed in 0..5 {
            for radius in 1..=2usize {
                let p = StableRing::new(radius, seed).unwrap();
                let links = layout(&p, &live);
                let order = ring_order(a.clone(), seed);
                for (n, peers) in &links {
                    assert!(!peers.contains(n));
                    for q in peers {
                        assert!(links[q].contains(n));
                    }
                    let at = order.iter().position(|x| x == n).unwrap();
                    for off in 1..=radius {
                        assert!(peers.contains(&order[(at + off) % 12]));
                        assert!(peers.contains(&order[(at + 12 - off) % 12]));
                    }
                }
            }
        }
    }

    #[test]
    fn stable_ring_tiny_clusters() {
        let p = StableRing::new(1, 0).unwrap();
        let (a, b, c) = (NodeId::new("a"), NodeId::new("b"), NodeId::new("c"));
        assert!(p.neighbors(a, &set(&[a])).is_empty());
        assert!(eq(&p.neighbors(a, &set(&[a, b])), &set(&[b])));
        let live = set(&[a, b, c]);
        for &n in &[a, b, c] {
            let want = set(&[a, b, c].iter().copied().filter(|&x| x != n).collect::<Vec<_>>());
            assert!(eq(&p.neighbors(n, &live), &want));
        }
        assert!(StableRing::new(0, 0).is_err());
    }

    #[test]
    fn churn_only_moves_links_near_the_changed_node() {
        let a = ids(12);
        for seed in 0..5u64 {
            let p = StableRing::new(1, seed).unwrap();
            let before = layout(&p, &set(&a));
            let gone = a[seed as usize];
            let rest: Vec<NodeId> = a.iter().copied().filter(|&x| x != gone).collect();
            let after = layout(&p, &set(&rest));
            let order = ring_order(a.clone(), seed);
            let at = order.iter().position(|&x| x == gone).unwrap();
            let mut touched: BTreeSet<NodeId> = [order[(at + 11) % 12], order[(at + 1) % 12]].into();
            touched.extend(after.keys().filter(|n| before[*n].contains(&gone)));
            let mut allowed = touched.clone();
            for n in &touched {
                allowed.extend(after[n].iter().copied());
            }
            let changed: Vec<NodeId> = after
                .keys()
                .copied()
                .filter(|n| {
                    let mut want = before[n].clone();
                    want.shift_remove(&gone);
                    !eq(&after[n], &want)
                })
                .collect();
            assert!(changed.iter().all(|n| allowed.contains(n)));
            assert!(changed.len() <= 6);
        }
    }

    #[test]
    fn full_mesh_policy_and_layout() {
        let (a, b, c) = (NodeId::new("a"), NodeId::new("b"), NodeId::new("c"));
        assert!(eq(&FullMesh.neighbors(a, &set(&[a, b, c])), &set(&[b, c])));
        let m = full_mesh(&[a, b, c]);
        assert!(eq(&m[&a], &set(&[b, c])));
    }

    #[test]
    fn ring_with_shortcuts_structure_and_legacy_shapes() {
        // (count, radius, seed) from tests/data/legacy_ring_layouts.json;
        // the random stream differs, so only structure is asserted.
        for (count, radius, seed) in [(12usize, 1usize, 42u64), (7, 2, 3), (2, 1, 0), (1, 1, 5)] {
            let a = ids(count);
            let links = ring_with_shortcuts(&a, radius, seed).unwrap();
            let reach = radius.min(count - 1);
            for (i, n) in a.iter().enumerate() {
                let peers = &links[n];
                assert!(!peers.contains(n));
                for q in peers {
                    assert!(links[q].contains(n));
                }
                for off in 1..=reach {
                    assert!(peers.contains(&a[(i + off) % count]));
                    assert!(peers.contains(&a[(i + count - off) % count]));
                }
                assert!(peers.len() <= 2 * reach + 1);
            }
            let mut seen: BTreeSet<NodeId> = [a[0]].into();
            let mut stack = vec![a[0]];
            while let Some(n) = stack.pop() {
                for &q in &links[&n] {
                    if seen.insert(q) {
                        stack.push(q);
                    }
                }
            }
            assert_eq!(seen.len(), count);
        }
        let dup = [NodeId::new("a"), NodeId::new("a")];
        assert!(ring_with_shortcuts(&dup, 1, 0).is_err());
        assert!(ring_with_shortcuts(&ids(3), 0, 0).is_err());
    }

    #[test]
    fn cell_of_stable_in_range_and_even() {
        let a = ids(50);
        let first: Vec<usize> = a.iter().map(|&n| cell_of(n, 7, 3).unwrap()).collect();
        assert_eq!(first, a.iter().map(|&n| cell_of(n, 7, 3).unwrap()).collect::<Vec<_>>());
        assert!(first.iter().all(|&c| c < 7));
        assert_ne!(first, a.iter().map(|&n| cell_of(n, 7, 4).unwrap()).collect::<Vec<_>>());
        assert!(cell_of(a[0], 0, 0).is_err());
        let mut counts = [0usize; 8];
        for n in ids(800) {
            counts[cell_of(n, 8, 0).unwrap()] += 1;
        }
        assert!(counts.iter().all(|&c| c > 60 && c < 140), "{counts:?}");
    }

    fn graph(cells: usize, radius: usize, seed: u64) -> Vec<Vec<usize>> {
        (0..cells).map(|c| cell_links(c, cells, radius, seed).unwrap()).collect()
    }

    #[test]
    fn cell_links_symmetric_and_include_ring() {
        let cells = 12;
        for seed in 0..5 {
            for radius in 1..=2 {
                let g = graph(cells, radius, seed);
                for (c, peers) in g.iter().enumerate() {
                    assert!(!peers.contains(&c));
                    for p in peers {
                        assert!(g[*p].contains(&c));
                    }
                    for off in 1..=radius {
                        assert!(peers.contains(&((c + off) % cells)));
                        assert!(peers.contains(&((c + cells - off) % cells)));
                    }
                }
            }
        }
    }

    #[test]
    fn cell_graph_connected_small_degree() {
        for cells in [1usize, 2, 3, 5, 16, 64] {
            let g = graph(cells, 1, 0);
            let mut seen: BTreeSet<usize> = [0].into();
            let mut frontier: BTreeSet<usize> = [0].into();
            let mut hops = 0;
            while !frontier.is_empty() {
                let next: BTreeSet<usize> =
                    frontier.iter().flat_map(|&c| g[c].iter().copied()).filter(|p| !seen.contains(p)).collect();
                seen.extend(next.iter().copied());
                if !next.is_empty() {
                    hops += 1;
                }
                frontier = next;
            }
            assert_eq!(seen.len(), cells);
            if cells >= 16 {
                assert!(g.iter().map(|p| p.len()).max().unwrap() <= 6);
                assert!(hops < cells / 2);
            }
        }
    }

    #[test]
    fn tiny_cell_graphs_and_invalid_arguments() {
        assert!(cell_links(0, 1, 1, 0).unwrap().is_empty());
        assert_eq!(graph(2, 1, 0), vec![vec![1], vec![0]]);
        assert_eq!(graph(3, 1, 0), vec![vec![1, 2], vec![0, 2], vec![0, 1]]);
        assert!(cell_links(0, 4, 0, 0).is_err());
        assert!(cell_links(4, 4, 1, 0).is_err());
    }

    fn contacts(c: usize, cells: usize, seed: u64) -> OrdMap<NodeId, NodeSet> {
        cell_contacts(&ids(60), cells, 1, c, seed).unwrap()
    }

    #[test]
    fn contacts_lie_in_linked_cells_only() {
        for (node, links) in contacts(2, 8, 0) {
            let mine = cell_of(node, 8, 0).unwrap();
            let linked: BTreeSet<usize> = cell_links(mine, 8, 1, 0).unwrap().into_iter().collect();
            let got: BTreeSet<usize> = links.iter().map(|&n| cell_of(n, 8, 0).unwrap()).collect();
            assert_eq!(got, linked);
            assert!(!links.contains(&node));
            for other in &linked {
                let k = links.iter().filter(|&&n| cell_of(n, 8, 0).unwrap() == *other).count();
                assert!((1..=2).contains(&k));
            }
        }
    }

    #[test]
    fn contacts_deterministic_spread_and_checks() {
        let a = contacts(2, 8, 0);
        let b = contacts(2, 8, 0);
        assert!(a.iter().all(|(k, v)| eq(v, &b[k])));
        let c = contacts(2, 8, 1);
        assert!(a.iter().any(|(k, v)| !eq(v, &c[k])));
        let chosen: BTreeSet<NodeId> = a.values().flat_map(|v| v.iter().copied()).collect();
        assert!(chosen.len() > 30);
        let ab = [NodeId::new("a"), NodeId::new("b")];
        let few = cell_contacts(&ab, 16, 1, 2, 0).unwrap();
        assert!(few.values().all(|v| v.iter().all(|n| ab.contains(n))));
        assert!(cell_contacts(&ids(5), 8, 1, 0, 0).is_err());
    }

    #[test]
    fn node_contacts_match_cell_contacts_and_work_for_outsiders() {
        let a = ids(60);
        let groups = cell_groups(a.iter().copied(), 8, 0).unwrap();
        assert!(groups.iter().all(|(c, g)| g.iter().all(|&n| cell_of(n, 8, 0).unwrap() == *c)));
        let whole = contacts(2, 8, 0);
        for &n in &a[..10] {
            assert!(eq(&node_contacts(n, &groups, 8, 1, 2, 0).unwrap(), &whole[&n]));
        }
        let new = NodeId::new("newcomer");
        let out = node_contacts(new, &groups, 8, 1, 2, 0).unwrap();
        let mine = cell_of(new, 8, 0).unwrap();
        let got: BTreeSet<usize> = out.iter().map(|&n| cell_of(n, 8, 0).unwrap()).collect();
        let want: BTreeSet<usize> = cell_links(mine, 8, 1, 0).unwrap().into_iter().collect();
        assert!(!out.is_empty() && got == want);
        let m = cell_members(&a, 8, 0).unwrap();
        assert!(m[&a[0]].contains(&a[0]));
    }

    #[test]
    fn stable_ring_is_symmetric_for_many_sizes_radii_and_seeds() {
        for count in [2usize, 3, 4, 5, 9, 17, 30] {
            for radius in 1..=3usize {
                for seed in 0..4u64 {
                    let a = ids(count);
                    let live = set(&a);
                    let links = layout(&StableRing::new(radius, seed).unwrap(), &live);
                    for (n, peers) in &links {
                        assert!(!peers.contains(n));
                        assert!(!peers.is_empty());
                        for q in peers {
                            assert!(links[q].contains(n), "count={count} radius={radius} seed={seed}");
                        }
                    }
                    let mut seen = set(&[a[0]]);
                    let mut stack = vec![a[0]];
                    while let Some(n) = stack.pop() {
                        for &q in &links[&n] {
                            if seen.insert(q) {
                                stack.push(q);
                            }
                        }
                    }
                    assert_eq!(seen.len(), count);
                }
            }
        }
    }

    #[test]
    fn stable_ring_ignores_whether_the_node_is_in_live() {
        let a = ids(10);
        let p = StableRing::new(1, 2).unwrap();
        let live = set(&a);
        let without_me: NodeSet = live.iter().copied().filter(|&n| n != a[3]).collect();
        assert!(eq(&p.neighbors(a[3], &live), &p.neighbors(a[3], &without_me)));
    }

    #[test]
    fn a_join_changes_few_links() {
        let a = ids(13);
        for seed in 0..5u64 {
            let p = StableRing::new(1, seed).unwrap();
            let before = layout(&p, &set(&a[..12]));
            let after = layout(&p, &set(&a));
            let changed = before
                .keys()
                .filter(|n| {
                    let want: NodeSet = after[*n].iter().copied().filter(|&x| x != a[12]).collect();
                    !eq(&before[*n], &want)
                })
                .count();
            assert!(changed <= 6, "seed {seed}: {changed}");
        }
    }

    #[test]
    fn cell_sizes_are_balanced_and_contacts_respect_the_limit() {
        let a = ids(120);
        let groups = cell_groups(a.iter().copied(), 6, 1).unwrap();
        assert_eq!(groups.len(), 6);
        assert!(groups.values().all(|g| g.len() > 8 && g.len() < 40));
        for contacts in 1..=3 {
            let out = cell_contacts(&a, 6, 1, contacts, 1).unwrap();
            for (n, links) in &out {
                let mine = cell_of(*n, 6, 1).unwrap();
                assert!(!links.contains(n));
                for o in cell_links(mine, 6, 1, 1).unwrap() {
                    let k = links.iter().filter(|&&m| cell_of(m, 6, 1).unwrap() == o).count();
                    assert!(k >= 1 && k <= contacts);
                }
            }
        }
    }

    #[test]
    fn cell_links_are_symmetric_for_many_sizes() {
        for cells in 1..40usize {
            for radius in 1..=3usize {
                for seed in 0..3u64 {
                    let g = graph(cells, radius, seed);
                    for (c, peers) in g.iter().enumerate() {
                        assert!(!peers.contains(&c));
                        assert!(peers.windows(2).all(|w| w[0] < w[1]));
                        for p in peers {
                            assert!(g[*p].contains(&c));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn small_world_rewires_a_share_of_the_ring_and_stays_symmetric() {
        let members: Vec<NodeId> = (0..400).map(|i| NodeId::new(&format!("w{i}"))).collect();
        let order = ring_order(members.iter().copied(), 7);
        let long_share = |rewire: f64| {
            let world = SmallWorld::new(5, rewire, 7).unwrap();
            let graph = world.graph(members.iter().copied());
            let at: FxMap<NodeId, usize> = order.iter().enumerate().map(|(i, &n)| (n, i)).collect();
            let (mut long, mut all) = (0, 0);
            for (&n, peers) in &graph {
                assert!(!peers.contains(&n));
                for p in peers {
                    assert!(graph[p].contains(&n));
                    long += usize::from(ring_dist(at[&n], at[p], 400) > 5);
                    all += 1;
                }
            }
            let live: NodeSet = members.iter().copied().collect();
            let mut mine: Vec<NodeId> = world.neighbors(members[3], &live).into_iter().collect();
            let mut want = graph[&members[3]].clone();
            mine.sort_by_key(|n| n.name());
            want.sort_by_key(|n| n.name());
            assert_eq!(mine, want);
            assert!((9.5..=10.0).contains(&(all as f64 / 400.0)), "degree {}", all as f64 / 400.0);
            long as f64 / all as f64
        };
        assert_eq!(long_share(0.0), 0.0);
        assert!((0.07..0.13).contains(&long_share(0.1)));
        assert!((0.25..0.35).contains(&long_share(0.3)));
    }
}
