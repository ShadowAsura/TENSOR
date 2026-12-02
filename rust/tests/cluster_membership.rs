//! Cluster-level ports of test_cell_membership.py, test_cell_joins.py,
//! test_cell_contacts.py and test_coordinator_membership.py, built with the
//! real `clusters::swim` factory, plus extra edge cases.

mod common;

use common::*;
use torch::clusters::{
    self, CentralizedMembership, CentralizedOptions, DisseminationSpec, ForwardingSpec, Layout, PeerOptions,
    PeerSpec, PlacementKind, SwimSetup, TopologyKind,
};
use torch::interfaces::NodeSet;
use torch::types::ids::NodeId;
use torch::types::messages::MsgKind;
use torch::types::metrics::Metric;
use torch::node::NodeInfo;
use torch::scenarios::MessageLoss;
use torch::runtime::sim::Simulator;
use torch::topology::{self, cell_links, cell_of};
use torch::util::{ord_set, FxMap, FxSet};

fn cell(n: NodeId, cells: usize, seed: u64) -> usize {
    cell_of(n, cells, seed).unwrap()
}

fn names(prefix: &str, n: usize) -> Vec<NodeId> {
    (0..n).map(|i| id(&format!("{prefix}{i}"))).collect()
}

fn set_of(v: impl IntoIterator<Item = NodeId>) -> NodeSet {
    let mut s = ord_set();
    s.extend(v);
    s
}

/// A cell seed under which every one of `cells` cells holds at least
/// `min` of the given nodes (the Python tests rely on seed 0 doing so).
fn populated_seed(ids: &[NodeId], cells: usize, min: usize) -> u64 {
    (0..2000)
        .find(|s| (0..cells).all(|c| ids.iter().filter(|n| cell(**n, cells, *s) == c).count() >= min))
        .expect("a seed with populated cells")
}

fn swim_setup(ids: &[NodeId], cells: usize, seed: u64, contacts: usize, intro: Option<Vec<NodeId>>) -> SwimSetup {
    let mut s = SwimSetup::new(TopologyKind::FullMesh, intro, ids.to_vec());
    s.cells = Some(cells);
    s.cell_seed = seed;
    s.contacts = contacts;
    s.options.period = 0.4;
    s
}

fn forwarding(cells: usize, seed: u64) -> ForwardingSpec {
    ForwardingSpec::Cells { cells, seed, hops: Some(0), hold: 0.0, jitter: 0.0 }
}

fn peer_options(cells: usize, seed: u64) -> PeerOptions {
    PeerOptions::new(PlacementKind::Backfill, Some(forwarding(cells, seed)), 0.25, seed)
}

fn workers(ids: &[NodeId]) -> Vec<torch::types::NodeSpec> {
    ids.iter().map(|n| spec(n.name(), vec![gpu("A100", 1, 80.0)])).collect()
}

fn gossip_nodes(ids: &[NodeId], layout: Layout, cells: usize, seed: u64) -> Vec<torch::node::Node> {
    clusters::gossip(&workers(ids), layout, &peer_options(cells, seed), 0.5, 3.0).unwrap()
}

fn swim_nodes(ids: &[NodeId], cells: usize, seed: u64, contacts: usize) -> Vec<torch::node::Node> {
    let f = clusters::swim(swim_setup(ids, cells, seed, contacts, None)).unwrap();
    gossip_nodes(ids, Layout::Dynamic(f), cells, seed)
}

/// Static cells as the Python config builds them.
fn static_layout(ids: &[NodeId], cells: usize, seed: u64, contacts: usize) -> Layout {
    let groups = topology::cell_members(ids, cells, seed).unwrap();
    let neighborhoods = groups
        .iter()
        .map(|(n, c)| {
            let mut x = c.clone();
            x.shift_remove(n);
            (*n, x)
        })
        .collect();
    let links = topology::cell_contacts(ids, cells, 1, contacts, seed).unwrap();
    Layout::Static { neighborhoods, members: Some(groups), links: Some(links) }
}

fn members_of(ids: &[NodeId], n: NodeId, cells: usize, seed: u64) -> NodeSet {
    set_of(ids.iter().copied().filter(|m| cell(*m, cells, seed) == cell(n, cells, seed)))
}

// ---- test_cell_membership ----------------------------------------------

#[test]
fn cells_are_not_trivial_in_the_test_cluster() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 1);
    assert_eq!(ids.iter().map(|n| cell(*n, 3, seed)).collect::<FxSet<_>>().len(), 3);
}

#[test]
fn each_node_starts_knowing_only_its_cell() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let sim = Simulator::new(swim_nodes(&ids, 3, seed, 5), 0.02, 0, None);
    for n in &ids {
        let m = &sim.nodes[n].membership;
        let mine = members_of(&ids, *n, 3, seed);
        assert_eq!(*m.live(), mine);
        let mut others = mine.clone();
        others.shift_remove(n);
        assert_eq!(*m.neighbors(), others);
        assert!(m.links().iter().all(|l| !mine.contains(l)));
        assert!(!m.links().is_empty());
        assert_eq!(m.view_len(), mine.len());
    }
}

#[test]
fn bad_cell_counts_and_contacts_are_rejected() {
    let ids = names("n", 6);
    let err = |c: Option<usize>, contacts: usize| {
        let mut s = swim_setup(&ids, 3, 0, contacts, None);
        s.cells = c;
        clusters::swim(s).err()
    };
    assert!(err(Some(0), 5).unwrap().contains("cells must be positive"));
    assert!(err(Some(3), 0).unwrap().contains("contacts must be positive"));
    assert!(err(Some(3), 1).is_none() && err(None, 0).is_none());
    // Static cells reject the same
    assert!(topology::cell_members(&ids, 0, 0).is_err());
    assert!(topology::cell_contacts(&ids, 3, 1, 0, 0).unwrap_err().contains("contacts must be positive"));
}

#[test]
fn directory_options_are_checked_when_a_node_is_built() {
    let ids = names("n", 6);
    for which in ["directory_size", "redirect_size"] {
        let mut s = swim_setup(&ids, 3, 0, 2, None);
        if which == "directory_size" {
            s.options.directory_size = 0;
        } else {
            s.options.redirect_size = 0;
        }
        let f = clusters::swim(s).unwrap();
        let info = NodeInfo { spec: spec("n0", vec![]), incarnation: 1, seed: 0, address: None };
        let e = f(&info).err().expect("rejected");
        assert!(e.contains("directory_size and redirect_size"), "{which}: {e}");
    }
}

#[test]
fn views_stay_inside_cells_and_a_crash_is_detected_by_its_cell_only() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let mut sim = Simulator::new(swim_nodes(&ids, 3, seed, 5), 0.02, 0, None);
    let victim = ids[0];
    sim.crash(victim, 2.0, None);
    sim.run(Some(15.0), false);
    for n in ids.iter().filter(|n| **n != victim) {
        let mut expect = members_of(&ids, *n, 3, seed);
        if cell(victim, 3, seed) == cell(*n, 3, seed) {
            expect.shift_remove(&victim);
        }
        let m = &sim.nodes[n].membership;
        assert_eq!(*m.live(), expect, "{n}");
        assert!(m.view_len() <= members_of(&ids, *n, 3, seed).len());
        assert!(m.neighbors().iter().all(|x| cell(*x, 3, seed) == cell(*n, 3, seed)));
    }
}

#[test]
fn static_cells_are_fixed_groups_that_know_only_their_cell() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let sim = Simulator::new(gossip_nodes(&ids, static_layout(&ids, 3, seed, 5), 3, seed), 0.02, 0, None);
    for n in &ids {
        let m = &sim.nodes[n].membership;
        let mine = members_of(&ids, *n, 3, seed);
        assert_eq!(*m.live(), mine);
        assert_eq!(m.view_len(), mine.len());
        let mut others = mine.clone();
        others.shift_remove(n);
        assert_eq!(*m.neighbors(), others);
        // contacts are not members: not live and not in the view
        assert!(m.links().iter().all(|l| !mine.contains(l) && m.member(*l).is_none()));
    }
}

#[test]
fn cell_members_covers_every_node_once() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 1);
    let groups = topology::cell_members(&ids, 3, seed).unwrap();
    assert_eq!(groups.len(), ids.len());
    for (n, group) in &groups {
        assert!(group.contains(n));
        assert!(group.iter().all(|p| groups[p] == *group));
    }
    let mut distinct: Vec<&NodeSet> = vec![];
    for g in groups.values() {
        if !distinct.contains(&g) {
            distinct.push(g);
        }
    }
    assert_eq!(distinct.len(), 3);
}

#[test]
fn jobs_run_within_their_cell() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    for swim in [true, false] {
        let nodes = if swim {
            swim_nodes(&ids, 3, seed, 5)
        } else {
            gossip_nodes(&ids, static_layout(&ids, 3, seed, 5), 3, seed)
        };
        let mut sim = Simulator::new(nodes, 0.02, 0, None);
        let mut submitted = FxMap::default();
        for (i, n) in ids.iter().enumerate() {
            let j = a100_job(&format!("j{i}"), 2.0);
            submitted.insert(j.job_id, *n);
            sim.submit(j, 1.0 + 0.1 * i as f64, *n);
        }
        sim.run(Some(100.0), true);
        assert_eq!(completed(&sim.result), job_ids((0..12).map(|i| format!("j{i}"))), "swim={swim}");
        for o in &sim.result.observations {
            if let Metric::JobStarted { job_id, worker, .. } = &o.metric {
                assert_eq!(cell(*worker, 3, seed), cell(submitted[job_id], 3, seed), "swim={swim}");
            }
        }
    }
}

#[test]
fn static_cells_link_to_the_cells_the_graph_names() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let links = topology::cell_contacts(&ids, 3, 1, 5, seed).unwrap();
    for n in &ids {
        let mine = cell(*n, 3, seed);
        let linked: FxSet<usize> = cell_links(mine, 3, 1, seed).unwrap().into_iter().collect();
        let reached: FxSet<usize> = links[n].iter().map(|l| cell(*l, 3, seed)).collect();
        assert_eq!(reached, linked, "{n}");
        for other in &reached {
            let have = links[n].iter().filter(|l| cell(**l, 3, seed) == *other).count();
            let size = ids.iter().filter(|m| cell(**m, 3, seed) == *other).count();
            assert_eq!(have, size.min(5));
        }
    }
}

#[test]
fn contacts_option_sets_links_per_cell() {
    let ids = names("n", 18);
    let seed = populated_seed(&ids, 3, 2);
    for layout in ["static", "swim"] {
        let nodes = if layout == "static" {
            gossip_nodes(&ids, static_layout(&ids, 3, seed, 1), 3, seed)
        } else {
            swim_nodes(&ids, 3, seed, 1)
        };
        let sim = Simulator::new(nodes, 0.02, 0, None);
        for n in &ids {
            let mut per: FxMap<usize, usize> = FxMap::default();
            for l in sim.nodes[n].membership.links() {
                *per.entry(cell(*l, 3, seed)).or_default() += 1;
            }
            assert!(!per.is_empty() && per.values().all(|c| *c == 1), "{layout} {n}");
        }
    }
}

#[test]
fn swim_cells_get_the_same_links_as_static_cells_and_never_track_them() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let swim = Simulator::new(swim_nodes(&ids, 3, seed, 5), 0.02, 0, None);
    let stat = Simulator::new(gossip_nodes(&ids, static_layout(&ids, 3, seed, 5), 3, seed), 0.02, 0, None);
    for n in &ids {
        let (a, b) = (&swim.nodes[n].membership, &stat.nodes[n].membership);
        assert_eq!(a.links(), b.links(), "{n}");
        assert!(!a.links().is_empty());
        assert!(a.links().iter().all(|l| !a.live().contains(l) && a.member(*l).is_none()));
    }
}

#[test]
fn joiners_get_contacts_from_the_initial_workers() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let f = clusters::swim(swim_setup(&ids, 3, seed, 5, None)).unwrap();
    let info = NodeInfo { spec: spec("late", vec![]), incarnation: 1, seed: 0, address: None };
    let m = f(&info).unwrap();
    let late = id("late");
    assert!(!m.links().is_empty() && !m.links().contains(&late));
    assert!(m.links().iter().all(|l| ids.contains(l) && cell(*l, 3, seed) != cell(late, 3, seed)));
    // it starts out knowing itself and the initial workers of its own cell only
    assert!(m.live().iter().all(|n| *n == late || (ids.contains(n) && cell(*n, 3, seed) == cell(late, 3, seed))));
}

// ---- test_cell_joins (cluster part) ------------------------------------

const JCELLS: usize = 8;
const JSEED: u64 = 0;

fn joining(initial: &[NodeId], contacts: usize) -> (Simulator, clusters::NodeBuilder) {
    let intro = Some(initial[..2].to_vec());
    let make = || clusters::swim(swim_setup(initial, JCELLS, JSEED, contacts, intro.clone())).unwrap();
    let nodes = gossip_nodes(initial, Layout::Dynamic(make()), JCELLS, JSEED);
    let build = clusters::peer_node(PeerSpec {
        membership: make(),
        dissemination: DisseminationSpec::Gossip { interval: 0.5, max_staleness: 3.0 },
        placement: PlacementKind::Backfill,
        forwarding: Some(forwarding(JCELLS, JSEED)),
        retry_interval: 0.25,
        seed: JSEED,
        lease_seconds: 30.0,
        heartbeats: false,
        beehive: None,
        addresses: Default::default(),
    });
    (Simulator::new(nodes, 0.02, 0, None), build)
}

/// Joiner names `j0..` with their cells, restricted by `pred(cell)`.
fn joiner_names(pred: impl Fn(usize) -> bool) -> Vec<(String, usize)> {
    (0..500)
        .map(|i| format!("j{i}"))
        .map(|n| {
            let c = cell(id(&n), JCELLS, JSEED);
            (n, c)
        })
        .filter(|(_, c)| pred(*c))
        .collect()
}

fn joiner_spec(name: &str) -> torch::types::NodeSpec {
    spec(name, vec![gpu("A100", 1, 80.0)])
}

#[test]
fn the_first_joiner_in_an_empty_cell_forms_it_and_a_later_one_finds_it() {
    let initial = names("n", 6);
    let taken: FxSet<usize> = initial.iter().map(|n| cell(*n, JCELLS, JSEED)).collect();
    let cands = joiner_names(|c| !taken.contains(&c));
    let pair = cands
        .iter()
        .find_map(|(a, ca)| cands.iter().find(|(b, cb)| cb == ca && b != a).map(|(b, _)| (a.clone(), b.clone())))
        .unwrap();
    for (t2, label) in [(6.0, "later"), (2.0, "together")] {
        let (mut sim, build) = joining(&initial, 2);
        sim.add_node(build(&joiner_spec(&pair.0)), 2.0);
        sim.add_node(build(&joiner_spec(&pair.1)), t2);
        sim.run(Some(14.0), false);
        let both = set_of([id(&pair.0), id(&pair.1)]);
        for n in [&pair.0, &pair.1] {
            assert_eq!(*sim.nodes[&id(n)].membership.live(), both, "{label} {n}");
        }
        for n in &initial {
            let live = sim.nodes[n].membership.live();
            assert!(!live.contains(&id(&pair.0)) && !live.contains(&id(&pair.1)), "{label} {n}");
        }
    }
}

#[test]
fn a_joiner_in_a_populated_cell_finds_it_through_the_entry_points_directory() {
    // Stands in for `introducers_know_a_few_initial_workers_of_every_other_cell`:
    // a joiner in a cell that has initial workers, but where neither entry
    // point lives, is redirected to them from the entry point's directory.
    let initial = names("n", 6);
    let entry_cells: FxSet<usize> = initial[..2].iter().map(|n| cell(*n, JCELLS, JSEED)).collect();
    let populated: FxSet<usize> = initial.iter().map(|n| cell(*n, JCELLS, JSEED)).collect();
    let (name, c) = joiner_names(|c| populated.contains(&c) && !entry_cells.contains(&c))
        .into_iter()
        .next()
        .expect("a joiner name");
    let (mut sim, build) = joining(&initial, 2);
    sim.add_node(build(&joiner_spec(&name)), 2.0);
    sim.run(Some(15.0), false);
    let mates: Vec<NodeId> = initial.iter().copied().filter(|n| cell(*n, JCELLS, JSEED) == c).collect();
    let live = sim.nodes[&id(&name)].membership.live().clone();
    for m in &mates {
        assert!(live.contains(m), "{m}");
        assert!(sim.nodes[m].membership.live().contains(&id(&name)), "{m}");
    }
    // other cells never learn of it
    for n in initial.iter().filter(|n| cell(**n, JCELLS, JSEED) != c) {
        assert!(!sim.nodes[n].membership.live().contains(&id(&name)));
    }
}

// ---- test_cell_contacts (cluster part) ---------------------------------

#[test]
fn contacts_that_crash_for_good_are_replaced_by_live_nodes_of_that_cell() {
    let cells = 3;
    let ids = names("n", 18);
    let seed = (0..2000)
        .find(|s| {
            let target = cell_links(cell(ids[0], cells, *s), cells, 1, *s).unwrap()[0];
            ids.iter().filter(|n| cell(**n, cells, *s) == target).count() >= 6
        })
        .unwrap();
    let f = clusters::swim(swim_setup(&ids, cells, seed, 3, None)).unwrap();
    let nodes = gossip_nodes(&ids, Layout::Dynamic(f), cells, seed);
    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    let victim = ids[0];
    let target = cell_links(cell(victim, cells, seed), cells, 1, seed).unwrap()[0];
    let links = |sim: &Simulator| sim.nodes[&victim].membership.links().clone();
    let original: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n, cells, seed) == target).collect();
    let other: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n, cells, seed) != target).collect();
    assert_eq!(original.len(), 3);
    for n in &original {
        sim.crash(*n, 1.0, None);
    }
    sim.run(Some(40.0), false);
    let now: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n, cells, seed) == target).collect();
    assert_eq!(now.len(), 3);
    assert!(now.iter().all(|n| !original.contains(n)));
    let still: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n, cells, seed) != target).collect();
    assert_eq!(still, other);
}

#[test]
fn a_cell_formed_by_joiners_becomes_reachable_from_the_cells_that_link_to_it() {
    let initial = names("n", 6);
    let populated: FxSet<usize> = initial.iter().map(|n| cell(*n, JCELLS, JSEED)).collect();
    let linked = |c: usize| -> FxSet<usize> { cell_links(c, JCELLS, 1, JSEED).unwrap().into_iter().collect() };
    let (joiner, new_cell) =
        joiner_names(|c| !populated.contains(&c) && linked(c).iter().any(|l| populated.contains(l)))
            .into_iter()
            .next()
            .expect("a joiner name");
    let (mut sim, build) = joining(&initial, 2);
    sim.add_node(build(&joiner_spec(&joiner)), 2.0);
    sim.run(Some(60.0), false);
    let neighbors: Vec<NodeId> =
        initial.iter().copied().filter(|n| linked(new_cell).contains(&cell(*n, JCELLS, JSEED))).collect();
    assert!(!neighbors.is_empty());
    for n in &neighbors {
        assert!(sim.nodes[n].membership.links().contains(&id(&joiner)), "{n}");
    }
    let reached: FxSet<usize> =
        sim.nodes[&id(&joiner)].membership.links().iter().map(|n| cell(*n, JCELLS, JSEED)).collect();
    let want: FxSet<usize> = linked(new_cell).into_iter().filter(|c| populated.contains(c)).collect();
    assert_eq!(reached, want);
}

#[test]
fn a_cell_run_is_deterministic() {
    let ids = names("n", 12);
    let seed = populated_seed(&ids, 3, 3);
    let run = || {
        let mut sim = Simulator::new(swim_nodes(&ids, 3, seed, 2), 0.02, 3, None);
        sim.crash(ids[1], 2.0, Some(8.0));
        sim.run(Some(20.0), false);
        ids.iter()
            .map(|n| (sim.nodes[n].membership.view_version(), sim.nodes[n].membership.links().len()))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

// ---- test_coordinator_membership (cluster part) ------------------------

fn registry_opts() -> CentralizedOptions {
    CentralizedOptions { membership: CentralizedMembership::Registry, ..Default::default() }
}

fn registry_sim(count: usize) -> Simulator {
    let specs: Vec<_> = (0..count).map(|i| spec(&format!("w{i}"), vec![gpu("A100", 1, 80.0)])).collect();
    Simulator::new(clusters::centralized(&specs, PlacementKind::Backfill, &registry_opts()).unwrap(), 0.02, 0, None)
}

fn started(sim: &Simulator) -> Vec<(String, String)> {
    sim.result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobStarted { job_id, worker, .. } => Some((job_id.name().to_string(), worker.name().to_string())),
            _ => None,
        })
        .collect()
}

#[test]
fn dead_busy_worker_is_noticed_by_its_lease() {
    let mut sim = registry_sim(3);
    for i in 0..3 {
        sim.submit(a100_job(&format!("j{i}"), 10.0), 1.0, id("coordinator"));
    }
    sim.crash(id("w1"), 2.0, None);
    sim.run(Some(200.0), true);
    let interrupted: Vec<_> = sim
        .result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobInterrupted { worker, reason, .. } => Some((worker.name().to_string(), reason.to_string())),
            _ => None,
        })
        .collect();
    assert_eq!(interrupted, vec![("w1".to_string(), "member dead".to_string())]);
    assert_eq!(sim.result.messages.get(MsgKind::Heartbeat), 0);
    assert_eq!(completed(&sim.result).len(), 3);
}

#[test]
fn dead_idle_worker_receives_no_placements() {
    let mut sim = registry_sim(3);
    sim.crash(id("w0"), 0.5, None);
    sim.submit(a100_job("j", 1.0), 5.0, id("coordinator"));
    sim.run(Some(200.0), true);
    let s = started(&sim);
    assert_eq!(s.len(), 1);
    assert_ne!(s[0].1, "w0");
    assert_eq!(sim.result.messages.get(MsgKind::ReserveRequest), 1);
}

#[test]
fn lost_boot_report_is_repaired_and_a_joiner_gets_work() {
    let mut sim = registry_sim(1);
    // Both the boot report and the one after registering are lost.
    let mut kinds = FxSet::default();
    kinds.insert("StatusPush");
    sim.losses.push(MessageLoss { end: Some(0.5), kinds: Some(kinds), ..Default::default() });
    let build = clusters::centralized_worker(&registry_opts());
    sim.add_node(build(&spec("late", vec![gpu("L40", 1, 48.0)])), 2.0);
    sim.submit(a100_job("a", 1.0), 1.0, id("coordinator"));
    sim.submit(job("l", 1, 40.0, &[("L40", 1.0)]), 3.0, id("coordinator"));
    sim.run(Some(100.0), true);
    let workers: FxMap<String, String> = started(&sim).into_iter().collect();
    assert_eq!(workers.len(), 2);
    assert_eq!(workers["a"], "w0");
    assert_eq!(workers["l"], "late");
    assert_eq!(sim.result.dropped.get(MsgKind::StatusPush), 2);
}

#[test]
fn a_leaving_registry_worker_is_forgotten_and_gets_no_more_work() {
    let mut sim = registry_sim(2);
    sim.leave(id("w0"), 1.0, 1.0);
    for i in 0..4 {
        sim.submit(a100_job(&format!("j{i}"), 2.0), 5.0 + i as f64, id("coordinator"));
    }
    sim.run(Some(200.0), true);
    assert_eq!(completed(&sim.result).len(), 4);
    assert!(started(&sim).iter().all(|(_, w)| w == "w1"));
}

#[test]
fn a_registry_worker_that_restarts_is_registered_again() {
    let mut sim = registry_sim(2);
    sim.crash(id("w0"), 2.0, Some(10.0));
    for i in 0..6 {
        sim.submit(a100_job(&format!("j{i}"), 3.0), 14.0, id("coordinator"));
    }
    sim.run(Some(200.0), true);
    assert_eq!(completed(&sim.result).len(), 6);
    assert!(started(&sim).iter().any(|(_, w)| w == "w0"));
}
