//! End-to-end port of test_cell_forwarding.py: jobs crossing from cell to cell.

mod common;

use common::*;
use torch::clusters::{
    self, BeehiveOptions, DisseminationSpec, ForwardingSpec, Layout, PeerOptions, PlacementKind, SwimSetup, TopologyKind,
};
use torch::types::ids::NodeId;
use torch::types::metrics::Metric;
use torch::scenarios::{Crash, Scenario};
use torch::runtime::sim::{SimResult, Simulator};
use torch::topology::{self, cell_of};
use torch::types::NodeSpec;

const CELLS: usize = 3;
fn seed() -> u64 {
    (0..1000)
        .find(|s| {
            (0..CELLS).all(|c| (0..12).filter(|i| cell_of(id(&format!("n{i}")), CELLS, *s).unwrap() == c).count() >= 3)
        })
        .expect("a seed with three populated cells")
}

fn all() -> Vec<NodeId> {
    (0..12).map(|i| id(&format!("n{i}"))).collect()
}

fn cell(n: NodeId) -> usize {
    cell_of(n, CELLS, seed()).unwrap()
}

fn in_cell(index: usize) -> Vec<NodeId> {
    all().into_iter().filter(|n| cell(*n) == index).collect()
}

fn target() -> NodeId {
    in_cell(1)[0]
}

fn submitter() -> NodeId {
    in_cell(0)[0]
}

fn workers() -> Vec<NodeSpec> {
    all()
        .into_iter()
        .map(|n| spec(n.name(), vec![gpu(if n == target() { "H100" } else { "A100" }, 1, 80.0)]))
        .collect()
}

struct Config {
    design: &'static str,
    swim: bool,
    contacts: usize,
    /// None: the design's default.
    cell_hops: Option<Option<usize>>,
    at: f64,
}

fn config(design: &'static str, swim: bool) -> Config {
    Config { design, swim, contacts: 5, cell_hops: None, at: 2.0 }
}

fn nodes_for(c: &Config) -> Vec<torch::node::Node> {
    let specs = workers();
    let ids = node_ids(&specs);
    let default_hops = clusters::default_cell_hops(c.design);
    let hops = c.cell_hops.unwrap_or(Some(default_hops));
    let layout = if c.swim {
        let mut s = SwimSetup::new(TopologyKind::FullMesh, None, ids.clone());
        s.cells = Some(CELLS);
        s.cell_seed = seed();
        s.contacts = c.contacts;
        s.options.period = 0.4;
        Layout::Dynamic(clusters::swim(s).unwrap())
    } else {
        let groups = topology::cell_members(&ids, CELLS, seed()).unwrap();
        let neighborhoods = groups
            .iter()
            .map(|(n, cell)| {
                let mut x = cell.clone();
                x.shift_remove(n);
                (*n, x)
            })
            .collect();
        let links = topology::cell_contacts(&ids, CELLS, 1, c.contacts, seed()).unwrap();
        Layout::Static { neighborhoods, members: Some(groups), links: Some(links) }
    };
    let forwarding = ForwardingSpec::Cells { cells: CELLS, seed: seed(), hops, hold: 0.0, jitter: 0.0 };
    let opts = PeerOptions::new(PlacementKind::Strict, Some(forwarding), 0.25, seed());
    match c.design {
        "gossip" => clusters::gossip(&specs, layout, &opts, 0.5, 3.0),
        "periodic" => clusters::periodic(&specs, layout, &opts, 0.5, 3.0),
        "sampling" => clusters::sampling(&specs, layout, &opts, 3, 1.0),
        "beehive" => clusters::beehive(
            &specs,
            layout,
            &opts,
            BeehiveOptions { cells: Some(CELLS), cell_seed: seed(), cell_hops: hops, ..Default::default() },
        ),
        d => panic!("{d}"),
    }
    .unwrap()
}

fn run(c: &Config, crashes: &[NodeId]) -> (SimResult, Simulator) {
    let mut sim = Simulator::new(nodes_for(c), 0.02, 0, None);
    if !crashes.is_empty() {
        let list = crashes.iter().map(|n| Crash::new(*n, 0.5, None).unwrap()).collect();
        sim.apply(&Scenario::new(list, None, vec![], vec![], vec![], vec![]).unwrap(), None, 2.0).unwrap();
    }
    sim.submit(job("j", 1, 40.0, &[("H100", 2.0)]), c.at, submitter());
    sim.run(Some(300.0), true);
    let result = std::mem::take(&mut sim.result);
    (result, sim)
}

fn forwards(result: &SimResult) -> (usize, usize) {
    let moves: Vec<(usize, usize)> = result
        .observations
        .iter()
        .filter_map(|o| match &o.metric {
            Metric::JobForwarded { to, .. } => Some((cell(o.node_id), cell(*to))),
            _ => None,
        })
        .collect();
    (moves.iter().filter(|(a, b)| a == b).count(), moves.iter().filter(|(a, b)| a != b).count())
}

#[test]
fn the_fixture_has_the_cells_the_tests_need() {
    for c in 0..CELLS {
        assert!(in_cell(c).len() >= 2, "cell {c}");
    }
    assert_ne!(cell(submitter()), cell(target()));
}

#[test]
fn a_job_that_fits_only_in_another_cell_gets_there() {
    for swim in [false, true] {
        for design in ["gossip", "periodic", "sampling", "beehive"] {
            let (result, _) = run(&config(design, swim), &[]);
            assert_eq!(completed(&result), job_ids(["j".to_string()]), "{design} swim={swim}");
            assert!(started_on(&result, "j").contains(&target()), "{design} swim={swim}");
        }
    }
}

#[test]
fn a_job_gets_past_dead_contacts() {
    // Almost every contact is down, so most handoffs go unanswered. The
    // scheduler gives up on each and the next lap tries another contact.
    let mut down = in_cell(2);
    down.extend(in_cell(1).into_iter().skip(1));
    assert!(!down.contains(&target()) && down.len() > 4);
    for swim in [false, true] {
        let mut c = config("gossip", swim);
        c.contacts = 6; // everyone links to TARGET
        c.at = if swim { 0.6 } else { 2.0 }; // SWIM drops dead contacts after a while
        let (result, _) = run(&c, &down);
        assert_eq!(completed(&result), job_ids(["j".to_string()]), "swim={swim}");
        assert!(started_on(&result, "j").contains(&target()));
        assert!(result.lost_jobs.is_empty());
        let abandoned_down = result.observations.iter().any(
            |o| matches!(&o.metric, Metric::RequestAbandoned { to, .. } if down.contains(to)),
        );
        assert!(abandoned_down, "the failure path really ran (swim={swim})");
    }
}

#[test]
fn gossip_and_periodic_only_ever_forward_across_cells() {
    for design in ["gossip", "periodic"] {
        let (result, _) = run(&config(design, false), &[]);
        let (within, across) = forwards(&result);
        assert_eq!(within, 0);
        assert!(across > 0);
        assert_eq!(completed(&result), job_ids(["j".to_string()]));
    }
}

#[test]
fn sampling_tries_a_few_cell_mates_and_cell_hops_changes_how_many() {
    let within = |hops: Option<Option<usize>>| {
        let mut c = config("sampling", false);
        c.cell_hops = hops;
        forwards(&run(&c, &[]).0).0
    };
    let (few, whole, none) = (within(None), within(Some(None)), within(Some(Some(0))));
    assert!(none == 0 && 0 < few && few <= whole, "none={none} few={few} whole={whole}");
}

#[test]
fn beehive_with_no_cell_hops_forwards_only_across_cells_and_still_arrives() {
    let mut c = config("beehive", false);
    c.cell_hops = Some(Some(0));
    let (result, _) = run(&c, &[]);
    let (within, across) = forwards(&result);
    assert_eq!(within, 0);
    assert!(across > 0);
    assert!(started_on(&result, "j").contains(&target()));
}

#[test]
fn cell_forwarding_policies_match_the_defaults() {
    // ring_in_cells: hops 0 -> no within policy; defaults per design.
    assert_eq!(clusters::default_cell_hops("gossip"), 0);
    assert_eq!(clusters::default_cell_hops("periodic"), 0);
    assert_eq!(clusters::default_cell_hops("sampling"), 2);
    assert_eq!(clusters::default_cell_hops("beehive"), 2);
    let _ = DisseminationSpec::Sampling { sample_size: 1, probe_timeout: 1.0 };
}
