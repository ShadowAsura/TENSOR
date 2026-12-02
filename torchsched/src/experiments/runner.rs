//! Reusable experiment execution and aggregation for seeded scheduling runs.

use std::collections::BTreeMap;
use std::sync::Arc;

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};

use crate::clusters::{
    self, BeehiveOptions, CellTopology, CentralizedMembership, CentralizedOptions, ForwardingSpec, Layout,
    NodeBuilder, PeerOptions, PlacementKind, SwimSetup, TopologyKind,
};
use crate::forwarding::cells::DEFAULT_CELL_HOPS;
use crate::types::ids::{JobId, NodeId};
use crate::types::metrics::Metric;
use crate::node::Node;
use crate::scenarios::Scenario;
use crate::runtime::sim::{ServiceModel, Simulator};
use crate::topology;
use crate::types::{GpuGroup, NodeSpec};
use crate::util::{FxMap, FxSet};
use crate::workloads::{
    heterogeneous_workload, ingress_order, load_trace, mean_gpu_seconds, poisson_workload, Arrivals, Replay, FLEET,
    FLEET_NODE_GPUS, PROFILES,
};

pub const DESIGNS: [&str; 6] = ["centralized", "global-gossip", "gossip", "periodic", "sampling", "beehive"];
/// Each runs its base design (the name after "cells-") inside linked cells.
pub const CELL_DESIGNS: [&str; 4] = ["cells-gossip", "cells-periodic", "cells-sampling", "cells-beehive"];
pub const GLOBAL_PERIODIC: &str = "global-periodic";
/// Designs whose neighborhood is every other node.
pub const FULL_MESH_DESIGNS: [&str; 2] = ["global-gossip", GLOBAL_PERIODIC];
pub const ALL_DESIGNS: [&str; 11] = [
    "centralized",
    "global-gossip",
    "gossip",
    "periodic",
    "sampling",
    "beehive",
    "cells-gossip",
    "cells-periodic",
    "cells-sampling",
    "cells-beehive",
    GLOBAL_PERIODIC,
];
pub const PLACEMENTS: [&str; 4] = ["strict", "backfill", "sia", "fastest"];
pub const DEFAULT_PLACEMENTS: [&str; 2] = ["strict", "backfill"];
/// "dynamic" is SWIM for peer-to-peer designs and the registry for centralized.
pub const MEMBERSHIPS: [&str; 2] = ["static", "dynamic"];

/// The concrete membership a design runs for `static` or `dynamic`.
pub fn membership_for(design: &str, membership: &str) -> Result<&'static str, String> {
    match membership {
        "static" => Ok("static"),
        "dynamic" => Ok(if design == "centralized" { "registry" } else { "swim" }),
        _ => Err(format!("unknown membership {membership:?}")),
    }
}

/// CLI spelling -> Setup field.
pub fn sweep_parameter(name: &str) -> Option<&'static str> {
    Some(match name {
        "interval" => "interval",
        "max-staleness" | "staleness" => "max_staleness",
        "sample-size" => "sample_size",
        "radius" => "radius",
        "forward-hold" => "forward_hold",
        "forward-jitter" => "forward_jitter",
        "nodes" => "nodes",
        "arrival-rate" => "arrival_rate",
        "load" => "load",
        "jobs" => "jobs",
        "latency" => "latency",
        "service-event" => "service_event",
        "service-status" => "service_status",
        "cell-size" => "cell_size",
        "contacts" => "contacts",
        "cell-hops" => "cell_hops",
        "inner-radius" => "inner_radius",
        _ => return None,
    })
}

pub fn is_integer_parameter(parameter: &str) -> bool {
    matches!(parameter, "radius" | "sample_size" | "nodes" | "jobs" | "cell_size" | "contacts" | "cell_hops" | "inner_radius")
}

fn is_cell_design(d: &str) -> bool {
    CELL_DESIGNS.contains(&d)
}

/// Whether a sweep parameter means anything for a design.
pub fn parameter_applies(parameter: &str, design: &str) -> bool {
    let gossipy = ["global-gossip", GLOBAL_PERIODIC, "gossip", "periodic", "cells-gossip", "cells-periodic"];
    let forwarding = [
        "global-gossip",
        GLOBAL_PERIODIC,
        "gossip",
        "periodic",
        "sampling",
        "cells-gossip",
        "cells-periodic",
        "cells-sampling",
    ];
    match parameter {
        "interval" | "max_staleness" => gossipy.contains(&design),
        "sample_size" => matches!(design, "sampling" | "cells-sampling"),
        "radius" => matches!(design, "gossip" | "periodic" | "sampling" | "beehive") || is_cell_design(design),
        "forward_hold" | "forward_jitter" => forwarding.contains(&design),
        "nodes" | "arrival_rate" | "load" | "jobs" | "latency" | "service_event" | "service_status" => {
            ALL_DESIGNS.contains(&design)
        }
        "cell_size" | "contacts" | "cell_hops" | "inner_radius" => is_cell_design(design),
        _ => false,
    }
}

pub fn known_parameter(parameter: &str) -> bool {
    ALL_DESIGNS.iter().any(|d| parameter_applies(parameter, d))
}

/// Workload, cluster, network, and protocol settings shared by cases.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Setup {
    pub jobs: usize,
    pub arrival_rate: f64,
    /// Offered load as a share of the cluster's GPU capacity. When set,
    /// `arrival_rate` and `jobs` follow from it (see [`Setup::apply_load`]).
    pub load: Option<f64>,
    /// Seconds of arrivals to generate when `load` is set.
    pub duration: f64,
    /// Jobs arriving before this many seconds are run but not measured.
    pub warmup: f64,
    pub l40_nodes: usize,
    pub a100_nodes: usize,
    /// Cluster size of the "trace" workload, split over `FLEET` by share.
    pub fleet_nodes: usize,
    /// The trace file of the "trace" workload.
    pub trace: String,
    /// "poisson" or "full": see [`Arrivals`].
    pub trace_arrivals: String,
    /// Speed gained each time a model is split over twice as many GPUs.
    pub parallel_speedup: f64,
    pub latency: f64,
    pub interval: f64,
    pub max_staleness: f64,
    pub retry_interval: f64,
    pub radius: usize,
    pub sample_size: usize,
    /// Cell designs: about `cell_size` nodes per cell.
    pub cell_size: usize,
    /// Links each node keeps into every cell its own cell links to.
    pub contacts: usize,
    /// Nodes of its cell a job visits before leaving. `None`: the design's default.
    pub cell_hops: Option<usize>,
    /// Neighbors inside a cell: "full" or "ring".
    pub cell_topology: String,
    /// Ring radius inside a cell, when `cell_topology` is "ring".
    pub inner_radius: usize,
    pub forward_hold: f64,
    pub forward_jitter: f64,
    /// When sweeping `nodes`, scale `jobs` and `arrival_rate` with the cluster.
    pub scale_load: bool,
    pub service_event: f64,
    pub service_status: f64,
    pub time_limit: f64,
    pub workload: String,
}

impl Default for Setup {
    fn default() -> Self {
        Setup {
            jobs: 100,
            arrival_rate: 5.0,
            load: None,
            duration: 120.0,
            warmup: 0.0,
            l40_nodes: 6,
            a100_nodes: 6,
            fleet_nodes: 12,
            trace: String::new(),
            trace_arrivals: "poisson".into(),
            parallel_speedup: 1.8,
            latency: 0.02,
            interval: 0.5,
            max_staleness: 3.0,
            retry_interval: 0.25,
            radius: 1,
            sample_size: 2,
            cell_size: 8,
            contacts: 5,
            cell_hops: None,
            cell_topology: "full".into(),
            inner_radius: 1,
            forward_hold: 0.0,
            forward_jitter: 0.0,
            scale_load: false,
            service_event: 0.0,
            service_status: 0.0,
            time_limit: 10_000.0,
            workload: "legacy".into(),
        }
    }
}

impl Setup {
    pub fn validate(&self) -> Result<(), String> {
        if !["legacy", "heterogeneous", "trace"].contains(&self.workload.as_str()) {
            return Err(format!("unknown workload {:?}", self.workload));
        }
        if self.jobs < 1 {
            return Err("jobs must be positive".into());
        }
        if self.arrival_rate <= 0.0 {
            return Err("arrival_rate must be positive".into());
        }
        if self.nodes() < 1 {
            return Err("the cluster needs at least one worker".into());
        }
        if self.traced() {
            if self.trace.is_empty() || self.load.is_none() {
                return Err("the trace workload needs a trace file and a load".into());
            }
            Arrivals::parse(&self.trace_arrivals)?;
            if !(1.0..=2.0).contains(&self.parallel_speedup) {
                return Err("parallel_speedup must be between 1 and 2".into());
            }
        } else {
            let specs = self.specs();
            let groups: Vec<&GpuGroup> = specs.iter().flat_map(|s| s.gpus.iter()).collect();
            for (gpu_count, min_vram, _, _) in PROFILES {
                if !groups.iter().any(|g| gpu_count <= g.count && min_vram <= g.vram_gb) {
                    return Err("the cluster cannot run every workload profile".into());
                }
            }
        }
        for v in [
            self.arrival_rate,
            self.latency,
            self.interval,
            self.max_staleness,
            self.retry_interval,
            self.time_limit,
        ] {
            if !v.is_finite() {
                return Err("experiment settings must be finite".into());
            }
        }
        if self.latency < 0.0 {
            return Err("latency must be nonnegative".into());
        }
        for (name, v) in [("interval", self.interval), ("retry_interval", self.retry_interval), ("time_limit", self.time_limit)] {
            if v <= 0.0 {
                return Err(format!("{name} must be positive"));
            }
        }
        if self.max_staleness < 0.0 {
            return Err("max_staleness must be nonnegative".into());
        }
        if self.radius < 1 {
            return Err("radius must be positive".into());
        }
        if !self.forward_hold.is_finite() || self.forward_hold < 0.0 {
            return Err("forward_hold must be finite and nonnegative".into());
        }
        if self.service_event < 0.0 || self.service_status < 0.0 {
            return Err("service times must be nonnegative".into());
        }
        if !(self.service_event + self.service_status).is_finite() {
            return Err("service times must be finite".into());
        }
        if !(0.0..=1.0).contains(&self.forward_jitter) {
            return Err("forward_jitter must be between 0 and 1".into());
        }
        if self.sample_size < 1 {
            return Err("sample_size must be at least 1".into());
        }
        if self.cell_size < 1 {
            return Err("cell_size must be at least 1".into());
        }
        if self.contacts < 1 {
            return Err("contacts must be at least 1".into());
        }
        if self.load.is_some_and(|l| !(l > 0.0 && l.is_finite())) {
            return Err("load must be positive and finite".into());
        }
        if !(self.duration > 0.0 && self.duration.is_finite()) {
            return Err("duration must be positive and finite".into());
        }
        if !(self.warmup >= 0.0 && self.warmup.is_finite()) {
            return Err("warmup must be finite and nonnegative".into());
        }
        if self.load.is_some() && self.warmup >= self.duration {
            return Err("warmup must be shorter than duration".into());
        }
        if self.inner_radius < 1 {
            return Err("inner_radius must be at least 1".into());
        }
        CellTopology::parse(&self.cell_topology, self.inner_radius)?;
        Ok(())
    }

    /// With `load` set, derive `arrival_rate` from the cluster's GPUs and
    /// the job mix, and `jobs` from `duration`. The load is nominal: for the
    /// two-type workloads it assumes work splits over GPU types in proportion
    /// to their numbers. A trace derives them from its own requests instead
    /// (see [`Setup::replay`]).
    pub fn apply_load(&mut self) {
        let Some(load) = self.load else { return };
        if self.traced() {
            return;
        }
        let specs = self.specs();
        let gpus: u32 = specs.iter().map(|s| s.gpu_count()).sum();
        let a100: u32 = specs[self.l40_nodes..].iter().map(|s| s.gpu_count()).sum();
        let per_job = mean_gpu_seconds(self.workload == "heterogeneous", a100 as f64 / gpus as f64);
        self.arrival_rate = load * gpus as f64 / per_job;
        self.jobs = ((self.arrival_rate * self.duration).round() as usize).max(1);
    }

    /// Nodes of its cell a cell design passes a job to before it leaves.
    pub fn hops_in_cell(&self, design: &str) -> usize {
        self.cell_hops
            .unwrap_or_else(|| self.inner_topology().default_hops(design.strip_prefix("cells-").unwrap_or(design)))
    }

    /// The topology inside each cell (the setup must be valid).
    pub fn inner_topology(&self) -> CellTopology {
        CellTopology::parse(&self.cell_topology, self.inner_radius).expect("validated cell topology")
    }

    /// How many cells the cell designs split the cluster into.
    pub fn cells(&self) -> usize {
        let n = self.nodes() as f64 / self.cell_size as f64;
        (n.round_ties_even() as usize).max(1)
    }

    pub fn nodes(&self) -> usize {
        if self.traced() {
            self.fleet_nodes
        } else {
            self.l40_nodes + self.a100_nodes
        }
    }

    pub fn traced(&self) -> bool {
        self.workload == "trace"
    }

    /// How the trace is replayed (the setup must be valid and traced).
    pub fn replay(&self) -> Replay {
        Replay {
            nodes: fleet_counts(self.fleet_nodes),
            speedup: self.parallel_speedup,
            load: self.load.expect("a trace has a load"),
            duration: self.duration,
            arrivals: Arrivals::parse(&self.trace_arrivals).expect("validated arrivals"),
        }
    }

    /// The cluster's workers.
    pub fn specs(&self) -> Vec<NodeSpec> {
        if self.traced() {
            fleet_cluster(self.fleet_nodes)
        } else {
            cluster(self.l40_nodes, self.a100_nodes)
        }
    }
}

// Silence the unused import when DEFAULT_CELL_HOPS is only used in docs.
const _: &[(&str, usize); 4] = &DEFAULT_CELL_HOPS;

/// A swept value: integer parameters stay integers in the output.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum SweepValue {
    Int(i64),
    Float(f64),
}

impl SweepValue {
    pub fn for_parameter(parameter: &str, v: f64) -> SweepValue {
        if is_integer_parameter(parameter) {
            SweepValue::Int(v as i64)
        } else {
            SweepValue::Float(v)
        }
    }
    pub fn as_f64(self) -> f64 {
        match self {
            SweepValue::Int(i) => i as f64,
            SweepValue::Float(f) => f,
        }
    }
}

/// One design/configuration point. Seeds pair workloads across cases.
#[derive(Clone, Debug)]
pub struct Case {
    pub design: String,
    pub placement: String,
    /// "static", "swim" or "registry".
    pub membership: String,
    /// "baseline" or the Setup field being varied.
    pub sweep: String,
    pub value: Option<SweepValue>,
    pub setup: Setup,
}

/// The standard experiment cluster: L40 nodes first, then A100 nodes.
pub fn cluster(l40_nodes: usize, a100_nodes: usize) -> Vec<NodeSpec> {
    let mut out = Vec::new();
    for (gpu_type, count, vram) in [("L40", l40_nodes, 48.0), ("A100", a100_nodes, 80.0)] {
        for i in 0..count {
            let group = GpuGroup::new(crate::types::ids::GpuType::new(gpu_type), 2, vram).expect("valid group");
            out.push(
                NodeSpec::checked(NodeId::new(&format!("{}-{}", gpu_type.to_lowercase(), i + 1)), vec![group])
                    .expect("valid spec"),
            );
        }
    }
    out
}

/// How many of `nodes` each `FLEET` model gets: its share, with the leftover
/// nodes going to the largest remainders.
pub fn fleet_counts(nodes: usize) -> [usize; 6] {
    let exact = FLEET.map(|m| m.share * nodes as f64);
    let mut counts = exact.map(|x| (x + 1e-9) as usize);
    let mut by_remainder: Vec<usize> = (0..FLEET.len()).collect();
    by_remainder.sort_by(|&a, &b| (exact[b] - counts[b] as f64).total_cmp(&(exact[a] - counts[a] as f64)));
    let left = nodes - counts.iter().sum::<usize>();
    for &i in by_remainder.iter().take(left) {
        counts[i] += 1;
    }
    counts
}

/// The six-type cluster: `FLEET_NODE_GPUS`-GPU nodes named like "t4-1".
pub fn fleet_cluster(nodes: usize) -> Vec<NodeSpec> {
    let mut out = Vec::with_capacity(nodes);
    for (m, count) in FLEET.iter().zip(fleet_counts(nodes)) {
        for i in 0..count {
            let gpu_type = crate::types::ids::GpuType::new(m.name);
            let group = GpuGroup::new(gpu_type, FLEET_NODE_GPUS, m.vram_gb).expect("valid group");
            let name = format!("{}-{}", m.name.to_lowercase(), i + 1);
            out.push(NodeSpec::checked(NodeId::new(&name), vec![group]).expect("valid spec"));
        }
    }
    out
}

/// A cluster ready to simulate, plus the builder for nodes that join later
/// (only with dynamic membership).
pub struct Built {
    pub nodes: Vec<Node>,
    pub joiner: Option<NodeBuilder>,
}

fn placement_kind(name: &str) -> PlacementKind {
    match name {
        "sia" => PlacementKind::Sia,
        "fastest" => PlacementKind::Fastest,
        "backfill" => PlacementKind::Backfill,
        _ => PlacementKind::Strict,
    }
}

/// Build a case's nodes, using ring forwarding for peer-to-peer designs.
///
/// Static membership uses a fixed ring with shortcuts (or a full mesh)
/// in the hashed order of [`topology::ring_order`]. SWIM uses a stable ring over the live members
/// (or a full mesh), with ring forwarding in the same hashed order; every
/// node starts knowing the cluster. The cell designs split the cluster into
/// `setup.cells()` cells, each a full mesh or a ring of its own
/// (`setup.cell_topology`; with its own SWIM, if dynamic), linked through a few contacts per neighboring cell.
pub fn build_nodes(case: &Case, seed: u64) -> Result<Built, String> {
    let setup = &case.setup;
    let specs = setup.specs();
    let placement = placement_kind(&case.placement);
    if case.design == "centralized" {
        let membership = match case.membership.as_str() {
            "static" => CentralizedMembership::Static,
            "registry" => CentralizedMembership::Registry,
            m => return Err(format!("unknown centralized membership {m:?}")),
        };
        let opts = CentralizedOptions { seed, membership, ..CentralizedOptions::default() };
        let joiner =
            if membership == CentralizedMembership::Registry { Some(clusters::centralized_worker(&opts)) } else { None };
        return Ok(Built { nodes: clusters::centralized(&specs, placement, &opts)?, joiner });
    }

    let ids: Vec<NodeId> = specs.iter().map(|s| s.node_id).collect();
    let base = case.design.strip_prefix("cells-").unwrap_or(&case.design);
    let celled = is_cell_design(&case.design);
    let cells = setup.cells();
    let hops = if celled { Some(setup.hops_in_cell(&case.design)) } else { None };
    let (hold, jitter) = (setup.forward_hold, setup.forward_jitter);
    let cell_fwd = ForwardingSpec::Cells { cells, seed, hops, hold, jitter };
    let (layout, forwarding) = if celled && case.membership == "swim" {
        let mut s = SwimSetup::new(setup.inner_topology().policy(seed), None, ids.clone());
        s.cells = Some(cells);
        s.cell_seed = seed;
        s.cell_radius = setup.radius;
        s.contacts = setup.contacts;
        (Layout::Dynamic(clusters::swim(s)?), cell_fwd)
    } else if celled && case.membership == "static" {
        let groups = topology::cell_members(&ids, cells, seed)?;
        let neighborhoods = setup.inner_topology().neighborhoods(&groups, seed)?;
        let links = topology::cell_contacts(&ids, cells, setup.radius, setup.contacts, seed)?;
        (Layout::Static { neighborhoods, members: Some(groups), links: Some(links) }, cell_fwd)
    } else if case.membership == "swim" {
        let topo = if FULL_MESH_DESIGNS.contains(&case.design.as_str()) {
            TopologyKind::FullMesh
        } else {
            TopologyKind::StableRing { radius: setup.radius, seed }
        };
        let s = SwimSetup::new(topo, Some(ids[..1.min(ids.len())].to_vec()), ids.clone());
        (
            Layout::Dynamic(clusters::swim(s)?),
            ForwardingSpec::Ring { order: None, seed, hold, jitter },
        )
    } else if case.membership == "static" {
        // Hashed, as with SWIM: the configured order groups nodes by GPU type,
        // which would make a job walk past every node of the wrong type.
        let order = topology::ring_order(ids.iter().copied(), seed);
        let neighborhoods = if FULL_MESH_DESIGNS.contains(&case.design.as_str()) {
            topology::full_mesh(&ids)
        } else {
            topology::ring_with_shortcuts(&order, setup.radius, seed)?
        };
        (
            Layout::Static { neighborhoods, members: None, links: None },
            ForwardingSpec::Ring { order: Some(order), seed, hold, jitter },
        )
    } else {
        return Err(format!("{} cannot use {:?} membership", case.design, case.membership));
    };
    let dynamic = matches!(layout, Layout::Dynamic(_));
    let options = PeerOptions::new(placement, Some(forwarding), setup.retry_interval, seed);
    let dissemination = match base {
        "beehive" => {
            let mut b = BeehiveOptions { retry_interval: setup.retry_interval, cell_seed: seed, ..Default::default() };
            if celled {
                b.cells = Some(cells);
                b.cell_hops = hops;
            }
            let (nodes, build) = clusters::peer_to_peer(
                &specs,
                layout,
                &PeerOptions { placement: PlacementKind::Strict, forwarding: None, ..options },
                clusters::DisseminationSpec::Sampling { sample_size: 1, probe_timeout: 1.0 },
                Some(b),
            )?;
            return Ok(Built { nodes, joiner: dynamic.then(|| expecting(build)) });
        }
        "sampling" => clusters::DisseminationSpec::Sampling { sample_size: setup.sample_size, probe_timeout: 1.0 },
        "global-gossip" | "gossip" => {
            clusters::DisseminationSpec::Gossip { interval: setup.interval, max_staleness: setup.max_staleness }
        }
        "periodic" | GLOBAL_PERIODIC => {
            clusters::DisseminationSpec::Periodic { interval: setup.interval, max_staleness: setup.max_staleness }
        }
        _ => return Err(format!("unknown design {:?}", case.design)),
    };
    let (nodes, build) = clusters::peer_to_peer(&specs, layout, &options, dissemination, None)?;
    Ok(Built { nodes, joiner: dynamic.then(|| expecting(build)) })
}

fn expecting(build: Rc<dyn Fn(&NodeSpec) -> Result<Node, String>>) -> NodeBuilder {
    Rc::new(move |spec| build(spec).expect("building a joining node"))
}

use std::rc::Rc;

/// Linearly interpolated percentile, with no input mutation.
pub fn percentile(values: &[f64], percent: f64) -> f64 {
    assert!(!values.is_empty(), "percentile needs at least one value");
    let mut ordered = values.to_vec();
    ordered.sort_by(|a, b| a.total_cmp(b));
    let position = (ordered.len() - 1) as f64 * percent / 100.0;
    let lower = position as usize;
    let upper = (lower + 1).min(ordered.len() - 1);
    let fraction = position - lower as f64;
    ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// One simulation's metrics, as written to `rows.json` and `rows.csv`.
#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub design: String,
    pub placement: String,
    pub membership: String,
    pub sweep: String,
    pub value: Option<SweepValue>,
    pub seed: u64,
    pub jobs: usize,
    pub arrival_rate: f64,
    pub load: Option<f64>,
    /// None unless `load` is set.
    pub duration: Option<f64>,
    pub warmup: f64,
    /// Workers in the cluster.
    pub nodes: usize,
    /// None for the trace workload, as is `a100_nodes`.
    pub l40_nodes: Option<usize>,
    pub a100_nodes: Option<usize>,
    pub latency: f64,
    pub interval: f64,
    pub max_staleness: f64,
    pub retry_interval: f64,
    pub radius: usize,
    pub sample_size: usize,
    pub cell_size: usize,
    pub contacts: usize,
    /// The hops this design actually used (None for non-cell designs).
    pub cell_hops: Option<usize>,
    /// None for non-cell designs.
    pub cell_topology: Option<String>,
    /// None unless the design has a ring inside its cells.
    pub inner_radius: Option<usize>,
    pub forward_hold: f64,
    pub forward_jitter: f64,
    pub scale_load: bool,
    pub service_event: f64,
    pub service_status: f64,
    pub time_limit: f64,
    pub workload: String,
    /// None unless the workload is a trace, as is `parallel_speedup`.
    pub trace_arrivals: Option<String>,
    pub parallel_speedup: Option<f64>,
    pub completed: usize,
    /// Completed jobs the delay and completion times cover.
    pub measured: usize,
    pub delay: f64,
    pub p95_delay: f64,
    pub completion_time: f64,
    pub p95_completion_time: f64,
    pub makespan: f64,
    pub throughput: f64,
    pub utilization: f64,
    pub rejected: usize,
    pub retries: usize,
    pub lost: usize,
    pub interrupted: usize,
    pub messages: u64,
    pub traffic_bytes: u64,
    pub max_node_busy: f64,
    pub mean_node_busy: f64,
    pub mean_node_state: f64,
    pub max_node_state: usize,
    pub mean_node_members: f64,
    pub mean_node_links: f64,
    pub mean_node_statuses: f64,
    pub mean_node_directory: f64,
    pub max_node_directory: usize,
    pub message_counts: BTreeMap<String, u64>,
    pub message_bytes: BTreeMap<String, u64>,
    pub case_index: usize,
}

/// The columns of `rows.csv` (experiments/stats.py `ROW_FIELDS`).
pub const ROW_FIELDS: [&str; 55] = [
    "case_index",
    "design",
    "placement",
    "membership",
    "sweep",
    "value",
    "seed",
    "jobs",
    "arrival_rate",
    "load",
    "duration",
    "warmup",
    "nodes",
    "l40_nodes",
    "a100_nodes",
    "latency",
    "interval",
    "max_staleness",
    "retry_interval",
    "radius",
    "sample_size",
    "cell_topology",
    "inner_radius",
    "forward_hold",
    "forward_jitter",
    "service_event",
    "service_status",
    "time_limit",
    "workload",
    "trace_arrivals",
    "parallel_speedup",
    "completed",
    "measured",
    "lost",
    "interrupted",
    "delay",
    "p95_delay",
    "completion_time",
    "p95_completion_time",
    "makespan",
    "throughput",
    "utilization",
    "rejected",
    "retries",
    "messages",
    "traffic_bytes",
    "max_node_busy",
    "mean_node_busy",
    "mean_node_state",
    "max_node_state",
    "mean_node_members",
    "mean_node_links",
    "mean_node_statuses",
    "mean_node_directory",
    "max_node_directory",
];

impl Row {
    pub fn to_json(&self) -> Value {
        serde_json::to_value(self).expect("rows serialize")
    }

    /// The row's CSV record in `ROW_FIELDS` order (None is empty).
    pub fn csv_record(&self) -> Vec<String> {
        let v = self.to_json();
        ROW_FIELDS
            .iter()
            .map(|f| match &v[*f] {
                Value::Null => String::new(),
                Value::String(s) => csv_escape(s),
                other => other.to_string(),
            })
            .collect()
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// `rows` as CSV text with a header (the `ROW_FIELDS` columns).
pub fn rows_to_csv(rows: &[Row]) -> String {
    let mut out = ROW_FIELDS.join(",");
    out.push('\n');
    for r in rows {
        out.push_str(&r.csv_record().join(","));
        out.push('\n');
    }
    out
}

/// Run one seeded workload once and return flat metrics plus traffic by type.
///
/// With a `scenario`, its faults are applied, jobs are submitted only to
/// nodes the scenario never crashes, cuts off or removes, and jobs lost with
/// a crashed scheduler are counted in `lost` instead of raising. Delay and
/// completion time then cover the jobs that completed.
pub fn simulate(case: &Case, seed: u64, scenario: Option<&Scenario>) -> Result<Row, String> {
    case.setup.validate()?;
    let setup = &case.setup;
    let service = (setup.service_event != 0.0 || setup.service_status != 0.0)
        .then(|| ServiceModel { per_event: setup.service_event, per_status: setup.service_status });
    let Built { nodes, joiner } = build_nodes(case, seed)?;
    let mut sim = Simulator::new(nodes, setup.latency, seed, service);
    let workload = match setup.workload.as_str() {
        "trace" => load_trace(&setup.trace)?.workload(seed, &setup.replay())?,
        "heterogeneous" => heterogeneous_workload(seed, setup.jobs, setup.arrival_rate),
        _ => poisson_workload(seed, setup.jobs, setup.arrival_rate),
    };
    let mut ids: Vec<NodeId> = sim.nodes.keys().copied().collect();
    let workers: Vec<NodeId> = ids.iter().copied().filter(|n| n.name() != "coordinator").collect();
    let mut resolved = None;
    if let Some(scenario) = scenario {
        let r = scenario.resolve(seed, &workers, workload.last().unwrap().at).map_err(|e| e.0)?;
        let mut affected: FxSet<NodeId> = r.crashed();
        affected.extend(r.partitioned());
        affected.extend(r.joined());
        affected.extend(r.leaves.iter().map(|l| l.node));
        ids.retain(|n| !affected.contains(n));
        resolved = Some(r);
    }
    if ids.is_empty() {
        return Err("the scenario leaves no node to submit jobs to".into());
    }
    let ids = ingress_order(seed, &ids);
    let coordinator = NodeId::new("coordinator");
    let mut arrivals: FxMap<JobId, f64> = FxMap::default();
    let mut order: Vec<JobId> = Vec::with_capacity(workload.len());
    for (index, submission) in workload.iter().enumerate() {
        let node = if case.design == "centralized" { coordinator } else { ids[index % ids.len()] };
        arrivals.insert(submission.job.job_id, submission.at);
        order.push(submission.job.job_id);
        sim.submit(Arc::clone(&submission.job), submission.at, node);
    }
    if let Some(r) = &resolved {
        let build = joiner.as_ref().map(|j| {
            let j = j.clone();
            move |s: &NodeSpec| j(s)
        });
        sim.apply(r, build.as_ref().map(|b| b as &dyn Fn(&NodeSpec) -> Node), 2.0).map_err(|e| e.0)?;
    }
    let last_arrival = workload.last().expect("a workload has jobs").at;
    let full = setup.traced() && setup.trace_arrivals == "full";
    sim.run(Some(setup.time_limit + if full { last_arrival } else { 0.0 }), true);
    let result = &sim.result;

    let mut started: FxMap<JobId, f64> = FxMap::default();
    let mut completed: FxMap<JobId, f64> = FxMap::default();
    let (mut rejected, mut retries, mut interrupted) = (0usize, 0usize, 0usize);
    for o in &result.observations {
        match &o.metric {
            Metric::JobStarted { job_id, .. } => {
                started.entry(*job_id).or_insert(o.time);
            }
            Metric::JobCompleted { job_id, .. } => {
                completed.entry(*job_id).or_insert(o.time);
            }
            Metric::ReservationRejected { .. } => rejected += 1,
            Metric::PlacementRetried { .. } => retries += 1,
            Metric::JobInterrupted { .. } => interrupted += 1,
            _ => {}
        }
    }
    let missing: Vec<JobId> = order.iter().copied().filter(|j| !completed.contains_key(j)).collect();
    let kept: Vec<JobId> = if !missing.is_empty() {
        if scenario.is_none() {
            return Err(format!(
                "{}/{} seed {seed}: {} jobs did not complete, first {:?}",
                case.design,
                case.placement,
                missing.len(),
                &missing[..3.min(missing.len())]
            ));
        }
        order.iter().copied().filter(|j| completed.contains_key(j)).collect()
    } else {
        order.clone()
    };
    if kept.is_empty() {
        return Err("no job completed".into());
    }
    // The cluster starts empty, so jobs arriving during the warm-up see
    // unrealistically free GPUs and are left out.
    let measured: Vec<JobId> = kept.iter().copied().filter(|j| arrivals[j] >= setup.warmup).collect();
    if measured.is_empty() {
        return Err(format!("no completed job arrived after the {} s warm-up", setup.warmup));
    }
    let delays: Vec<f64> = measured.iter().map(|j| started[j] - arrivals[j]).collect();
    let completion_times: Vec<f64> = measured.iter().map(|j| completed[j] - arrivals[j]).collect();
    let first_arrival = kept.iter().map(|j| arrivals[j]).fold(f64::INFINITY, f64::min);
    let makespan = result.end_time - first_arrival;
    let busy_gpu_seconds: f64 = result.executions.iter().map(|e| e.gpu_count as f64 * (e.end - e.start)).sum();
    let gpu_capacity: u32 = setup.specs().iter().map(|s| s.gpu_count()).sum();
    let mut utilization = busy_gpu_seconds / (gpu_capacity as f64 * makespan);
    let mut throughput = completed.len() as f64 / makespan;
    if setup.warmup > 0.0 {
        // The steady window: after the warm-up, while jobs are still arriving.
        let (from, to) = (setup.warmup, workload.last().expect("jobs is positive").at);
        if to <= from {
            return Err(format!("arrivals end before the {from} s warm-up does"));
        }
        let busy: f64 = result
            .executions
            .iter()
            .map(|e| e.gpu_count as f64 * (e.end.min(to) - e.start.max(from)).max(0.0))
            .sum();
        utilization = busy / (gpu_capacity as f64 * (to - from));
        throughput = completed.values().filter(|&&t| t >= from && t <= to).count() as f64 / (to - from);
    }
    let max_node_busy = result.busy_seconds.values().copied().fold(0.0, f64::max) / result.end_time;
    let mean_node_busy = result.busy_seconds.values().sum::<f64>() / (sim.nodes.len() as f64 * result.end_time);
    let sizes: Vec<_> = sim.nodes.values().map(|n| n.state_size()).collect();
    let state: Vec<usize> = sizes.iter().map(|s| s.total()).collect();
    let n = sizes.len() as f64;
    let counts = |c: &crate::runtime::sim::KindCounter| -> BTreeMap<String, u64> {
        c.named().into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    };
    Ok(Row {
        design: case.design.clone(),
        placement: case.placement.clone(),
        membership: case.membership.clone(),
        sweep: case.sweep.clone(),
        value: case.value,
        seed,
        jobs: workload.len(),
        arrival_rate: if setup.traced() {
            workload.len() as f64 / if full { last_arrival } else { setup.duration }
        } else {
            setup.arrival_rate
        },
        load: setup.load,
        duration: setup.load.map(|_| if full { last_arrival } else { setup.duration }),
        warmup: setup.warmup,
        nodes: setup.nodes(),
        l40_nodes: (!setup.traced()).then_some(setup.l40_nodes),
        a100_nodes: (!setup.traced()).then_some(setup.a100_nodes),
        latency: setup.latency,
        interval: setup.interval,
        max_staleness: setup.max_staleness,
        retry_interval: setup.retry_interval,
        radius: setup.radius,
        sample_size: setup.sample_size,
        cell_size: setup.cell_size,
        contacts: setup.contacts,
        cell_hops: is_cell_design(&case.design).then(|| setup.hops_in_cell(&case.design)),
        cell_topology: is_cell_design(&case.design).then(|| setup.cell_topology.clone()),
        inner_radius: (is_cell_design(&case.design) && setup.cell_topology == "ring").then_some(setup.inner_radius),
        forward_hold: setup.forward_hold,
        forward_jitter: setup.forward_jitter,
        scale_load: setup.scale_load,
        service_event: setup.service_event,
        service_status: setup.service_status,
        time_limit: setup.time_limit,
        workload: setup.workload.clone(),
        trace_arrivals: setup.traced().then(|| setup.trace_arrivals.clone()),
        parallel_speedup: setup.traced().then_some(setup.parallel_speedup),
        completed: completed.len(),
        measured: measured.len(),
        delay: mean(&delays),
        p95_delay: percentile(&delays, 95.0),
        completion_time: mean(&completion_times),
        p95_completion_time: percentile(&completion_times, 95.0),
        makespan,
        throughput,
        utilization,
        rejected,
        retries,
        lost: missing.len(),
        interrupted,
        messages: result.messages.total(),
        traffic_bytes: result.message_bytes.total(),
        max_node_busy,
        mean_node_busy,
        mean_node_state: state.iter().sum::<usize>() as f64 / state.len() as f64,
        max_node_state: state.iter().copied().max().unwrap_or(0),
        mean_node_members: sizes.iter().map(|s| s.members).sum::<usize>() as f64 / n,
        mean_node_links: sizes.iter().map(|s| s.links).sum::<usize>() as f64 / n,
        mean_node_statuses: sizes.iter().map(|s| s.statuses).sum::<usize>() as f64 / n,
        mean_node_directory: sizes.iter().map(|s| s.directory).sum::<usize>() as f64 / n,
        max_node_directory: sizes.iter().map(|s| s.directory).max().unwrap_or(0),
        message_counts: counts(&result.messages),
        message_bytes: counts(&result.message_bytes),
        case_index: 0,
    })
}

/// The setup's value for a sweep parameter (`nodes` is the cluster total;
/// `cell_hops` is the design's own default unless the setup sets it).
pub fn current_value(setup: &Setup, parameter: &str, design: &str) -> f64 {
    match parameter {
        "nodes" => setup.nodes() as f64,
        "cell_hops" if is_cell_design(design) => setup.hops_in_cell(design) as f64,
        "cell_hops" => setup.cell_hops.map_or(f64::NAN, |h| h as f64),
        "interval" => setup.interval,
        "max_staleness" => setup.max_staleness,
        "sample_size" => setup.sample_size as f64,
        "radius" => setup.radius as f64,
        "forward_hold" => setup.forward_hold,
        "forward_jitter" => setup.forward_jitter,
        "arrival_rate" => setup.arrival_rate,
        "load" => setup.load.unwrap_or(f64::NAN),
        "jobs" => setup.jobs as f64,
        "latency" => setup.latency,
        "service_event" => setup.service_event,
        "service_status" => setup.service_status,
        "cell_size" => setup.cell_size as f64,
        "contacts" => setup.contacts as f64,
        "inner_radius" => setup.inner_radius as f64,
        _ => f64::NAN,
    }
}

/// The setup with one sweep parameter changed.
///
/// `nodes` resizes the cluster keeping its mix of GPU types. With
/// `scale_load`, it also scales `jobs` and `arrival_rate` by the same factor.
pub fn vary(setup: &Setup, parameter: &str, value: f64) -> Setup {
    let mut s = setup.clone();
    match parameter {
        "nodes" => {
            let base = setup.nodes();
            let total = value as usize;
            if setup.traced() {
                s.fleet_nodes = total;
            } else {
                let l40 = (total as f64 * setup.l40_nodes as f64 / base as f64).round_ties_even() as usize;
                s.l40_nodes = l40;
                s.a100_nodes = total - l40;
            }
            if setup.scale_load {
                s.jobs = ((setup.jobs as f64 * total as f64 / base as f64).round_ties_even() as usize).max(1);
                s.arrival_rate = setup.arrival_rate * total as f64 / base as f64;
            }
        }
        "interval" => s.interval = value,
        "max_staleness" => s.max_staleness = value,
        "sample_size" => s.sample_size = value as usize,
        "radius" => s.radius = value as usize,
        "forward_hold" => s.forward_hold = value,
        "forward_jitter" => s.forward_jitter = value,
        "arrival_rate" => s.arrival_rate = value,
        "load" => s.load = Some(value),
        "jobs" => s.jobs = value as usize,
        "latency" => s.latency = value,
        "service_event" => s.service_event = value,
        "service_status" => s.service_status = value,
        "cell_size" => s.cell_size = value as usize,
        "contacts" => s.contacts = value as usize,
        "cell_hops" => s.cell_hops = Some(value as usize),
        "inner_radius" => s.inner_radius = value as usize,
        other => panic!("unknown sweep parameter {other:?}"),
    }
    s.apply_load(); // a new cluster size or load means new arrivals
    s
}

/// Baseline cases plus one-factor-at-a-time variations.
///
/// Every sweep value replaces only its own parameter while all others stay
/// at the baseline. Inapplicable parameters are skipped for a design. Each
/// design, placement and membership (`static` or `dynamic`) gets its own
/// baseline and sweeps.
pub fn expand_cases(
    setup: &Setup,
    designs: &[&str],
    placements: &[&str],
    sweeps: &[(String, Vec<f64>)],
    memberships: &[&str],
) -> Result<Vec<Case>, String> {
    setup.validate()?;
    for p in placements {
        if !PLACEMENTS.contains(p) {
            return Err(format!("unknown placement {p:?}"));
        }
    }
    for m in memberships {
        if !MEMBERSHIPS.contains(m) {
            return Err(format!("unknown membership {m:?}"));
        }
    }
    for (p, _) in sweeps {
        if !known_parameter(p) {
            return Err(format!("unknown sweep parameter {p:?}"));
        }
        if p == "load" && setup.load.is_none() {
            return Err("sweeping load needs a baseline load".into());
        }
        if setup.load.is_some() && (p == "arrival_rate" || p == "jobs") {
            return Err(format!("{} follows from the load, so it cannot be swept", p.replace('_', "-")));
        }
    }
    let mut baseline = setup.clone();
    baseline.apply_load();
    baseline.validate()?;
    let setup = &baseline;
    let mut cases = Vec::new();
    for design in designs {
        if !ALL_DESIGNS.contains(design) {
            return Err(format!("unknown design {design:?}"));
        }
        let is_beehive = matches!(*design, "beehive" | "cells-beehive");
        let placement_list: Vec<&str> =
            if is_beehive && !placements.is_empty() { vec!["beehive"] } else { placements.to_vec() };
        for placement in placement_list {
            for membership in memberships {
                let kind = membership_for(design, membership)?;
                let case = |sweep: &str, value, setup: &Setup| Case {
                    design: design.to_string(),
                    placement: placement.to_string(),
                    membership: kind.to_string(),
                    sweep: sweep.to_string(),
                    value,
                    setup: setup.clone(),
                };
                cases.push(case("baseline", None, setup));
                for (parameter, values) in sweeps {
                    if !parameter_applies(parameter, design) {
                        continue;
                    }
                    for &value in values {
                        if value == current_value(setup, parameter, design) {
                            continue;
                        }
                        let varied = vary(setup, parameter, value);
                        varied.validate()?;
                        cases.push(case(parameter, Some(SweepValue::for_parameter(parameter, value)), &varied));
                    }
                }
            }
        }
    }
    Ok(cases)
}

/// Run every case on every seed in parallel (`processes` threads), in
/// deterministic result order. Each simulation is built and run inside its
/// worker closure (nodes are not `Send`).
pub fn run_cases(
    cases: &[Case],
    first_seed: u64,
    seed_count: usize,
    processes: usize,
    scenario: Option<&Scenario>,
) -> Result<Vec<Row>, String> {
    if seed_count < 1 {
        return Err("seed_count must be positive".into());
    }
    if processes < 1 {
        return Err("processes must be positive".into());
    }
    let tasks: Vec<(usize, &Case, u64)> = cases
        .iter()
        .enumerate()
        .flat_map(|(i, c)| (0..seed_count as u64).map(move |s| (i, c, first_seed + s)))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(processes)
        .stack_size(16 << 20)
        .build()
        .map_err(|e| e.to_string())?;
    let rows: Vec<Result<Row, String>> = pool.install(|| {
        tasks
            .par_iter()
            .map(|(i, case, seed)| {
                let mut row = simulate(case, *seed, scenario)?;
                row.case_index = *i;
                Ok(row)
            })
            .collect()
    });
    rows.into_iter().collect()
}

/// Per-case means over seeds, for the metrics a summary table prints.
#[derive(Clone, Debug)]
pub struct Summary {
    pub case_index: usize,
    pub design: String,
    pub placement: String,
    pub membership: String,
    pub sweep: String,
    pub value: Option<SweepValue>,
    pub seeds: usize,
    pub means: BTreeMap<&'static str, f64>,
}

pub const SUMMARY_METRICS: [&str; 23] = [
    "completed",
    "lost",
    "interrupted",
    "delay",
    "p95_delay",
    "completion_time",
    "p95_completion_time",
    "makespan",
    "throughput",
    "utilization",
    "rejected",
    "retries",
    "messages",
    "traffic_bytes",
    "max_node_busy",
    "mean_node_busy",
    "mean_node_state",
    "max_node_state",
    "mean_node_members",
    "mean_node_links",
    "mean_node_statuses",
    "mean_node_directory",
    "max_node_directory",
];

/// Aggregate rows over seeds within each case.
pub fn summarize(rows: &[Row]) -> Vec<Summary> {
    let mut grouped: BTreeMap<usize, Vec<&Row>> = BTreeMap::new();
    for r in rows {
        grouped.entry(r.case_index).or_default().push(r);
    }
    grouped
        .into_iter()
        .map(|(case_index, rs)| {
            let first = rs[0];
            let values: Vec<Value> = rs.iter().map(|r| r.to_json()).collect();
            let means = SUMMARY_METRICS
                .iter()
                .map(|m| {
                    let xs: Vec<f64> = values.iter().map(|v| v[*m].as_f64().unwrap_or(f64::NAN)).collect();
                    (*m, mean(&xs))
                })
                .collect();
            Summary {
                case_index,
                design: first.design.clone(),
                placement: first.placement.clone(),
                membership: first.membership.clone(),
                sweep: first.sweep.clone(),
                value: first.value,
                seeds: rs.len(),
                means,
            }
        })
        .collect()
}

#[allow(dead_code)]
fn _json_used() -> Value {
    json!(null)
}
