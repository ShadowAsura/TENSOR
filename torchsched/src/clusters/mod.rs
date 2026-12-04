//! Builders that assemble nodes into a cluster for one scheduling design.
//!
//! Every builder returns nodes whose `rebuild` makes a fresh copy with a
//! given incarnation (a restart). Policies are described by small `Clone`
//! specs ([`PlacementKind`], [`ForwardingSpec`], [`DisseminationSpec`]) so
//! every node (and every restart) gets its own policy object.
//!
//! Builders for a node that joins a running cluster: [`centralized_worker`]
//! and [`peer_node`] (pass them to `Simulator::apply` as `build`).

pub mod config;

use std::rc::Rc;

use crate::beehive::{BeehiveConfig, BeehiveScheduler};
use crate::interfaces::{
    DisseminationRole, ForwardingPolicy, MembershipRole, PlacementPolicy, SchedulerRole, TopologyPolicy,
};
use crate::dissemination::centralized::CentralizedDissemination;
use crate::dissemination::gossip::GossipDissemination;
pub use crate::dissemination::gossip::RumorOptions;
use crate::dissemination::periodic::PeriodicDissemination;
use crate::dissemination::sampling::SamplingDissemination;
use crate::forwarding::cells::{ring_in_cells, DEFAULT_CELL_HOPS};
use crate::forwarding::ring::RingForwarding;
use crate::types::ids::NodeId;
use crate::membership::coordinator::{CoordinatorConfig, CoordinatorMembership};
use crate::membership::static_::StaticMembership;
use crate::membership::swim::{CellsConfig, SwimConfig, SwimMembership};
use crate::node::{Node, NodeInfo};
use crate::placement::fastest_fit::FastestFit;
use crate::placement::random::RandomFit;
use crate::placement::first_fit::FirstFit;
use crate::placement::sia::SiaPlacement;
use crate::scheduler::{Scheduler, SchedulerConfig};
use crate::topology::{
    cell_groups, cell_links, cell_of, node_contacts, ring_order, ring_with_shortcuts, FullMesh, SmallWorld, StableRing,
};
use crate::types::NodeSpec;
use crate::util::{ord_set, FxSet, OrdMap, Rng};
use crate::worker::{Worker, WorkerConfig};

pub type NodeSet = crate::interfaces::NodeSet;

/// Node id to the base URL membership advertises for it (HTTP runtime).
pub type Addresses = Rc<crate::util::FxMap<NodeId, String>>;

/// Makes a node's membership from its identity.
pub type MembershipFactory = Rc<dyn Fn(&NodeInfo) -> Result<Box<dyn MembershipRole>, String>>;
/// Makes one node (incarnation 1, restartable) from its spec.
pub type NodeBuilder = Rc<dyn Fn(&NodeSpec) -> Node>;
type MakeNode = Rc<dyn Fn(u64) -> Result<Node, String>>;

/// Default hops inside a cell for a base design (`"gossip"`, ...).
pub fn default_cell_hops(base: &str) -> usize {
    DEFAULT_CELL_HOPS.iter().find(|(n, _)| *n == base).map(|(_, h)| *h).unwrap_or(0)
}

// ---- policy specs -------------------------------------------------------

/// Which nodes of its own cell a node is a neighbor of. Membership still
/// covers the whole cell either way; only the neighborhood differs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CellTopology {
    /// Every other node of the cell.
    #[default]
    Full,
    /// A ring of `radius` nodes either side plus shortcuts, as in a flat
    /// ring, over the cell's members in hashed order.
    Ring { radius: usize },
}

impl CellTopology {
    /// `"full"` or `"ring"`; `radius` only matters for a ring.
    pub fn parse(name: &str, radius: usize) -> Result<CellTopology, String> {
        match name {
            "full" => Ok(CellTopology::Full),
            "ring" if radius < 1 => Err("inner_radius must be positive".into()),
            "ring" => Ok(CellTopology::Ring { radius }),
            other => Err(format!("unknown cell topology {other:?}")),
        }
    }

    /// Fixed neighborhoods for static membership. `cells` maps each node to
    /// its whole cell, itself included (see [`crate::topology::cell_members`]).
    pub fn neighborhoods(
        self,
        cells: &OrdMap<NodeId, NodeSet>,
        seed: u64,
    ) -> Result<OrdMap<NodeId, NodeSet>, String> {
        let mut out: OrdMap<NodeId, NodeSet> = crate::util::ord_map();
        for (&node, cell) in cells {
            match self {
                CellTopology::Full => {
                    out.insert(node, cell.iter().copied().filter(|&n| n != node).collect());
                }
                CellTopology::Ring { radius } if !out.contains_key(&node) => {
                    let order = ring_order(cell.iter().copied(), seed);
                    out.extend(ring_with_shortcuts(&order, radius, seed)?);
                }
                CellTopology::Ring { .. } => {} // laid out with its cell-mate
            }
        }
        Ok(out)
    }

    /// The neighbor policy SWIM applies to a cell's live members.
    pub fn policy(self, seed: u64) -> TopologyKind {
        match self {
            CellTopology::Full => TopologyKind::FullMesh,
            CellTopology::Ring { radius } => TopologyKind::StableRing { radius, seed },
        }
    }

    /// Default hops inside a cell for a base design. In a ring no node sees
    /// its whole cell, so every design takes at least one hop: a job then
    /// moves round the ring on successive laps even with no cell to cross to.
    pub fn default_hops(self, base: &str) -> usize {
        match self {
            CellTopology::Full => default_cell_hops(base),
            CellTopology::Ring { .. } => default_cell_hops(base).max(1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementKind {
    /// Strict FIFO first fit.
    Strict,
    Backfill,
    Sia,
    /// Backfill, taking the group that runs the job fastest.
    Fastest,
    /// Backfill, on a node picked at random among those with room.
    Random,
}

impl PlacementKind {
    /// The policy for the scheduler on `info`'s node.
    pub fn make(self, info: &NodeInfo) -> Box<dyn PlacementPolicy> {
        match self {
            PlacementKind::Strict => Box::new(FirstFit::new(false)),
            PlacementKind::Backfill => Box::new(FirstFit::new(true)),
            PlacementKind::Sia => Box::new(SiaPlacement::new()),
            PlacementKind::Fastest => Box::new(FastestFit),
            PlacementKind::Random => {
                let parts = [info.spec.node_id.hash(), info.incarnation];
                Box::new(RandomFit::new(Rng::seeded(info.seed, &parts, "random-placement")))
            }
        }
    }
}

#[derive(Clone, Debug)]
pub enum ForwardingSpec {
    /// A fixed ring order, or the dynamic hash ring when `order` is `None`.
    Ring { order: Option<Vec<NodeId>>, seed: u64, hold: f64, jitter: f64 },
    /// Ring inside the cell for `hops` hops (`None`: whole cell), then other cells.
    Cells { cells: usize, seed: u64, hops: Option<usize>, hold: f64, jitter: f64 },
}

impl ForwardingSpec {
    pub fn make(&self) -> Result<Box<dyn ForwardingPolicy>, String> {
        Ok(match self {
            ForwardingSpec::Ring { order, seed, hold, jitter } => {
                Box::new(RingForwarding::new(order.as_deref(), *seed, *hold, *jitter)?)
            }
            ForwardingSpec::Cells { cells, seed, hops, hold, jitter } => {
                Box::new(ring_in_cells(*cells, *seed, *hops, *hold, *jitter)?)
            }
        })
    }
}

#[derive(Clone, Debug)]
pub enum DisseminationSpec {
    Gossip(RumorOptions),
    Periodic { interval: f64, max_staleness: f64 },
    Sampling { sample_size: usize, probe_timeout: f64 },
    Centralized { coordinator: NodeId },
}

impl DisseminationSpec {
    pub fn make(&self, info: &NodeInfo) -> Box<dyn DisseminationRole> {
        match self {
            DisseminationSpec::Gossip(options) => Box::new(GossipDissemination::new(info, *options)),
            DisseminationSpec::Periodic { interval, max_staleness } => {
                Box::new(PeriodicDissemination::new(info, *interval, *max_staleness))
            }
            DisseminationSpec::Sampling { sample_size, probe_timeout } => {
                Box::new(SamplingDissemination::new(info, *sample_size, *probe_timeout))
            }
            DisseminationSpec::Centralized { coordinator } => Box::new(CentralizedDissemination::new(*coordinator, info.seed)),
        }
    }
}

/// Options of the Beehive scheduler (see `beehive()`).
#[derive(Clone, Debug)]
pub struct BeehiveOptions {
    pub probe_count: usize,
    pub probe_timeout: f64,
    pub route_wait: f64,
    pub max_hops: usize,
    pub retry_interval: f64,
    pub cells: Option<usize>,
    pub cell_seed: u64,
    pub cell_hops: Option<usize>,
}

impl Default for BeehiveOptions {
    fn default() -> Self {
        BeehiveOptions {
            probe_count: 2,
            probe_timeout: 1.0,
            route_wait: 0.005,
            max_hops: 20,
            retry_interval: 0.25,
            cells: None,
            cell_seed: 0,
            cell_hops: Some(default_cell_hops("beehive")),
        }
    }
}

// ---- restartable nodes --------------------------------------------------

fn restartable(make: MakeNode) -> Result<Node, String> {
    build_incarnation(make, 1)
}

fn build_incarnation(make: MakeNode, incarnation: u64) -> Result<Node, String> {
    let mut node = make(incarnation)?;
    let again = make.clone();
    node.rebuild = Some(Rc::new(move |i| build_incarnation(again.clone(), i).expect("rebuilding a node")));
    Ok(node)
}

fn info(spec: &NodeSpec, incarnation: u64, seed: u64, addresses: &Addresses) -> NodeInfo {
    NodeInfo { spec: spec.clone(), incarnation, seed, address: addresses.get(&spec.node_id).cloned() }
}

// ---- centralized --------------------------------------------------------

/// How centralized workers learn who is a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CentralizedMembership {
    /// Fixed workers; job heartbeats detect crashes.
    Static,
    /// `CoordinatorMembership`: workers register and renew a lease.
    Registry,
}

#[derive(Clone, Debug)]
pub struct CentralizedOptions {
    pub coordinator: NodeId,
    pub seed: u64,
    pub lease_seconds: f64,
    pub membership: CentralizedMembership,
    pub member_lease: f64,
    pub renew_every: f64,
    pub member_dead_ttl: f64,
    /// The address each node advertises through membership.
    pub addresses: Addresses,
}

impl Default for CentralizedOptions {
    fn default() -> Self {
        CentralizedOptions {
            coordinator: NodeId::new("coordinator"),
            seed: 0,
            lease_seconds: 30.0,
            membership: CentralizedMembership::Static,
            member_lease: 3.0,
            renew_every: 1.0,
            member_dead_ttl: 300.0,
            addresses: Addresses::default(),
        }
    }
}

fn centralized_membership(
    opts: &CentralizedOptions,
    everyone: Rc<Vec<NodeId>>,
) -> MembershipFactory {
    let (coordinator, registry) = (opts.coordinator, opts.membership == CentralizedMembership::Registry);
    let cfg = CoordinatorConfig {
        lease: opts.member_lease,
        renew_every: opts.renew_every,
        dead_ttl: opts.member_dead_ttl,
        ..CoordinatorConfig::default()
    };
    Rc::new(move |info| {
        if registry {
            if !(0.0 < cfg.renew_every && cfg.renew_every < cfg.lease) {
                return Err("renew_every must be positive and shorter than lease".into());
            }
            Ok(Box::new(CoordinatorMembership::new(info, coordinator, cfg.clone())) as Box<dyn MembershipRole>)
        } else {
            Ok(Box::new(StaticMembership::with(
                std::iter::empty(),
                Some(everyone.iter().copied()),
                std::iter::empty(),
            )))
        }
    })
}

/// One coordinator without GPUs schedules every job; workers report to it.
///
/// Submit all jobs to `opts.coordinator`. The coordinator is last in the
/// list, so workers boot (and report) first.
///
/// `Static` membership fixes the workers, and job heartbeats detect crashes.
/// `Registry` uses `CoordinatorMembership`: workers register with the
/// coordinator and renew a lease, which replaces job heartbeats, and new
/// workers can join (see [`centralized_worker`]).
pub fn centralized(
    workers: &[NodeSpec],
    placement: PlacementKind,
    opts: &CentralizedOptions,
) -> Result<Vec<Node>, String> {
    if workers.iter().any(|s| s.node_id == opts.coordinator) {
        return Err(format!("worker id {:?} collides with the coordinator", opts.coordinator.name()));
    }
    let registry = opts.membership == CentralizedMembership::Registry;
    let mut everyone: Vec<NodeId> = vec![opts.coordinator];
    everyone.extend(workers.iter().map(|s| s.node_id));
    let member = centralized_membership(opts, Rc::new(everyone));

    let coordinator_spec = NodeSpec::new(opts.coordinator, vec![]);
    let (seed, coordinator, addresses) = (opts.seed, opts.coordinator, opts.addresses.clone());
    let coordinator_member = member.clone();
    let coordinator_node: MakeNode = Rc::new(move |incarnation| {
        let info = info(&coordinator_spec, incarnation, seed, &addresses);
        let scheduler = Scheduler::new(
            &info,
            placement.make(&info),
            None,
            SchedulerConfig { heartbeat_timeout: if registry { None } else { Some(3.0) }, ..SchedulerConfig::default() },
        );
        Ok(Node::new(
            info.clone(),
            coordinator_member(&info)?,
            Box::new(CentralizedDissemination::new(coordinator, info.seed)),
            Some(Box::new(scheduler) as Box<dyn SchedulerRole>),
            None,
        ))
    });

    let build = centralized_worker_try(opts, member, !registry);
    let mut nodes = Vec::new();
    for spec in workers {
        nodes.push(build(spec)?);
    }
    nodes.push(restartable(coordinator_node)?);
    Ok(nodes)
}

/// A function that builds one restartable centralized worker from its spec,
/// for example to add a worker partway through a simulation (use
/// `Registry` membership for that).
pub fn centralized_worker(opts: &CentralizedOptions) -> NodeBuilder {
    let registry = opts.membership == CentralizedMembership::Registry;
    let member = centralized_membership(opts, Rc::new(vec![opts.coordinator]));
    let build = centralized_worker_try(opts, member, !registry);
    Rc::new(move |spec| build(spec).expect("building a centralized worker"))
}

fn centralized_worker_try(
    opts: &CentralizedOptions,
    membership: MembershipFactory,
    heartbeats: bool,
) -> Rc<dyn Fn(&NodeSpec) -> Result<Node, String>> {
    let (coordinator, seed, lease_seconds, addresses) =
        (opts.coordinator, opts.seed, opts.lease_seconds, opts.addresses.clone());
    Rc::new(move |spec| {
        let spec = spec.clone();
        let membership = membership.clone();
        let addresses = addresses.clone();
        restartable(Rc::new(move |incarnation| {
            let info = info(&spec, incarnation, seed, &addresses);
            let worker = Worker::new(
                &info,
                WorkerConfig {
                    lease_seconds,
                    heartbeat_interval: if heartbeats { Some(1.0) } else { None },
                    ..WorkerConfig::default()
                },
            )?;
            Ok(Node::new(
                info.clone(),
                membership(&info)?,
                Box::new(CentralizedDissemination::new(coordinator, info.seed)),
                None,
                Some(Box::new(worker)),
            ))
        }))
    })
}

// ---- peer to peer -------------------------------------------------------

/// Everything that makes one peer-to-peer design.
#[derive(Clone)]
pub struct PeerSpec {
    pub membership: MembershipFactory,
    pub dissemination: DisseminationSpec,
    pub placement: PlacementKind,
    pub forwarding: Option<ForwardingSpec>,
    pub retry_interval: f64,
    pub seed: u64,
    pub lease_seconds: f64,
    /// The address each node advertises through membership.
    pub addresses: Addresses,
    /// Static membership knows no failures, so job heartbeats detect them.
    pub heartbeats: bool,
    /// Use a Beehive scheduler instead of the plain one.
    pub beehive: Option<BeehiveOptions>,
}

fn make_scheduler(
    spec: &PeerSpec,
    info: &NodeInfo,
) -> Result<Box<dyn SchedulerRole>, String> {
    if let Some(options) = &spec.beehive {
        return beehive_scheduler(info, options, spec.heartbeats);
    }
    let forwarding = match &spec.forwarding {
        Some(f) => Some(f.make()?),
        None => None,
    };
    Ok(Box::new(Scheduler::new(
        info,
        spec.placement.make(info),
        forwarding,
        SchedulerConfig {
            retry_interval: Some(spec.retry_interval),
            heartbeat_timeout: if spec.heartbeats { Some(3.0) } else { None },
            ..SchedulerConfig::default()
        },
    )))
}

fn beehive_scheduler(
    info: &NodeInfo,
    options: &BeehiveOptions,
    heartbeats: bool,
) -> Result<Box<dyn SchedulerRole>, String> {
    Ok(Box::new(BeehiveScheduler::new(
        info,
        BeehiveConfig {
            probe_count: options.probe_count,
            probe_timeout: options.probe_timeout,
            route_wait: options.route_wait,
            max_hops: options.max_hops,
            retry_interval: options.retry_interval,
            heartbeat_timeout: if heartbeats { Some(3.0) } else { None },
            cells: options.cells,
            cell_seed: options.cell_seed,
            cell_hops: options.cell_hops,
            ..BeehiveConfig::default()
        },
    )?))
}

fn peer_factory(spec: PeerSpec) -> Rc<dyn Fn(&NodeSpec) -> Result<Node, String>> {
    Rc::new(move |node_spec| {
        let node_spec = node_spec.clone();
        let spec = spec.clone();
        restartable(Rc::new(move |incarnation| {
            let info = info(&node_spec, incarnation, spec.seed, &spec.addresses);
            let worker = Worker::new(
                &info,
                WorkerConfig {
                    lease_seconds: spec.lease_seconds,
                    heartbeat_interval: if spec.heartbeats { Some(1.0) } else { None },
                    ..WorkerConfig::default()
                },
            )?;
            let scheduler = make_scheduler(&spec, &info)?;
            Ok(Node::new(
                info.clone(),
                (spec.membership)(&info)?,
                spec.dissemination.make(&info),
                Some(scheduler),
                Some(Box::new(worker)),
            ))
        }))
    })
}

/// A function that builds one restartable peer-to-peer node from its spec,
/// for example to add a node partway through a simulation. With
/// `heartbeats == false`, workers send no job heartbeats and schedulers rely
/// on membership to learn that a worker died.
pub fn peer_node(spec: PeerSpec) -> NodeBuilder {
    let build = peer_factory(spec);
    Rc::new(move |node_spec| build(node_spec).expect("building a peer node"))
}

/// Where each node's neighbors, members and links come from.
#[derive(Clone)]
pub enum Layout {
    /// Static membership with a fixed layout: each node's neighbors, the
    /// nodes it counts as live (default: every worker), and its links.
    Static {
        neighborhoods: OrdMap<NodeId, NodeSet>,
        members: Option<OrdMap<NodeId, NodeSet>>,
        links: Option<OrdMap<NodeId, NodeSet>>,
    },
    /// Dynamic membership, for example from [`swim`].
    Dynamic(MembershipFactory),
}

/// Placement, forwarding and timing shared by the peer-to-peer designs.
#[derive(Clone)]
pub struct PeerOptions {
    pub placement: PlacementKind,
    pub forwarding: Option<ForwardingSpec>,
    pub retry_interval: f64,
    pub seed: u64,
    pub lease_seconds: f64,
    pub addresses: Addresses,
}

impl PeerOptions {
    pub fn new(placement: PlacementKind, forwarding: Option<ForwardingSpec>, retry_interval: f64, seed: u64) -> Self {
        PeerOptions { placement, forwarding, retry_interval, seed, lease_seconds: 30.0, addresses: Addresses::default() }
    }
}

/// Every node runs a worker, a scheduler, and the given dissemination.
/// Returns the nodes and the builder for further nodes of the same kind.
pub fn peer_to_peer(
    workers: &[NodeSpec],
    layout: Layout,
    options: &PeerOptions,
    dissemination: DisseminationSpec,
    beehive: Option<BeehiveOptions>,
) -> Result<(Vec<Node>, Rc<dyn Fn(&NodeSpec) -> Result<Node, String>>), String> {
    let (membership, heartbeats): (MembershipFactory, bool) = match layout {
        Layout::Static { neighborhoods, members, links } => {
            let missing: Vec<&str> =
                workers.iter().filter(|s| !neighborhoods.contains_key(&s.node_id)).map(|s| s.node_id.name()).collect();
            if !missing.is_empty() {
                return Err(format!("no neighborhood for {missing:?}"));
            }
            let everyone: Rc<NodeSet> = Rc::new({
                let mut s = ord_set();
                s.extend(workers.iter().map(|w| w.node_id));
                s
            });
            let (neighborhoods, members, links) = (Rc::new(neighborhoods), Rc::new(members), Rc::new(links));
            (
                Rc::new(move |info: &NodeInfo| {
                    let id = info.spec.node_id;
                    let scope: NodeSet = members.as_ref().as_ref().and_then(|m| m.get(&id)).unwrap_or(&*everyone).clone();
                    let contacts: NodeSet =
                        links.as_ref().as_ref().and_then(|l| l.get(&id)).cloned().unwrap_or_else(ord_set);
                    Ok(Box::new(StaticMembership::with(
                        neighborhoods[&id].iter().copied(),
                        Some(scope.into_iter()),
                        contacts.into_iter(),
                    )) as Box<dyn MembershipRole>)
                }),
                true,
            )
        }
        Layout::Dynamic(factory) => (factory, false),
    };
    let build = peer_factory(PeerSpec {
        membership,
        dissemination,
        placement: options.placement,
        forwarding: options.forwarding.clone(),
        retry_interval: options.retry_interval,
        seed: options.seed,
        lease_seconds: options.lease_seconds,
        addresses: options.addresses.clone(),
        heartbeats,
        beehive,
    });
    let mut nodes = Vec::new();
    for spec in workers {
        nodes.push(build(spec)?);
    }
    Ok((nodes, build))
}

/// Every node keeps a view of the whole cluster (or its cell) and passes news
/// of changes to random neighbors. Jobs may be submitted to any node, which
/// places them using its own view. A job no node in a scheduler's view has
/// room for is handed to the next scheduler chosen by `options.forwarding`.
pub fn gossip(
    workers: &[NodeSpec],
    layout: Layout,
    options: &PeerOptions,
    rumor: RumorOptions,
) -> Result<Vec<Node>, String> {
    Ok(peer_to_peer(workers, layout, options, DisseminationSpec::Gossip(rumor), None)?.0)
}

/// Like [`gossip`], but every `interval` seconds each node sends only its
/// own status to every neighbor (Navigator-style bounded staleness).
pub fn periodic(
    workers: &[NodeSpec],
    layout: Layout,
    options: &PeerOptions,
    interval: f64,
    max_staleness: f64,
) -> Result<Vec<Node>, String> {
    Ok(peer_to_peer(workers, layout, options, DisseminationSpec::Periodic { interval, max_staleness }, None)?.0)
}

/// Like [`gossip`], but schedulers probe `sample_size - 1` random neighbors
/// per placement round instead of keeping a view (Sparrow-style).
pub fn sampling(
    workers: &[NodeSpec],
    layout: Layout,
    options: &PeerOptions,
    sample_size: usize,
    probe_timeout: f64,
) -> Result<Vec<Node>, String> {
    Ok(peer_to_peer(workers, layout, options, DisseminationSpec::Sampling { sample_size, probe_timeout }, None)?.0)
}

/// A local-first Beehive cluster with reservation-based probing. Placement
/// and forwarding in `options` are ignored (Beehive places by first fit and
/// routes by itself). With `beehive.cells`, a job that fits nowhere is passed
/// around its cell for `cell_hops` hops and then on through the nodes' links.
pub fn beehive(
    workers: &[NodeSpec],
    layout: Layout,
    options: &PeerOptions,
    beehive: BeehiveOptions,
) -> Result<Vec<Node>, String> {
    let mut options = options.clone();
    options.placement = PlacementKind::Strict;
    options.forwarding = None;
    options.retry_interval = beehive.retry_interval;
    Ok(peer_to_peer(
        workers,
        layout,
        &options,
        DisseminationSpec::Sampling { sample_size: 1, probe_timeout: 1.0 },
        Some(beehive),
    )?
    .0)
}

// ---- SWIM wiring --------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TopologyKind {
    FullMesh,
    StableRing { radius: usize, seed: u64 },
    /// Beehive's rewired ring: `reach` neighbors on each side before rewiring.
    SmallWorld { reach: usize, rewire: f64, seed: u64 },
}

impl TopologyKind {
    pub fn make(self) -> Result<Box<dyn TopologyPolicy>, String> {
        Ok(match self {
            TopologyKind::FullMesh => Box::new(FullMesh),
            TopologyKind::StableRing { radius, seed } => Box::new(StableRing::new(radius, seed)?),
            TopologyKind::SmallWorld { reach, rewire, seed } => Box::new(SmallWorld::new(reach, rewire, seed)?),
        })
    }
}

/// Introducers a cluster (or each cell) gets when none are named.
pub const DEFAULT_INTRODUCERS: usize = 3;

/// How to wire [`swim`]. `cells` splits the cluster into cells, each running
/// SWIM on its own.
#[derive(Clone)]
pub struct SwimSetup {
    pub topology: TopologyKind,
    /// The cluster's entry points. `None` with cells: the first three seeds
    /// of each node's cell.
    pub introducers: Option<Vec<NodeId>>,
    pub seeds: Vec<NodeId>,
    pub cells: Option<usize>,
    pub cell_seed: u64,
    pub cell_radius: usize,
    pub contacts: usize,
    /// Protocol options (`SwimConfig::default()` has the defaults);
    /// `introducers`, `seeds`, `scope`, `links` and `cells` are filled in here.
    pub options: SwimConfig,
}

impl SwimSetup {
    pub fn new(topology: TopologyKind, introducers: Option<Vec<NodeId>>, seeds: Vec<NodeId>) -> SwimSetup {
        SwimSetup {
            topology,
            introducers,
            seeds,
            cells: None,
            cell_seed: 0,
            cell_radius: 1,
            contacts: 5,
            options: SwimConfig::default(),
        }
    }
}

/// A factory for `SwimMembership`, for the peer-to-peer builders'
/// `Layout::Dynamic`.
///
/// With `cells`, every node runs SWIM within its own cell (`cell_of`) and
/// knows nothing of the other cells: it gets only its cell's seeds and
/// introducers, ignores records about anyone else, and gets up to `contacts`
/// fixed links into each cell its own cell links to (within `cell_radius`).
/// A node that is not in `seeds` (a joiner) also joins through the entry
/// points (`introducers`, or the first three seeds).
pub fn swim(setup: SwimSetup) -> Result<MembershipFactory, String> {
    let SwimSetup { topology, introducers, seeds, cells, cell_seed, cell_radius, contacts, options } = setup;
    topology.make()?; // validate now
    let Some(cells) = cells else {
        return Ok(Rc::new(move |info| {
            let cfg = SwimConfig {
                introducers: introducers.clone().unwrap_or_default(),
                seeds: seeds.clone(),
                ..options.clone()
            };
            Ok(Box::new(SwimMembership::new(info, topology.make()?, cfg)?) as Box<dyn MembershipRole>)
        }));
    };
    let groups = cell_groups(seeds.iter().copied(), cells, cell_seed)?;
    if contacts < 1 {
        return Err("contacts must be positive".into());
    }
    let initial: FxSet<NodeId> = seeds.iter().copied().collect();
    let entry_points: Vec<NodeId> = match &introducers {
        None => seeds.iter().take(DEFAULT_INTRODUCERS).copied().collect(),
        Some(i) => i.clone(),
    };
    let cell_fn: Rc<dyn Fn(NodeId) -> u32> =
        Rc::new(move |n| cell_of(n, cells, cell_seed).expect("cells is positive") as u32);
    Ok(Rc::new(move |info| {
        let me = info.spec.node_id;
        let mine = cell_of(me, cells, cell_seed)?;
        let same_cell = {
            let f = cell_fn.clone();
            let mine = mine as u32;
            move |n: NodeId| f(n) == mine
        };
        let local: Vec<NodeId> = groups.get(&mine).cloned().unwrap_or_default();
        let mut entry: Vec<NodeId> = match &introducers {
            None => local.iter().take(DEFAULT_INTRODUCERS).copied().collect(),
            Some(list) => list.iter().copied().filter(|i| same_cell(*i)).collect(),
        };
        if !initial.contains(&me) {
            // A joiner also joins through the entry points.
            for e in &entry_points {
                if !entry.contains(e) {
                    entry.push(*e);
                }
            }
        }
        // An entry point knows a few initial workers of every other cell.
        let mut listed = Vec::new();
        if entry_points.contains(&me) {
            let mut others: Vec<(&usize, &Vec<NodeId>)> = groups.iter().filter(|(c, _)| **c != mine).collect();
            others.sort_by_key(|(c, _)| **c);
            for (_, group) in others {
                listed.extend(group.iter().take(3).copied());
            }
        }
        let links = node_contacts(me, &groups, cells, cell_radius, contacts, cell_seed)?;
        let mut cells_cfg = CellsConfig::new(cell_fn.clone());
        if let Some(c) = &options.cells {
            cells_cfg.link_probe_every = c.link_probe_every;
            cells_cfg.link_misses = c.link_misses;
            cells_cfg.contact_retry = c.contact_retry;
            cells_cfg.contact_retry_max = c.contact_retry_max;
        }
        cells_cfg.directory = listed;
        cells_cfg.linked_cells = cell_links(mine, cells, cell_radius, cell_seed)?.into_iter().map(|c| c as u32).collect();
        cells_cfg.contacts_per_cell = contacts;
        cells_cfg.entry_points = entry_points.clone();
        let cfg = SwimConfig {
            introducers: entry,
            seeds: local,
            scope: Some(Rc::new(same_cell)),
            links: links.into_iter().collect(),
            cells: Some(cells_cfg),
            ..options.clone()
        };
        Ok(Box::new(SwimMembership::new(info, topology.make()?, cfg)?) as Box<dyn MembershipRole>)
    }))
}
