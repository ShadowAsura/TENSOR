//! Build nodes from a cluster config file.
//!
//! One JSON file can hold every design's section; `"design"` picks one.
//!
//! ```text
//! {
//!   "design": "centralized" | "gossip" | "periodic" | "sampling" | "beehive",
//!   "seed": 0, "lease_seconds": 30,
//!   "placement": {"kind": "first-fit" | "sia" | "fastest" | "random", "backfill": false},
//!   "workers": [{"id": "w1", "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]}],
//!   "joiners": [same form as workers],        // dynamic membership only
//!   "addresses": {"w1": "http://w1:8000"},
//!   "centralized": {"coordinator": "coordinator", "membership": "static" | "registry",
//!                   "lease": 3.0, "renew_every": 1.0, "dead_ttl": 300.0},
//!   "gossip": {"interval": 0.5, "max_staleness": 3.0, "retry_interval": 0.25,
//!              "topology": "ring" | "stable-ring" | "full" | "cells",
//!              "radius": 1, "cells": 4, "contacts": 5, "cell_hops": 2,
//!              "cell_topology": "full" | "ring", "inner_radius": 1,
//!              "forwarding": "ring" | null, "forward_hold": 0.0, "forward_jitter": 0.0,
//!              "membership": "static" | "swim" | {"kind": "swim", ...swim options}},
//!   "periodic": {same keys as gossip},
//!   "beehive": {"probe_count": 2, "probe_timeout": 1.0, "route_wait": 0.005,
//!               "max_hops": 20, "retry_interval": 0.25, "topology", "radius", "membership",
//!               plus the cells keys above},
//!   "sampling": {"sample_size": 2, "retry_interval": 0.25, "probe_timeout": 1.0,
//!                "topology", "radius", "forwarding"}
//! }
//! ```
//!
//! See the top-level README for what cells and SWIM mean.
//! Other keys are ignored.

use std::rc::Rc;

use serde_json::{Map, Value};

use crate::clusters::{
    self, Addresses, BeehiveOptions, CellTopology, CentralizedMembership, CentralizedOptions, DisseminationSpec, ForwardingSpec, RumorOptions,
    Layout, PeerOptions, PlacementKind, SwimSetup, TopologyKind,
};
use crate::interfaces::NodeSet;
use crate::forwarding::cells::DEFAULT_CELL_HOPS;
use crate::types::ids::NodeId;
use crate::membership::swim::{CellsConfig, SwimConfig};
use crate::node::Node;
use crate::topology;
use crate::types::{GpuGroup, NodeSpec};
use crate::util::OrdMap;

type Result<T> = std::result::Result<T, String>;

fn empty() -> &'static Map<String, Value> {
    static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(Map::new)
}

fn section<'a>(config: &'a Value, key: &str) -> Result<&'a Map<String, Value>> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(empty()),
        Some(Value::Object(m)) => Ok(m),
        Some(other) => Err(format!("{key} must be an object, got {other}")),
    }
}

fn num(options: &Map<String, Value>, key: &str) -> Result<Option<f64>> {
    match options.get(key) {
        None => Ok(None),
        Some(v) => v.as_f64().map(Some).ok_or_else(|| format!("{key} must be a number, got {v}")),
    }
}

fn float(options: &Map<String, Value>, key: &str, default: f64) -> Result<f64> {
    Ok(num(options, key)?.unwrap_or(default))
}

fn required(options: &Map<String, Value>, key: &str) -> Result<f64> {
    num(options, key)?.ok_or_else(|| format!("missing {key:?}"))
}

fn uint(options: &Map<String, Value>, key: &str, default: u64) -> Result<u64> {
    match options.get(key) {
        None => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| format!("{key} must be a nonnegative integer, got {v}")),
    }
}

fn text<'a>(options: &'a Map<String, Value>, key: &str, default: &'a str) -> Result<&'a str> {
    match options.get(key) {
        None => Ok(default),
        Some(Value::String(s)) => Ok(s),
        Some(v) => Err(format!("{key} must be a string, got {v}")),
    }
}

fn specs(entries: Option<&Value>) -> Result<Vec<NodeSpec>> {
    let Some(entries) = entries else { return Ok(Vec::new()) };
    let list = entries.as_array().ok_or("workers and joiners must be lists")?;
    list.iter()
        .map(|entry| {
            let id = match entry.get("id") {
                Some(Value::String(s)) if !s.is_empty() => NodeId::new(s),
                other => return Err(format!("a node needs a nonempty string id, got {other:?}")),
            };
            let groups = match entry.get("gpus") {
                None => Vec::new(),
                Some(g) => serde_json::from_value::<Vec<GpuGroup>>(g.clone()).map_err(|e| format!("node {id}: {e}"))?,
            };
            for group in &groups {
                if group.gpu_type.name().is_empty() || group.count < 1 || !(group.vram_gb > 0.0) {
                    return Err(format!("node {id}: gpu groups need a type, a positive count and positive vram_gb"));
                }
            }
            Ok(NodeSpec::new(id, groups))
        })
        .collect()
}

/// Build every node of a cluster from a JSON config. Joiners are built only
/// with `include_joiners`, for runtimes that host them.
pub fn from_config(config: &Value, include_joiners: bool) -> Result<Vec<Node>> {
    let design = config.get("design").and_then(Value::as_str).map(str::to_owned);
    let root = config.as_object().ok_or("the config must be an object")?;
    let seed = uint(root, "seed", 0)?;
    let lease_seconds = float(root, "lease_seconds", 30.0)?;
    let placement_options = section(config, "placement")?;
    let placement = match text(placement_options, "kind", "first-fit")? {
        "first-fit" => match placement_options.get("backfill") {
            Some(Value::Bool(true)) => PlacementKind::Backfill,
            None | Some(Value::Bool(false)) => PlacementKind::Strict,
            Some(v) => return Err(format!("backfill must be a boolean, got {v}")),
        },
        "sia" => PlacementKind::Sia,
        "fastest" => PlacementKind::Fastest,
        "random" => PlacementKind::Random,
        other => return Err(format!("unknown placement kind {other:?}")),
    };
    let mut workers = specs(config.get("workers"))?;
    if workers.is_empty() {
        return Err("config needs at least one worker".into());
    }
    let joiners = specs(config.get("joiners"))?;
    let clash: Vec<&str> =
        joiners.iter().filter(|j| workers.iter().any(|w| w.node_id == j.node_id)).map(|j| j.node_id.name()).collect();
    if !clash.is_empty() {
        return Err(format!("nodes listed as both workers and joiners: {clash:?}"));
    }
    let addresses: Addresses = Rc::new(
        section(config, "addresses")?
            .iter()
            .map(|(k, v)| match v {
                Value::String(s) => Ok((NodeId::new(k), s.clone())),
                other => Err(format!("address of {k} must be a string, got {other}")),
            })
            .collect::<Result<_>>()?,
    );

    let design = design.ok_or("config has no design (set \"design\" or pass --design)")?;
    if design == "centralized" {
        let options = section(config, "centralized")?;
        let membership = match text(options, "membership", "static")? {
            "static" => CentralizedMembership::Static,
            "registry" => CentralizedMembership::Registry,
            other => return Err(format!("unknown centralized membership {other:?}")),
        };
        if !joiners.is_empty() && include_joiners && membership != CentralizedMembership::Registry {
            return Err("joiners need dynamic membership".into());
        }
        let defaults = CentralizedOptions::default();
        let opts = CentralizedOptions {
            coordinator: NodeId::new(text(options, "coordinator", "coordinator")?),
            seed,
            lease_seconds,
            membership,
            member_lease: float(options, "lease", defaults.member_lease)?,
            renew_every: float(options, "renew_every", defaults.renew_every)?,
            member_dead_ttl: float(options, "dead_ttl", defaults.member_dead_ttl)?,
            addresses,
        };
        if include_joiners {
            workers.extend(joiners);
        }
        return clusters::centralized(&workers, placement, &opts);
    }
    if !matches!(design.as_str(), "gossip" | "periodic" | "sampling" | "beehive") {
        return Err(format!("unknown design {design:?}"));
    }
    let options = section(config, &design)?;
    let (layout, forwarding) = peer_layout(&workers, options, seed, &design)?;
    if !joiners.is_empty() && include_joiners && !matches!(layout, Layout::Dynamic(_)) {
        return Err("joiners need dynamic membership".into());
    }
    if include_joiners {
        workers.extend(joiners);
    }
    let retry = |options: &Map<String, Value>| -> Result<f64> { required(options, "retry_interval") };
    if design == "beehive" {
        let mut b = BeehiveOptions {
            probe_count: uint(options, "probe_count", 2)? as usize,
            probe_timeout: float(options, "probe_timeout", 1.0)?,
            route_wait: float(options, "route_wait", 0.005)?,
            max_hops: uint(options, "max_hops", 20)? as usize,
            retry_interval: float(options, "retry_interval", 0.25)?,
            cells: None,
            cell_seed: seed,
            cell_hops: cell_hops(options, "beehive")?,
        };
        if text(options, "topology", "")? == "cells" {
            b.cells = Some(cell_count(options)?);
        }
        let mut peer = PeerOptions::new(placement, None, b.retry_interval, seed);
        peer.lease_seconds = lease_seconds;
        peer.addresses = addresses;
        return clusters::beehive(&workers, layout, &peer, b);
    }
    let mut peer = PeerOptions::new(placement, forwarding, retry(options)?, seed);
    peer.lease_seconds = lease_seconds;
    peer.addresses = addresses;
    let dissemination = match design.as_str() {
        "gossip" => {
            let defaults = RumorOptions::default();
            let rumor = RumorOptions {
                fanout: uint(options, "fanout", defaults.fanout as u64)? as usize,
                delay: float(options, "rumor_delay", defaults.delay)?,
                sync_interval: float(options, "sync_interval", defaults.sync_interval)?,
            };
            if rumor.fanout < 1 || rumor.delay < 0.0 || rumor.sync_interval <= 0.0 {
                return Err("gossip needs fanout >= 1, rumor_delay >= 0 and sync_interval > 0".into());
            }
            DisseminationSpec::Gossip(rumor)
        }
        "periodic" => DisseminationSpec::Periodic {
            interval: required(options, "interval")?,
            max_staleness: required(options, "max_staleness")?,
        },
        _ => DisseminationSpec::Sampling {
            sample_size: uint(options, "sample_size", 0)? as usize,
            probe_timeout: float(options, "probe_timeout", 1.0)?,
        },
    };
    if design == "sampling" && !options.contains_key("sample_size") {
        return Err("missing \"sample_size\"".into());
    }
    Ok(clusters::peer_to_peer(&workers, layout, &peer, dissemination, None)?.0)
}

/// A copy of `config` whose design uses membership `kind`: `"static"`, or
/// the design's dynamic membership (`"swim"` for peer-to-peer designs,
/// `"registry"` for centralized; either name works for both). A static ring
/// layout becomes a stable ring.
pub fn with_membership(config: &Value, kind: &str) -> Result<Value> {
    if !matches!(kind, "static" | "swim" | "registry") {
        return Err(format!("unknown membership {kind:?}"));
    }
    let design = config.get("design").and_then(Value::as_str).ok_or("config has no design")?;
    let mut out = config.clone();
    let root = out.as_object_mut().ok_or("the config must be an object")?;
    let mut section = match root.get(design) {
        Some(Value::Object(m)) => m.clone(),
        _ => Map::new(),
    };
    if design == "centralized" {
        section.insert("membership".into(), Value::String(if kind == "static" { "static" } else { "registry" }.into()));
    } else {
        let mut options = match section.get("membership") {
            Some(Value::Object(m)) => m.clone(),
            Some(Value::String(s)) => Map::from_iter([("kind".to_owned(), Value::String(s.clone()))]),
            _ => Map::from_iter([("kind".to_owned(), Value::String("static".into()))]),
        };
        let new_kind = if kind == "static" { "static" } else { "swim" };
        options.insert("kind".into(), Value::String(new_kind.into()));
        let value = if options.len() > 1 { Value::Object(options) } else { Value::String(new_kind.into()) };
        section.insert("membership".into(), value);
        let layout = section.get("topology").and_then(Value::as_str).map(str::to_owned);
        let layout = layout.as_deref();
        if new_kind == "swim" && matches!(layout, None | Some("ring")) {
            section.insert("topology".into(), Value::String("stable-ring".into()));
        }
        if new_kind == "static" && layout == Some("stable-ring") {
            section.insert("topology".into(), Value::String("ring".into()));
        }
    }
    root.insert(design.to_owned(), Value::Object(section));
    Ok(out)
}

/// Swim options a config may set, besides the cell-contact ones.
const SWIM_OPTIONS: [&str; 15] = [
    "period",
    "ping_timeout",
    "indirect_probes",
    "suspicion_timeout",
    "piggyback_limit",
    "retransmit_mult",
    "join_retry",
    "dead_probe_every",
    "dead_ttl",
    "directory_size",
    "redirect_size",
    "link_probe_every",
    "link_misses",
    "contact_retry",
    "contact_retry_max",
];

fn membership_section(section: Option<&Value>) -> Result<(&'static str, Map<String, Value>)> {
    let mut options = match section {
        None => Map::from_iter([("kind".to_owned(), Value::String("static".into()))]),
        Some(Value::String(s)) => Map::from_iter([("kind".to_owned(), Value::String(s.clone()))]),
        Some(Value::Object(m)) => m.clone(),
        Some(other) => return Err(format!("membership must be a name or an object with a kind: {other}")),
    };
    let kind = match options.remove("kind") {
        Some(Value::String(s)) if s == "static" => "static",
        Some(Value::String(s)) if s == "swim" => "swim",
        Some(other) => return Err(format!("unknown membership {other}")),
        None => return Err("membership must be a name or an object with a kind".into()),
    };
    if kind == "static" && !options.is_empty() {
        return Err("static membership takes no options".into());
    }
    Ok((kind, options))
}

fn contact_count(options: &Map<String, Value>) -> Result<usize> {
    let contacts = uint(options, "contacts", 5)?;
    if contacts < 1 {
        return Err("contacts must be positive".into());
    }
    Ok(contacts as usize)
}

fn cell_count(options: &Map<String, Value>) -> Result<usize> {
    let cells = uint(options, "cells", 0)?;
    if cells < 1 {
        return Err("the cells topology needs a positive number of cells".into());
    }
    Ok(cells as usize)
}

/// The topology inside each cell: the options `cell_topology` ("full", the
/// default, or "ring") and `inner_radius`.
fn cell_topology(options: &Map<String, Value>) -> Result<CellTopology> {
    CellTopology::parse(text(options, "cell_topology", "full")?, uint(options, "inner_radius", 1)? as usize)
}

/// How many nodes of its cell a design tries a job on before it leaves:
/// the option `cell_hops` (null: the whole cell), or the design's default.
fn cell_hops(options: &Map<String, Value>, design: &str) -> Result<Option<usize>> {
    match options.get("cell_hops") {
        None => Ok(Some(cell_topology(options)?.default_hops(design))),
        Some(Value::Null) => Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) => Ok(Some(n as usize)),
            None => Err("cell_hops must be a nonnegative integer or null".into()),
        },
    }
}

/// Neighborhoods, members and links (static) or a membership factory
/// (dynamic), and forwarding, from a peer-to-peer design's section.
fn peer_layout(
    workers: &[NodeSpec],
    options: &Map<String, Value>,
    seed: u64,
    design: &str,
) -> Result<(Layout, Option<ForwardingSpec>)> {
    debug_assert!(DEFAULT_CELL_HOPS.iter().any(|(d, _)| *d == design));
    let ids: Vec<NodeId> = workers.iter().map(|s| s.node_id).collect();
    let (kind, mut membership_options) = membership_section(options.get("membership"))?;
    let radius = uint(options, "radius", 1)? as usize;
    let ring = match options.get("forwarding") {
        None => true,
        Some(Value::Null) => false,
        Some(Value::String(s)) if s == "ring" => true,
        Some(other) => return Err(format!("unknown forwarding policy {other}")),
    };
    let hold = float(options, "forward_hold", 0.0)?;
    let jitter = float(options, "forward_jitter", 0.0)?;

    if kind == "static" {
        let layout = text(options, "topology", "ring")?;
        let (mut members, mut links): (Option<OrdMap<NodeId, NodeSet>>, Option<OrdMap<NodeId, NodeSet>>) = (None, None);
        // Hashed, not the file's order, which tends to group nodes by GPU type.
        let order = topology::ring_order(ids.iter().copied(), seed);
        let neighborhoods = match layout {
            "ring" => topology::ring_with_shortcuts(&order, radius, seed)?,
            "full" => topology::full_mesh(&ids),
            "cells" => {
                let cells = cell_count(options)?;
                let scopes = topology::cell_members(&ids, cells, seed)?;
                let neighborhoods = cell_topology(options)?.neighborhoods(&scopes, seed)?;
                members = Some(scopes);
                links = Some(topology::cell_contacts(&ids, cells, radius, contact_count(options)?, seed)?);
                neighborhoods
            }
            other => return Err(format!("unknown topology {other:?} for static membership")),
        };
        let forwarding = if !ring {
            None
        } else if layout == "cells" {
            Some(ForwardingSpec::Cells {
                cells: cell_count(options)?,
                seed,
                hops: cell_hops(options, design)?,
                hold,
                jitter,
            })
        } else {
            Some(ForwardingSpec::Ring { order: Some(order), seed, hold, jitter })
        };
        return Ok((Layout::Static { neighborhoods, members, links }, forwarding));
    }

    let layout = text(options, "topology", "stable-ring")?;
    let mut cells = None;
    let topology_kind = match layout {
        "stable-ring" => TopologyKind::StableRing { radius, seed },
        "full" => TopologyKind::FullMesh,
        "cells" => {
            cells = Some(cell_count(options)?);
            cell_topology(options)?.policy(seed)
        }
        other => return Err(format!("unknown topology {other:?} for swim membership")),
    };
    let introducers = match membership_options.remove("introducers") {
        None | Some(Value::Null) => None,
        Some(Value::Array(list)) => Some(
            list.iter()
                .map(|v| v.as_str().map(NodeId::new).ok_or_else(|| format!("introducers must be strings, got {v}")))
                .collect::<Result<Vec<_>>>()?,
        ),
        Some(other) => return Err(format!("introducers must be a list, got {other}")),
    };
    let introducers = match (introducers, cells) {
        (None, None) => Some(ids.iter().take(clusters::DEFAULT_INTRODUCERS).copied().collect()),
        (given, _) => given,
    };
    let unknown: Vec<&String> = membership_options.keys().filter(|k| !SWIM_OPTIONS.contains(&k.as_str())).collect();
    if !unknown.is_empty() {
        return Err(format!("unknown swim options: {unknown:?}"));
    }
    let swim_options = swim_config(&membership_options, cells.is_some())?;
    let mut setup = SwimSetup::new(topology_kind, introducers, ids.clone());
    setup.cells = cells;
    setup.cell_seed = seed;
    setup.cell_radius = radius;
    setup.contacts = contact_count(options)?;
    setup.options = swim_options;
    let factory = clusters::swim(setup)?;
    let forwarding = if !ring {
        None
    } else if let Some(cells) = cells {
        Some(ForwardingSpec::Cells { cells, seed, hops: cell_hops(options, design)?, hold, jitter })
    } else {
        Some(ForwardingSpec::Ring { order: None, seed, hold, jitter })
    };
    Ok((Layout::Dynamic(factory), forwarding))
}

fn swim_config(options: &Map<String, Value>, in_cells: bool) -> Result<SwimConfig> {
    let mut cfg = SwimConfig::default();
    let float_of = |key: &str, slot: &mut f64| -> Result<()> {
        if let Some(v) = num(options, key)? {
            *slot = v;
        }
        Ok(())
    };
    float_of("period", &mut cfg.period)?;
    float_of("ping_timeout", &mut cfg.ping_timeout)?;
    float_of("suspicion_timeout", &mut cfg.suspicion_timeout)?;
    float_of("join_retry", &mut cfg.join_retry)?;
    float_of("dead_ttl", &mut cfg.dead_ttl)?;
    cfg.indirect_probes = uint(options, "indirect_probes", cfg.indirect_probes as u64)? as usize;
    cfg.piggyback_limit = uint(options, "piggyback_limit", cfg.piggyback_limit as u64)? as usize;
    cfg.retransmit_mult = uint(options, "retransmit_mult", cfg.retransmit_mult as u64)? as u32;
    cfg.dead_probe_every = uint(options, "dead_probe_every", cfg.dead_probe_every)?;
    cfg.directory_size = uint(options, "directory_size", cfg.directory_size as u64)? as usize;
    cfg.redirect_size = uint(options, "redirect_size", cfg.redirect_size as u64)? as usize;
    // The contact options belong to the cells variant; `clusters::swim`
    // copies them from this placeholder.
    if in_cells {
        let mut cells = CellsConfig::new(Rc::new(|_| 0));
        cells.link_probe_every = uint(options, "link_probe_every", cells.link_probe_every)?;
        cells.link_misses = uint(options, "link_misses", cells.link_misses as u64)? as u32;
        cells.contact_retry = uint(options, "contact_retry", cells.contact_retry)?;
        cells.contact_retry_max = uint(options, "contact_retry_max", cells.contact_retry_max)?;
        cfg.cells = Some(cells);
    }
    Ok(cfg)
}

/// The nodes whose addresses `node` must be given in the config.
///
/// With static membership: itself, every member it counts (with cells, its
/// own cell) and its links. With dynamic membership: itself, its
/// introducers and entry points, its initial links, and the coordinator if
/// there is one; the rest it learns from membership, or from the address a
/// sender gives. Sorted by name.
pub fn needed_addresses(node: &Node) -> Vec<NodeId> {
    let mut needed: Vec<NodeId> = vec![node.node_id()];
    needed.extend(node.membership.address_hints());
    needed.extend(node.membership.links().iter().copied());
    needed.sort_by(|a, b| a.name().cmp(b.name()));
    needed.dedup();
    needed
}

/// One node of a cluster, ready to run, and the addresses it was given.
pub struct Loaded {
    pub node: Node,
    pub addresses: Vec<(NodeId, String)>,
}

/// Build `node_id` from a cluster config with an `"addresses"` map. It may
/// be a worker or one of the config's joiners. Fails if the config lacks an
/// address the node needs.
///
/// A restarted process must outrank its earlier self without storing
/// anything: the boot time in milliseconds always grows (given the loosely
/// synchronized clocks that staleness already assumes), so the node is
/// rebuilt with it as its incarnation.
pub fn load_node(config: &Value, node_id: &str) -> Result<Loaded> {
    let joiner = config
        .get("joiners")
        .and_then(Value::as_array)
        .is_some_and(|list| list.iter().any(|e| e.get("id").and_then(Value::as_str) == Some(node_id)));
    let nodes = from_config(config, joiner)?;
    let id = NodeId::new(node_id);
    let names: Vec<&str> = nodes.iter().map(|n| n.node_id().name()).collect();
    let Some(node) = nodes.iter().find(|n| n.node_id() == id) else {
        return Err(format!("node {node_id:?} is not in the cluster ({names:?})"));
    };
    let addresses: Vec<(NodeId, String)> = section(config, "addresses")?
        .iter()
        .map(|(k, v)| (NodeId::new(k), v.as_str().unwrap_or_default().to_owned()))
        .collect();
    let missing: Vec<&str> = needed_addresses(node)
        .into_iter()
        .filter(|n| !addresses.iter().any(|(k, _)| k == n))
        .map(NodeId::name)
        .collect();
    if !missing.is_empty() {
        return Err(format!("no address for {missing:?}"));
    }
    let node = match &node.rebuild {
        Some(rebuild) => {
            let millis = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_millis() as u64);
            rebuild(millis)
        }
        None => return Err(format!("node {node_id:?} cannot be restarted")),
    };
    Ok(Loaded { node, addresses })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn deploy(name: &str) -> Value {
        let path = format!("{}/../deploy/{name}", env!("CARGO_MANIFEST_DIR"));
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap()
    }

    fn with_design(base: &Value, design: &str) -> Value {
        let mut c = base.clone();
        c["design"] = json!(design);
        c
    }

    fn worker(id: &str, gpu: &str) -> Value {
        json!({"id": id, "gpus": [{"gpu_type": gpu, "count": 2, "vram_gb": 48}]})
    }

    fn flat() -> Value {
        json!({
            "design": "gossip",
            "seed": 3,
            "workers": [worker("l40-1", "L40"), worker("l40-2", "L40"), worker("l40-3", "L40"), worker("a100-1", "A100")],
            "gossip": {"interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.02},
        })
    }

    fn ids(nodes: &[Node]) -> Vec<&'static str> {
        nodes.iter().map(|n| n.node_id().name()).collect()
    }

    #[test]
    fn deploy_configs_load_for_every_design_membership_and_node() {
        for file in ["cluster.json", "cluster-cells.json"] {
            let base = deploy(file);
            for design in ["centralized", "gossip", "periodic", "sampling", "beehive"] {
                for kind in ["static", "swim"] {
                    let config = with_membership(&with_design(&base, design), kind).unwrap();
                    let dynamic = kind == "swim";
                    let nodes = from_config(&config, dynamic).unwrap_or_else(|e| panic!("{file} {design} {kind}: {e}"));
                    assert!(nodes.len() >= 4);
                    let mut every: Vec<String> = config["workers"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|w| w["id"].as_str().unwrap().to_owned())
                        .collect();
                    if dynamic {
                        every.extend(config["joiners"].as_array().unwrap().iter().map(|w| w["id"].as_str().unwrap().to_owned()));
                    }
                    if design == "centralized" {
                        every.push("coordinator".into());
                    }
                    let mut built: Vec<&str> = ids(&nodes);
                    built.sort_unstable();
                    every.sort();
                    assert_eq!(built, every, "{file} {design} {kind}");
                    for id in &every {
                        let loaded = load_node(&config, id).unwrap_or_else(|e| panic!("{file} {design} {kind} {id}: {e}"));
                        assert_eq!(loaded.node.node_id().name(), id);
                        assert!(loaded.node.rebuild.is_some());
                        assert!(loaded.node.info.incarnation > 1_000_000_000_000, "incarnation is the boot time in ms");
                    }
                }
            }
        }
    }

    #[test]
    fn nodes_advertise_the_address_of_their_config_entry() {
        let config = with_design(&deploy("cluster.json"), "gossip");
        let loaded = load_node(&config, "t4-1").unwrap();
        assert_eq!(loaded.node.info.address.as_deref(), Some("http://t4-1:8000"));
        assert_eq!(loaded.addresses.len(), 8);
    }

    #[test]
    fn joiners_need_dynamic_membership_and_are_only_built_on_request() {
        let config = with_design(&deploy("cluster.json"), "gossip");
        let without = from_config(&config, false).unwrap();
        assert!(!ids(&without).contains(&"a100-2"));
        assert!(from_config(&config, true).err().unwrap().contains("dynamic membership"));
        let swim = with_membership(&config, "swim").unwrap();
        assert!(ids(&from_config(&swim, true).unwrap()).contains(&"a100-2"));
        assert!(!ids(&from_config(&swim, false).unwrap()).contains(&"a100-2"));
        // a joiner can be loaded by name; a worker's config does not include it
        assert_eq!(load_node(&swim, "a100-2").unwrap().node.node_id().name(), "a100-2");
        assert!(load_node(&config, "a100-2").err().unwrap().contains("joiners need dynamic membership"));
    }

    #[test]
    fn with_membership_edits_the_design_section() {
        let config = with_design(&deploy("cluster.json"), "gossip");
        let swim = with_membership(&config, "swim").unwrap();
        assert_eq!(swim["gossip"]["membership"], "swim");
        assert_eq!(swim["gossip"]["topology"], "stable-ring");
        let back = with_membership(&swim, "static").unwrap();
        assert_eq!(back["gossip"]["membership"], "static");
        assert_eq!(back["gossip"]["topology"], "ring");
        assert_eq!(with_membership(&with_design(&config, "centralized"), "swim").unwrap()["centralized"]["membership"], "registry");
        assert!(with_membership(&config, "paxos").is_err());
        // the options of an object membership survive
        let mut tuned = config.clone();
        tuned["gossip"]["membership"] = json!({"kind": "static", "introducers": ["t4-1"]});
        assert_eq!(with_membership(&tuned, "swim").unwrap()["gossip"]["membership"]["introducers"], json!(["t4-1"]));
    }

    #[test]
    fn bad_configs_are_rejected_with_a_message() {
        let base = flat();
        let err = |edit: &dyn Fn(&mut Value)| {
            let mut c = base.clone();
            edit(&mut c);
            from_config(&c, false).err().expect("config should be rejected")
        };
        assert!(err(&|c| c["design"] = json!("nope")).contains("unknown design"));
        assert!(err(&|c| c["workers"] = json!([])).contains("at least one worker"));
        assert!(err(&|c| c["placement"] = json!({"kind": "nonsense"})).contains("unknown placement"));
        assert!(err(&|c| c["gossip"]["topology"] = json!("torus")).contains("unknown topology"));
        assert!(err(&|c| c["gossip"]["topology"] = json!("cells")).contains("cells"));
        assert!(err(&|c| c["gossip"]["forwarding"] = json!("random")).contains("forwarding"));
        assert!(err(&|c| c["gossip"]["membership"] = json!({"kind": "static", "period": 1})).contains("no options"));
        assert!(err(&|c| c["gossip"]["membership"] = json!({"kind": "swim", "bogus": 1})).contains("unknown swim options"));
        assert!(err(&|c| c["gossip"]["membership"] = json!("raft")).contains("unknown membership"));
        assert!(err(&|c| c["gossip"]["fanout"] = json!(0)).contains("fanout"));
        assert!(err(&|c| c["joiners"] = json!([worker("l40-1", "L40")])).contains("both workers and joiners"));
        assert!(err(&|c| c["workers"][0]["gpus"][0]["count"] = json!(0)).contains("positive"));
        assert!(err(&|c| c["workers"][0]["gpus"][0]["extra"] = json!(1)).contains("unknown field"));
    }

    #[test]
    fn needed_addresses_for_flat_and_cell_clusters() {
        let names = |v: Vec<NodeId>| -> Vec<&'static str> { v.into_iter().map(NodeId::name).collect() };
        let nodes = from_config(&flat(), false).unwrap();
        assert_eq!(names(needed_addresses(&nodes[0])), ["a100-1", "l40-1", "l40-2", "l40-3"]); // a static ring lists every node
        let central = from_config(&with_design(&flat(), "centralized"), false).unwrap();
        assert_eq!(central.len(), 5);
        let worker = central.iter().find(|n| n.node_id().name() == "l40-1").unwrap();
        assert_eq!(needed_addresses(worker).len(), 5); // every member, coordinator included
        let registry = with_membership(&with_design(&flat(), "centralized"), "registry").unwrap();
        let nodes = from_config(&registry, false).unwrap();
        let worker = nodes.iter().find(|n| n.node_id().name() == "l40-1").unwrap();
        assert_eq!(names(needed_addresses(worker)), ["coordinator", "l40-1"]);
    }

    fn cells_config(membership: &str) -> Value {
        let workers: Vec<Value> = (0..18).map(|i| worker(&format!("n{i}"), "A100")).collect();
        let addresses: Map<String, Value> =
            (0..18).map(|i| (format!("n{i}"), json!(format!("http://n{i}:8000")))).collect();
        let swim = json!({"kind": "swim", "period": 0.1, "ping_timeout": 0.04, "suspicion_timeout": 0.4});
        json!({
            "design": "gossip", "seed": 0, "workers": workers, "addresses": addresses,
            "gossip": {
                "interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.05,
                "topology": "cells", "cells": 6, "contacts": 2,
                "membership": if membership == "swim" { swim } else { json!("static") },
            },
        })
    }

    #[test]
    fn cell_nodes_need_only_a_few_addresses() {
        for membership in ["static", "swim"] {
            let config = cells_config(membership);
            let nodes = from_config(&config, false).unwrap();
            for node in &nodes {
                let need = needed_addresses(node);
                assert!(need.contains(&node.node_id()));
                assert!(need.len() < nodes.len(), "{membership}: {} needs {}", node.node_id(), need.len());
                assert!(load_node(&config, node.node_id().name()).is_ok());
            }
            // asking for fewer addresses than needed is an error naming the gap
            let node = &nodes[4];
            let need = needed_addresses(node);
            let gone = need.iter().find(|n| **n != node.node_id()).unwrap();
            let mut short = config.clone();
            short["addresses"] = Value::Object(
                need.iter()
                    .filter(|n| *n != gone)
                    .map(|n| (n.name().to_owned(), json!(format!("http://{n}"))))
                    .collect(),
            );
            let e = load_node(&short, node.node_id().name()).err().unwrap();
            assert!(e.contains(gone.name()), "{e}");
        }
    }

    #[test]
    fn cells_can_be_rings_inside() {
        for membership in ["static", "swim"] {
            let mut config = cells_config(membership);
            let full: usize = from_config(&config, false).unwrap().iter().map(|n| needed_addresses(n).len()).sum();
            config["gossip"]["cell_topology"] = json!("ring");
            let nodes = from_config(&config, false).unwrap();
            assert_eq!(nodes.len(), 18);
            if membership == "static" {
                let narrow = nodes.iter().filter(|n| n.membership.neighbors().len() + 1 < n.membership.live().len());
                assert!(narrow.count() > 0);
                // membership is still the whole cell, so addresses do not shrink below it
                assert!(nodes.iter().map(|n| needed_addresses(n).len()).sum::<usize>() <= full);
            }
            let mut bad = config.clone();
            bad["gossip"]["cell_topology"] = json!("star");
            assert!(from_config(&bad, false).err().unwrap().contains("unknown cell topology"));
            bad["gossip"]["cell_topology"] = json!("ring");
            bad["gossip"]["inner_radius"] = json!(0);
            assert!(from_config(&bad, false).err().unwrap().contains("inner_radius"));
        }
    }

    #[test]
    fn unknown_nodes_are_rejected() {
        let e = load_node(&deploy("cluster.json"), "nobody").err().unwrap();
        assert!(e.contains("not in the cluster") || e.contains("no design"), "{e}");
        let config = with_design(&deploy("cluster.json"), "gossip");
        assert!(load_node(&config, "nobody").err().unwrap().contains("not in the cluster"));
    }
}
