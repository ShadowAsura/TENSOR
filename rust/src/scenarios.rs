//! Fault scenarios (mirrors `torchsched/scenarios.py`).
//!
//! A scenario is JSON; every section is optional: `crashes`,
//! `random_crashes`, `partitions`, `losses`, `joins`, `leaves`. Times are
//! workload seconds. See the Python module for the full description.

use std::fmt;
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::ids::{GpuType, NodeId};
use crate::node::Node;
use crate::sim::Simulator;
use crate::types::{GpuGroup, NodeSpec};
use crate::util::{FxSet, Rng};

/// A bad scenario: invalid values, unknown fields, unreadable file.
#[derive(Clone, Debug, PartialEq)]
pub struct ScenarioError(pub String);

impl fmt::Display for ScenarioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ScenarioError {}

type Result<T> = std::result::Result<T, ScenarioError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(ScenarioError(msg.into()))
}

fn sorted_names(set: impl IntoIterator<Item = NodeId>) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = set.into_iter().map(|n| n.name()).collect();
    v.sort_unstable();
    v
}

/// Drop network messages sent during `[start, end)` (`end` None: forever)
/// with `probability`. `None` filters match everything.
#[derive(Clone, Debug, PartialEq)]
pub struct MessageLoss {
    pub start: f64,
    pub end: Option<f64>,
    pub probability: f64,
    pub kinds: Option<FxSet<&'static str>>,
    pub senders: Option<FxSet<NodeId>>,
    pub receivers: Option<FxSet<NodeId>>,
}

impl Default for MessageLoss {
    fn default() -> Self {
        MessageLoss { start: 0.0, end: None, probability: 1.0, kinds: None, senders: None, receivers: None }
    }
}

impl MessageLoss {
    /// Check the invariants Python's `__post_init__` enforces.
    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.probability) {
            return err("probability must be between 0 and 1");
        }
        if self.end.map_or(false, |e| e <= self.start) {
            return err("a loss's end must be after its start");
        }
        Ok(())
    }

    pub fn matches(&self, time: f64, sender: NodeId, receiver: NodeId, kind: &str) -> bool {
        self.start <= time
            && self.end.map_or(true, |e| time < e)
            && self.kinds.as_ref().map_or(true, |k| k.contains(kind))
            && self.senders.as_ref().map_or(true, |s| s.contains(&sender))
            && self.receivers.as_ref().map_or(true, |r| r.contains(&receiver))
    }
}

/// From `at` until `heal_at` (or for good), messages between `nodes` and
/// every other node are lost, in both directions.
#[derive(Clone, Debug, PartialEq)]
pub struct Partition {
    pub nodes: FxSet<NodeId>,
    pub at: f64,
    pub heal_at: Option<f64>,
}

impl Partition {
    /// A validated partition.
    pub fn new(nodes: impl IntoIterator<Item = NodeId>, at: f64, heal_at: Option<f64>) -> Result<Partition> {
        let p = Partition { nodes: nodes.into_iter().collect(), at, heal_at };
        p.validate()?;
        Ok(p)
    }

    pub fn validate(&self) -> Result<()> {
        if self.nodes.is_empty() {
            return err("a partition needs at least one node");
        }
        if self.at < 0.0 {
            return err("partition: at must be nonnegative");
        }
        if self.heal_at.map_or(false, |h| h <= self.at) {
            return err("partition: heal_at must be after at");
        }
        Ok(())
    }

    pub fn active(&self, time: f64) -> bool {
        self.at <= time && self.heal_at.map_or(true, |h| time < h)
    }
    pub fn cuts(&self, time: f64, sender: NodeId, receiver: NodeId) -> bool {
        self.active(time) && self.nodes.contains(&sender) != self.nodes.contains(&receiver)
    }
}

/// Whether a network message is lost: cut by a partition, or dropped by a
/// loss. Only losses with probability below 1 draw from `rng`.
pub fn is_dropped(
    losses: &[MessageLoss],
    partitions: &[Partition],
    rng: &mut Rng,
    time: f64,
    sender: NodeId,
    receiver: NodeId,
    kind: &str,
) -> bool {
    if partitions.iter().any(|p| p.cuts(time, sender, receiver)) {
        return true;
    }
    losses
        .iter()
        .any(|l| l.matches(time, sender, receiver, kind) && (l.probability >= 1.0 || rng.f64() < l.probability))
}

/// `node` goes down at `at` and, if `restart_at` is given, comes back then
/// with empty state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crash {
    pub node: NodeId,
    pub at: f64,
    pub restart_at: Option<f64>,
}

impl Crash {
    pub fn new(node: NodeId, at: f64, restart_at: Option<f64>) -> Result<Crash> {
        if at < 0.0 {
            return err(format!("crash of {node:?}: at must be nonnegative"));
        }
        if restart_at.map_or(false, |r| r <= at) {
            return err(format!("crash of {node:?}: restart_at must be after at"));
        }
        Ok(Crash { node, at, restart_at })
    }
}

/// `count` distinct nodes crash at uniform times in `window` (by default,
/// while jobs arrive), each restarting `downtime` later if given.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomCrashes {
    pub count: usize,
    pub downtime: Option<f64>,
    pub window: Option<(f64, f64)>,
}

impl RandomCrashes {
    pub fn new(count: usize, downtime: Option<f64>, window: Option<(f64, f64)>) -> Result<RandomCrashes> {
        if downtime.map_or(false, |d| d <= 0.0) {
            return err("random_crashes: downtime must be positive");
        }
        if window.map_or(false, |(a, b)| !(0.0 <= a && a <= b)) {
            return err("random_crashes: window must be [start, end] with 0 <= start <= end");
        }
        Ok(RandomCrashes { count, downtime, window })
    }
}

/// A new node, `spec`, starts at `at` and joins the cluster.
#[derive(Clone, Debug, PartialEq)]
pub struct NodeJoin {
    pub spec: NodeSpec,
    pub at: f64,
}

impl NodeJoin {
    pub fn new(spec: NodeSpec, at: f64) -> Result<NodeJoin> {
        if at < 0.0 {
            return err("join times must be nonnegative");
        }
        Ok(NodeJoin { spec, at })
    }
    pub fn node(&self) -> NodeId {
        self.spec.node_id
    }
}

/// `node` leaves the cluster gracefully at `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NodeLeave {
    pub node: NodeId,
    pub at: f64,
}

impl NodeLeave {
    pub fn new(node: NodeId, at: f64) -> Result<NodeLeave> {
        if at < 0.0 {
            return err("leave times must be nonnegative");
        }
        Ok(NodeLeave { node, at })
    }
}

/// Faults to inject. Build with [`Scenario::new`], which orders and
/// validates them: crashes by time (crashes of one node never overlap),
/// partitions by time (those sharing a node never overlap), joins and
/// leaves by time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scenario {
    pub crashes: Vec<Crash>,
    pub random_crashes: Option<RandomCrashes>,
    pub partitions: Vec<Partition>,
    pub losses: Vec<MessageLoss>,
    pub joins: Vec<NodeJoin>,
    pub leaves: Vec<NodeLeave>,
}

impl Scenario {
    pub fn new(
        crashes: Vec<Crash>,
        random_crashes: Option<RandomCrashes>,
        partitions: Vec<Partition>,
        losses: Vec<MessageLoss>,
        joins: Vec<NodeJoin>,
        leaves: Vec<NodeLeave>,
    ) -> Result<Scenario> {
        let mut s = Scenario { crashes, random_crashes, partitions, losses, joins, leaves };
        s.crashes.sort_by(|a, b| a.at.total_cmp(&b.at));
        s.partitions.sort_by(|a, b| a.at.total_cmp(&b.at));
        s.joins.sort_by(|a, b| a.at.total_cmp(&b.at));
        s.leaves.sort_by(|a, b| a.at.total_cmp(&b.at));
        s.validate()?;
        Ok(s)
    }

    /// Check the cross-record invariants (records must be in time order).
    pub fn validate(&self) -> Result<()> {
        let mut last: Vec<Crash> = Vec::new();
        for crash in &self.crashes {
            if let Some(prev) = last.iter_mut().find(|c| c.node == crash.node) {
                if prev.restart_at.map_or(true, |r| crash.at <= r) {
                    return err(format!("{:?} crashes at {} while already down", crash.node, crash.at));
                }
                *prev = *crash;
            } else {
                last.push(*crash);
            }
        }
        for (i, first) in self.partitions.iter().enumerate() {
            for second in &self.partitions[i + 1..] {
                let shared: Vec<NodeId> = first.nodes.intersection(&second.nodes).copied().collect();
                if !shared.is_empty() && first.active(second.at) {
                    return err(format!("{:?} are in two partitions at {}", sorted_names(shared), second.at));
                }
            }
        }
        let mut seen = FxSet::default();
        for j in &self.joins {
            if !seen.insert(j.node()) {
                return err("a node joins at most once");
            }
        }
        let mut seen = FxSet::default();
        for l in &self.leaves {
            if !seen.insert(l.node) {
                return err("a node leaves at most once");
            }
        }
        for leave in &self.leaves {
            if let Some(j) = self.joins.iter().find(|j| j.node() == leave.node) {
                if leave.at <= j.at {
                    return err(format!("{:?} leaves before it joins", leave.node));
                }
            }
        }
        for l in &self.losses {
            l.validate()?;
        }
        Ok(())
    }

    /// Every node crashed by name.
    pub fn crashed(&self) -> FxSet<NodeId> {
        self.crashes.iter().map(|c| c.node).collect()
    }

    /// Every node that is ever cut off.
    pub fn partitioned(&self) -> FxSet<NodeId> {
        self.partitions.iter().flat_map(|p| p.nodes.iter().copied()).collect()
    }

    /// Nodes that join partway through, so are not in the initial cluster.
    pub fn joined(&self) -> FxSet<NodeId> {
        self.joins.iter().map(|j| j.node()).collect()
    }

    /// Every node named anywhere in the scenario.
    pub fn nodes(&self) -> FxSet<NodeId> {
        let mut named = self.crashed();
        named.extend(self.partitioned());
        named.extend(self.joined());
        named.extend(self.leaves.iter().map(|l| l.node));
        for loss in &self.losses {
            named.extend(loss.senders.iter().flatten().copied());
            named.extend(loss.receivers.iter().flatten().copied());
        }
        named
    }

    /// Nodes whose last crash has no restart, and nodes that left.
    pub fn down_at_end(&self) -> FxSet<NodeId> {
        let mut last: Vec<&Crash> = Vec::new();
        for c in &self.crashes {
            match last.iter_mut().find(|x| x.node == c.node) {
                Some(x) => *x = c,
                None => last.push(c),
            }
        }
        let mut down: FxSet<NodeId> = last.iter().filter(|c| c.restart_at.is_none()).map(|c| c.node).collect();
        down.extend(self.leaves.iter().map(|l| l.node));
        down
    }

    /// This scenario with `random_crashes` replaced by the crashes `seed`
    /// picks among `nodes` (minus nodes crashed by name). `horizon` is the
    /// last job arrival, the end of the default window.
    pub fn resolve(&self, seed: u64, nodes: &[NodeId], horizon: f64) -> Result<Scenario> {
        let Some(spec) = self.random_crashes else {
            return Ok(self.clone());
        };
        let named = self.crashed();
        let mut pool: Vec<NodeId> = nodes.iter().copied().filter(|n| !named.contains(n)).collect();
        pool.sort_by_key(|n| n.name());
        pool.dedup();
        if spec.count > pool.len() {
            return err(format!("random_crashes: {} crashes but {} nodes", spec.count, pool.len()));
        }
        let (start, end) = spec.window.unwrap_or((0.0, horizon));
        let mut rng = Rng::seeded(seed, &[], "crashes");
        let mut crashes = self.crashes.clone();
        for node in rng.sample(&pool, spec.count) {
            let at = rng.uniform(start, end);
            let restart_at = spec.downtime.map(|d| at + d);
            crashes.push(Crash::new(node, at, restart_at)?);
        }
        Scenario::new(
            crashes,
            None,
            self.partitions.clone(),
            self.losses.clone(),
            self.joins.clone(),
            self.leaves.clone(),
        )
    }
}

// ---- JSON ----------------------------------------------------------------

fn fields<'a>(entry: &'a Value, what: &str, required: &[&str], optional: &[&str]) -> Result<&'a Map<String, Value>> {
    let Some(map) = entry.as_object() else {
        return err(format!("{what} must be an object: {entry}"));
    };
    let mut unknown: Vec<&str> = map
        .keys()
        .map(String::as_str)
        .filter(|k| !required.contains(k) && !optional.contains(k))
        .collect();
    if !unknown.is_empty() {
        unknown.sort_unstable();
        return err(format!("unknown {what} fields: {unknown:?}"));
    }
    let mut missing: Vec<&str> = required.iter().copied().filter(|k| !map.contains_key(*k)).collect();
    if !missing.is_empty() {
        missing.sort_unstable();
        return err(format!("{what} needs {}: {entry}", missing.join(", ")));
    }
    Ok(map)
}

fn float(v: &Value, what: &str) -> Result<f64> {
    match v.as_f64() {
        Some(x) => Ok(x),
        None => err(format!("{what} must be a number: {v}")),
    }
}

fn opt_time(map: &Map<String, Value>, key: &str) -> Result<Option<f64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => float(v, key).map(Some),
    }
}

fn string(v: &Value, what: &str) -> Result<String> {
    match v.as_str() {
        Some(s) => Ok(s.to_owned()),
        None => err(format!("{what} must be a string: {v}")),
    }
}

fn names(v: Option<&Value>) -> Result<Option<Vec<String>>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => items.iter().map(|i| string(i, "name")).collect::<Result<Vec<_>>>().map(Some),
        Some(other) => err(format!("expected a list of names, not {other}")),
    }
}

fn node_set(v: Option<&Value>) -> Result<Option<FxSet<NodeId>>> {
    Ok(names(v)?.map(|n| n.iter().map(|s| NodeId::new(s)).collect()))
}

fn list<'a>(map: &'a Map<String, Value>, key: &str) -> Result<&'a [Value]> {
    match map.get(key) {
        None => Ok(&[]),
        Some(Value::Array(a)) => Ok(a),
        Some(other) => err(format!("{key} must be a list: {other}")),
    }
}

/// Parse a loss from decoded JSON, rejecting unknown fields.
pub fn loss_from_data(data: &Value) -> Result<MessageLoss> {
    let e = fields(data, "loss", &[], &["start", "end", "probability", "kinds", "senders", "receivers"])?;
    let loss = MessageLoss {
        start: opt_time(e, "start")?.unwrap_or(0.0),
        end: opt_time(e, "end")?,
        probability: opt_time(e, "probability")?.unwrap_or(1.0),
        // Kind names live for the whole program (a handful per scenario).
        kinds: names(e.get("kinds"))?
            .map(|k| k.into_iter().map(|s| &*Box::leak(s.into_boxed_str())).collect()),
        senders: node_set(e.get("senders"))?,
        receivers: node_set(e.get("receivers"))?,
    };
    loss.validate()?;
    Ok(loss)
}

/// The JSON form of a loss (inverse of [`loss_from_data`]; name lists sorted).
pub fn loss_to_data(loss: &MessageLoss) -> Value {
    let mut data = Map::new();
    data.insert("start".into(), json!(loss.start));
    data.insert("probability".into(), json!(loss.probability));
    if let Some(end) = loss.end {
        data.insert("end".into(), json!(end));
    }
    if let Some(kinds) = &loss.kinds {
        let mut v: Vec<&str> = kinds.iter().copied().collect();
        v.sort_unstable();
        data.insert("kinds".into(), json!(v));
    }
    for (key, set) in [("senders", &loss.senders), ("receivers", &loss.receivers)] {
        if let Some(set) = set {
            data.insert(key.into(), json!(sorted_names(set.iter().copied())));
        }
    }
    Value::Object(data)
}

/// Parse a scenario from decoded JSON, rejecting unknown fields.
pub fn scenario_from_data(data: &Value) -> Result<Scenario> {
    let data = fields(
        data,
        "scenario",
        &[],
        &["crashes", "random_crashes", "partitions", "losses", "joins", "leaves"],
    )?;
    let mut crashes = Vec::new();
    for entry in list(data, "crashes")? {
        let e = fields(entry, "crash", &["node", "at"], &["restart_at"])?;
        crashes.push(Crash::new(
            NodeId::new(&string(&e["node"], "node")?),
            float(&e["at"], "at")?,
            opt_time(e, "restart_at")?,
        )?);
    }
    let mut random_crashes = None;
    if let Some(entry) = data.get("random_crashes").filter(|v| !v.is_null()) {
        let e = fields(entry, "random_crashes", &["count"], &["downtime", "window"])?;
        let window = match e.get("window") {
            None | Some(Value::Null) => None,
            Some(Value::Array(w)) if w.len() == 2 => Some((float(&w[0], "window")?, float(&w[1], "window")?)),
            Some(_) => return err("random_crashes: window must be [start, end]"),
        };
        let count = float(&e["count"], "count")?;
        if count < 0.0 {
            return err("random_crashes: count must be nonnegative");
        }
        random_crashes = Some(RandomCrashes::new(count as usize, opt_time(e, "downtime")?, window)?);
    }
    let mut partitions = Vec::new();
    for entry in list(data, "partitions")? {
        let e = fields(entry, "partition", &["nodes", "at"], &["heal_at"])?;
        let nodes = node_set(e.get("nodes"))?.unwrap_or_default();
        partitions.push(Partition::new(nodes, float(&e["at"], "at")?, opt_time(e, "heal_at")?)?);
    }
    let losses = list(data, "losses")?.iter().map(loss_from_data).collect::<Result<Vec<_>>>()?;
    let mut joins = Vec::new();
    for entry in list(data, "joins")? {
        let e = fields(entry, "join", &["node", "at", "gpus"], &[])?;
        let Some(gpus) = e["gpus"].as_array() else {
            return err("join gpus must be a list");
        };
        let mut groups = Vec::new();
        for g in gpus {
            let g = fields(g, "gpu group", &["gpu_type", "count", "vram_gb"], &[])?;
            groups.push(GpuGroup {
                gpu_type: GpuType::new(&string(&g["gpu_type"], "gpu_type")?),
                count: float(&g["count"], "count")? as u32,
                vram_gb: float(&g["vram_gb"], "vram_gb")?,
            });
        }
        let spec = NodeSpec::new(NodeId::new(&string(&e["node"], "node")?), groups);
        joins.push(NodeJoin::new(spec, float(&e["at"], "at")?)?);
    }
    let mut leaves = Vec::new();
    for entry in list(data, "leaves")? {
        let e = fields(entry, "leave", &["node", "at"], &[])?;
        leaves.push(NodeLeave::new(NodeId::new(&string(&e["node"], "node")?), float(&e["at"], "at")?)?);
    }
    Scenario::new(crashes, random_crashes, partitions, losses, joins, leaves)
}

/// Parse a scenario from JSON text.
pub fn from_json(text: &str) -> Result<Scenario> {
    let value: Value = serde_json::from_str(text).map_err(|e| ScenarioError(e.to_string()))?;
    scenario_from_data(&value)
}

/// Load a scenario from a JSON file.
pub fn load_scenario(path: impl AsRef<Path>) -> Result<Scenario> {
    let text = std::fs::read_to_string(path.as_ref())
        .map_err(|e| ScenarioError(format!("{}: {e}", path.as_ref().display())))?;
    from_json(&text)
}

/// `Simulator::apply`, as a trait: `sim.rs` already has a private inherent
/// `apply` (event actions), which an inherent method here would clash with.
/// Import this trait (`use torch::scenarios::ApplyScenario`) to call
/// `sim.apply(&scenario, build, grace)`.
pub trait ApplyScenario {
    /// Inject `scenario`'s faults: schedule its crashes, joins and leaves,
    /// and add its partitions and losses. Resolve random crashes first
    /// ([`Scenario::resolve`]). Joins need `build`, which makes a node from
    /// its spec. Validation errors are returned before anything is scheduled.
    fn apply(
        &mut self,
        scenario: &Scenario,
        build: Option<&dyn Fn(&NodeSpec) -> Node>,
        grace: f64,
    ) -> Result<()>;
}

impl ApplyScenario for Simulator {
    fn apply(
        &mut self,
        scenario: &Scenario,
        build: Option<&dyn Fn(&NodeSpec) -> Node>,
        grace: f64,
    ) -> Result<()> {
        if scenario.random_crashes.is_some() {
            return err("resolve the scenario's random crashes first");
        }
        let joined = scenario.joined();
        let clash: Vec<NodeId> = joined.iter().copied().filter(|n| self.nodes.contains_key(n)).collect();
        if !clash.is_empty() {
            return err(format!("joining nodes already exist: {:?}", sorted_names(clash)));
        }
        let unknown: Vec<NodeId> = scenario
            .nodes()
            .into_iter()
            .filter(|n| !joined.contains(n) && !self.nodes.contains_key(n))
            .collect();
        if !unknown.is_empty() {
            return err(format!("the scenario names unknown nodes: {:?}", sorted_names(unknown)));
        }
        if !scenario.joins.is_empty() && build.is_none() {
            return err("the scenario has joins, so pass build");
        }
        if let Some(build) = build {
            for join in &scenario.joins {
                self.add_node(build(&join.spec), join.at);
            }
        }
        for leave in &scenario.leaves {
            self.leave(leave.node, leave.at, grace);
        }
        for crash in &scenario.crashes {
            self.crash(crash.node, crash.at, crash.restart_at);
        }
        self.partitions.extend(scenario.partitions.iter().cloned());
        self.losses.extend(scenario.losses.iter().cloned());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str) -> NodeId {
        NodeId::new(s)
    }
    fn set(items: &[&str]) -> FxSet<NodeId> {
        items.iter().map(|s| n(s)).collect()
    }
    fn crash(node: &str, at: f64, restart: Option<f64>) -> Crash {
        Crash { node: n(node), at, restart_at: restart }
    }
    fn parse(v: Value) -> Result<Scenario> {
        scenario_from_data(&v)
    }

    #[test]
    fn parses_every_section() {
        let s = parse(json!({
            "crashes": [{"node": "b", "at": 9}, {"node": "a", "at": 1, "restart_at": 4}, {"node": "a", "at": 6}],
            "random_crashes": {"count": 2, "downtime": 5, "window": [0, 20]},
            "partitions": [{"nodes": ["c", "d"], "at": 2, "heal_at": 8}],
            "losses": [{"probability": 0.5, "kinds": ["StatusPush"], "end": 3}],
        }))
        .unwrap();
        assert_eq!(s.crashes, vec![crash("a", 1.0, Some(4.0)), crash("a", 6.0, None), crash("b", 9.0, None)]);
        assert_eq!(s.random_crashes, Some(RandomCrashes { count: 2, downtime: Some(5.0), window: Some((0.0, 20.0)) }));
        assert_eq!(s.partitions, vec![Partition { nodes: set(&["c", "d"]), at: 2.0, heal_at: Some(8.0) }]);
        assert_eq!(s.losses.len(), 1);
        assert_eq!(s.losses[0].probability, 0.5);
        assert_eq!(s.losses[0].end, Some(3.0));
        assert!(s.losses[0].kinds.as_ref().unwrap().contains("StatusPush"));
        assert_eq!(s.crashed(), set(&["a", "b"]));
        assert_eq!(s.partitioned(), set(&["c", "d"]));
        assert_eq!(s.nodes(), set(&["a", "b", "c", "d"]));
        assert_eq!(s.down_at_end(), set(&["a", "b"]));
        assert_eq!(parse(json!({})).unwrap(), Scenario::default());
    }

    #[test]
    fn bad_scenarios_are_rejected() {
        let cases = [
            (json!({"crash": []}), "unknown scenario fields"),
            (json!({"crashes": [{"node": "a", "at": 1, "until": 2}]}), "unknown crash fields"),
            (json!({"crashes": [{"node": "a"}]}), "crash needs at"),
            (json!({"crashes": [{"node": "a", "at": -1}]}), "at must be nonnegative"),
            (json!({"crashes": [{"node": "a", "at": 2, "restart_at": 2}]}), "restart_at must be after at"),
            (
                json!({"crashes": [{"node": "a", "at": 1, "restart_at": 5}, {"node": "a", "at": 3}]}),
                "while already down",
            ),
            (json!({"crashes": [{"node": "a", "at": 1}, {"node": "a", "at": 3}]}), "while already down"),
            (json!({"random_crashes": {"count": 1, "downtime": 0}}), "downtime must be positive"),
            (json!({"random_crashes": {"count": 1, "window": [5, 1]}}), "window must be"),
            (json!({"partitions": [{"nodes": [], "at": 1}]}), "at least one node"),
            (json!({"partitions": [{"nodes": ["a"], "at": 3, "heal_at": 1}]}), "heal_at must be after"),
            (
                json!({"partitions": [{"nodes": ["a", "b"], "at": 1, "heal_at": 5}, {"nodes": ["b"], "at": 4}]}),
                "in two partitions",
            ),
            (json!({"losses": [{"probability": 2}]}), "probability"),
            (json!({"losses": [{"start": 3, "end": 1}]}), "end must be after"),
            (json!({"losses": [{"kinds": "StatusPush"}]}), "list of names"),
            (json!({"joins": [{"node": "z", "at": 1}]}), "join needs"),
        ];
        for (data, message) in cases {
            let e = parse(data.clone()).unwrap_err();
            assert!(e.0.contains(message), "{data}: {e} lacks {message:?}");
        }
    }

    #[test]
    fn bad_files_are_errors() {
        assert!(load_scenario("/nonexistent/missing.json").is_err());
        let e = from_json(r#"{"crashes": [{"node": "a"}]}"#).unwrap_err();
        assert!(e.0.contains("crash needs at"));
        assert!(from_json("not json").is_err());
    }

    #[test]
    fn parses_joins_and_leaves() {
        let s = parse(json!({
            "joins": [{"node": "z", "at": 3, "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]}],
            "leaves": [{"node": "a", "at": 5}, {"node": "z", "at": 9}],
        }))
        .unwrap();
        let group = GpuGroup { gpu_type: GpuType::new("A100"), count: 2, vram_gb: 80.0 };
        assert_eq!(s.joins, vec![NodeJoin { spec: NodeSpec::new(n("z"), vec![group]), at: 3.0 }]);
        assert_eq!(s.leaves, vec![NodeLeave { node: n("a"), at: 5.0 }, NodeLeave { node: n("z"), at: 9.0 }]);
        assert_eq!(s.joined(), set(&["z"]));
        assert_eq!(s.nodes(), set(&["a", "z"]));
        assert_eq!(s.down_at_end(), set(&["a", "z"]));
        let join = NodeJoin::new(NodeSpec::new(n("z"), vec![]), 3.0).unwrap();
        let leave = NodeLeave::new(n("z"), 2.0).unwrap();
        let e = Scenario::new(vec![], None, vec![], vec![], vec![join], vec![leave]).unwrap_err();
        assert!(e.0.contains("leaves before it joins"));
        let leaves = vec![NodeLeave::new(n("a"), 1.0).unwrap(), NodeLeave::new(n("a"), 2.0).unwrap()];
        let e = Scenario::new(vec![], None, vec![], vec![], vec![], leaves).unwrap_err();
        assert!(e.0.contains("at most once"));
    }

    #[test]
    fn apply_rejects_bad_scenarios() {
        let mut sim = Simulator::new(vec![], 0.02, 0, None);
        let join = NodeJoin::new(NodeSpec::new(n("z"), vec![]), 1.0).unwrap();
        let s = Scenario { joins: vec![join], ..Default::default() };
        assert!(sim.apply(&s, None, 2.0).unwrap_err().0.contains("pass build"));
        let rc = RandomCrashes { count: 1, downtime: None, window: None };
        let s = Scenario { random_crashes: Some(rc), ..Default::default() };
        assert!(sim.apply(&s, None, 2.0).unwrap_err().0.contains("resolve"));
        let loss = MessageLoss { senders: Some(set(&["zz"])), ..Default::default() };
        let s = Scenario { losses: vec![loss], ..Default::default() };
        assert!(sim.apply(&s, None, 2.0).unwrap_err().0.contains("unknown nodes"));
        let p = Partition::new([n("q")], 1.0, None).unwrap();
        let s = Scenario { partitions: vec![p], ..Default::default() };
        sim.apply(&s, None, 2.0).unwrap_err();
        assert!(sim.partitions.is_empty());
        sim.apply(&Scenario::default(), None, 2.0).unwrap();
    }

    #[test]
    fn losses_round_trip_through_data() {
        let loss = MessageLoss {
            start: 1.0,
            end: Some(2.0),
            probability: 0.3,
            senders: Some(set(&["a"])),
            receivers: Some(set(&["b", "c"])),
            ..Default::default()
        };
        let text = loss_to_data(&loss).to_string();
        assert_eq!(loss_from_data(&serde_json::from_str(&text).unwrap()).unwrap(), loss);
        assert_eq!(loss_to_data(&MessageLoss::default()), json!({"start": 0.0, "probability": 1.0}));
    }

    #[test]
    fn random_crashes_resolve_per_seed() {
        let s = Scenario {
            crashes: vec![crash("a", 1.0, None)],
            random_crashes: Some(RandomCrashes { count: 2, downtime: Some(5.0), window: Some((10.0, 20.0)) }),
            ..Default::default()
        };
        let nodes: Vec<NodeId> = ["a", "b", "c", "d", "e"].iter().map(|x| n(x)).collect();
        let first = s.resolve(7, &nodes, 99.0).unwrap();
        assert_eq!(first, s.resolve(7, &nodes, 99.0).unwrap());
        assert!(first.random_crashes.is_none());
        let picked: Vec<&Crash> = first.crashes.iter().filter(|c| c.node != n("a")).collect();
        assert_eq!(first.crashes.len(), 3);
        assert_eq!(picked.iter().map(|c| c.node).collect::<FxSet<_>>().len(), 2);
        assert!(picked.iter().all(|c| (10.0..=20.0).contains(&c.at) && c.restart_at == Some(c.at + 5.0)));
        assert!((8..12).any(|seed| s.resolve(seed, &nodes, 99.0).unwrap() != first));
        assert!(s.resolve(7, &nodes[..2], 99.0).unwrap_err().0.contains("2 crashes but 1 nodes"));
        assert_eq!(Scenario::default().resolve(7, &nodes, 99.0).unwrap(), Scenario::default());
    }

    #[test]
    fn random_crashes_default_to_while_jobs_arrive() {
        let rc = RandomCrashes { count: 2, downtime: None, window: None };
        let s = Scenario { random_crashes: Some(rc), ..Default::default() };
        let nodes = [n("b"), n("a"), n("c")];
        let r = s.resolve(3, &nodes, 20.0).unwrap();
        assert_eq!(r.crashes.len(), 2);
        assert!(r.crashes.iter().all(|c| (0.0..=20.0).contains(&c.at) && c.restart_at.is_none()));
    }

    #[test]
    fn partitions_cut_both_ways_but_not_inside() {
        let p = vec![Partition::new([n("a"), n("b")], 1.0, Some(3.0)).unwrap()];
        let mut rng = Rng::new(0);
        let mut d = |t, a: &str, b: &str| is_dropped(&[], &p, &mut rng, t, n(a), n(b), "X");
        assert!(d(2.0, "a", "c"));
        assert!(d(2.0, "c", "b"));
        assert!(!d(2.0, "a", "b"));
        assert!(!d(3.0, "a", "c"));
        assert!(!d(0.5, "a", "c"));
    }

    #[test]
    fn loss_matching_and_probability() {
        let mut kinds = FxSet::default();
        kinds.insert("StatusPush");
        let l = MessageLoss { end: Some(5.0), kinds: Some(kinds), ..Default::default() };
        let mut rng = Rng::new(1);
        let ls = [l];
        assert!(is_dropped(&ls, &[], &mut rng, 1.0, n("a"), n("b"), "StatusPush"));
        assert!(!is_dropped(&ls, &[], &mut rng, 1.0, n("a"), n("b"), "Heartbeat"));
        assert!(!is_dropped(&ls, &[], &mut rng, 5.0, n("a"), n("b"), "StatusPush"));
        let half = [MessageLoss { probability: 0.5, ..Default::default() }];
        let dropped = (0..2000).filter(|_| is_dropped(&half, &[], &mut rng, 0.0, n("a"), n("b"), "X")).count();
        assert!((800..1200).contains(&dropped));
    }
}
