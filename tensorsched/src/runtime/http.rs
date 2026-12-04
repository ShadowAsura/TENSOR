//! Run one node as an HTTP service.
//!
//! Each process hosts one [`Node`]. Messages travel as [`codec`] bytes in
//! `POST /messages`, with the sender in the `X-Tensor-Sender` header. A
//! single thread feeds events to the node one at a time, so the node's
//! one-event-at-a-time guarantee holds just as in the simulator. (The node
//! is not `Send`, so it lives on that thread; HTTP handlers, timers,
//! executions and outgoing sends run on tokio and talk to it through a
//! command queue.)
//!
//! The API: `POST /messages`, `POST /jobs` (also `POST /submit`),
//! `POST /leave`, `GET /jobs`, `/status`, `/observations?since=`,
//! `/metrics`, `/health`, and, when fault injection is on, `PUT /faults`
//! (also `POST`). Every endpoint except `/health` requires the configured
//! bearer token; `/health` stays public so orchestration can check liveness.
//! With an admin token as well, `/messages`, `/leave` and `/faults` require it.
//!
//! A node leaves gracefully on `POST /leave`, or when the process is asked
//! to stop (SIGTERM, as from `docker compose stop`): it handles `Leave`,
//! keeps running for `leave_grace` seconds so others hear about it and its
//! jobs are handed off, then stops handling events.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};
use tokio::task::AbortHandle;

use crate::codec;
use crate::types::events::{Action, Event, TimerKey};
use crate::types::ids::NodeId;
use crate::types::messages::Message;
use crate::types::metrics::Metric;
use crate::node::Node;
use crate::scenarios::{is_dropped, loss_from_data, loss_to_data, MessageLoss};
use crate::util::{FxMap, Rng};

pub const SENDER_HEADER: &str = "x-tensor-sender";
/// The sender's own base URL, so the receiver can answer a node it has no
/// other way to find (see `Core::learn_address`).
pub const SENDER_ADDRESS_HEADER: &str = "x-tensor-sender-address";
/// Bearer authentication protects every API endpoint except `/health`.
pub const AUTHORIZATION_HEADER: &str = "authorization";

/// How a node's runtime behaves.
#[derive(Clone)]
pub struct Options {
    /// Multiplies every job's runtime, so demos can run simulated jobs
    /// faster than real time.
    pub execution_scale: f64,
    /// Timeout of one outgoing request.
    pub timeout: Duration,
    /// Accept `PUT /faults`, which makes this node drop messages.
    pub fault_injection: bool,
    /// Seconds a leaving node keeps running so its departure spreads.
    pub leave_grace: f64,
    /// Most addresses learned from senders that are kept.
    pub learned_limit: usize,
    /// Shared bearer token required on every endpoint except `/health`.
    /// Nodes also present it on node-to-node `/messages` requests.
    pub auth_token: Option<String>,
    /// If set, `/messages`, `/leave` and `/faults` require this token instead,
    /// and nodes present it to each other. It works everywhere `auth_token`
    /// does.
    pub admin_token: Option<String>,
}

impl std::fmt::Debug for Options {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Options")
            .field("execution_scale", &self.execution_scale)
            .field("timeout", &self.timeout)
            .field("fault_injection", &self.fault_injection)
            .field("leave_grace", &self.leave_grace)
            .field("learned_limit", &self.learned_limit)
            .field("auth_token", &self.auth_token.as_ref().map(|_| "<redacted>"))
            .field("admin_token", &self.admin_token.as_ref().map(|_| "<redacted>"))
            .finish()
    }
}

impl Default for Options {
    fn default() -> Options {
        Options {
            execution_scale: 1.0,
            timeout: Duration::from_secs(5),
            fault_injection: false,
            leave_grace: 2.0,
            learned_limit: 256,
            auth_token: None,
            admin_token: None,
        }
    }
}

/// Counters by message kind name.
type Counter = BTreeMap<&'static str, u64>;

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub messages_sent: Counter,
    pub bytes_sent: Counter,
    pub messages_received: Counter,
    pub send_failures: Counter,
    pub dropped: Counter,
}

/// A metric a node recorded, with when and where.
struct Observation {
    time: f64,
    node_id: NodeId,
    metric: Metric,
}

struct Losses {
    losses: Vec<MessageLoss>,
    rng: Rng,
}

struct Inner {
    node_id: NodeId,
    has_scheduler: bool,
    options: Options,
    tx: mpsc::UnboundedSender<Cmd>,
    left: AtomicBool,
    started_at: f64,
    client: reqwest::Client,
    stats: Mutex<Stats>,
    losses: Mutex<Losses>,
    observations: Mutex<Vec<Observation>>,
}

enum Cmd {
    Event(Event),
    Timer(TimerKey, u64),
    Learn(NodeId, String),
    Query(Box<dyn FnOnce(&Core) + Send>),
    Left,
    Shutdown,
}

/// Wall-clock time in seconds.
///
/// It must be shared across nodes, not per process: staleness compares a
/// record's `observed_at`, stamped by another node, with this node's `now`.
/// Like the design, this assumes loosely synchronized clocks.
pub fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn warn(message: String) {
    eprintln!("WARNING tensor: {message}");
}

/// Drives one node with real time, real timers and HTTP messages. Cheap to
/// clone; all clones are the same node.
///
/// `addresses` maps node ids to base URLs; nodes missing there are looked
/// up in membership (`Node::address_of`), then among the addresses senders
/// gave (learned). A message to a node with no known address, or one whose
/// POST fails, is dropped and counted in `send_failures`, like a message
/// lost on the network.
///
/// With `fault_injection`, [`Runtime::inject`] installs message losses (as
/// in the simulator, with times on this node's wall clock): matching
/// messages are counted as sent, then dropped and counted in `dropped`
/// instead of being posted.
#[derive(Clone)]
pub struct Runtime(Arc<Inner>);

impl Runtime {
    /// Build the node with `build` (on the node's own thread, since nodes
    /// are not `Send`), deliver `Boot`, and start handling events. `build`
    /// returns the node and the config's addresses.
    pub async fn start<F>(build: F, options: Options) -> Result<Runtime, String>
    where
        F: FnOnce() -> Result<(Node, Vec<(NodeId, String)>), String> + Send + 'static,
    {
        if !(options.execution_scale > 0.0) {
            return Err("execution_scale must be positive".into());
        }
        if !(options.leave_grace >= 0.0) {
            return Err("leave_grace must be nonnegative".into());
        }
        if options.learned_limit < 1 {
            return Err("learned_limit must be positive".into());
        }
        if let Some(token) = &options.auth_token {
            validate_token(token)?;
        }
        if let Some(admin) = &options.admin_token {
            validate_token(admin)?;
            match &options.auth_token {
                None => return Err("admin_token needs an auth_token".into()),
                Some(token) if token == admin => return Err("admin_token must differ from auth_token".into()),
                Some(_) => {}
            }
        }
        let client = reqwest::Client::builder()
            .timeout(options.timeout)
            // No keep-alive: a pooled connection outlives the peer process or
            // network it was opened to (after a restart, or a partition that
            // healed), and requests on it fail or hang. A fresh connection
            // per message always reaches the peer as it is now.
            .pool_max_idle_per_host(0)
            .build()
            .map_err(|e| e.to_string())?;
        let handle = Handle::current();
        let (tx, rx) = mpsc::unbounded_channel();
        let (ready_tx, ready_rx) = oneshot::channel();
        let thread_tx = tx.clone();
        std::thread::Builder::new()
            .name("tensor-node".into())
            .spawn(move || {
                let (node, addresses) = match build() {
                    Ok(built) => built,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let inner = Arc::new(Inner {
                    node_id: node.node_id(),
                    has_scheduler: node.scheduler.is_some(),
                    options,
                    tx: thread_tx,
                    left: AtomicBool::new(false),
                    started_at: now(),
                    client,
                    stats: Mutex::new(Stats::default()),
                    losses: Mutex::new(Losses { losses: Vec::new(), rng: Rng::seeded(0, &[], "loss") }),
                    observations: Mutex::new(Vec::new()),
                });
                let core = Core {
                    node,
                    addresses: addresses
                        .into_iter()
                        .map(|(id, url)| (id, url.trim_end_matches('/').to_owned()))
                        .collect(),
                    learned: IndexMap::new(),
                    timers: FxMap::default(),
                    next_generation: 0,
                    inner: inner.clone(),
                    handle,
                };
                let _ = ready_tx.send(Ok(inner));
                core.run(rx);
            })
            .map_err(|e| e.to_string())?;
        let inner = ready_rx.await.map_err(|_| "the node thread died".to_string())??;
        let runtime = Runtime(inner);
        runtime.deliver(Event::Boot);
        Ok(runtime)
    }

    pub fn node_id(&self) -> NodeId {
        self.0.node_id
    }

    pub fn left(&self) -> bool {
        self.0.left.load(Ordering::SeqCst)
    }

    pub fn leave_grace(&self) -> f64 {
        self.0.options.leave_grace
    }

    pub fn fault_injection(&self) -> bool {
        self.0.options.fault_injection
    }

    /// Queue an event for the node (from the network, a timer, or a client).
    pub fn deliver(&self, event: Event) {
        let _ = self.0.tx.send(Cmd::Event(event));
    }

    /// Leave the cluster gracefully: deliver `Leave`, keep running for
    /// `leave_grace` seconds, then stop handling events. Does nothing if
    /// the node already left.
    pub async fn leave(&self) {
        if self.left() {
            return;
        }
        self.deliver(Event::Leave);
        tokio::time::sleep(Duration::from_secs_f64(self.0.options.leave_grace)).await;
        self.0.left.store(true, Ordering::SeqCst);
        let _ = self.0.tx.send(Cmd::Left);
    }

    /// Stop the node's thread. Pending timers and sends are abandoned.
    pub fn close(&self) {
        self.0.left.store(true, Ordering::SeqCst);
        let _ = self.0.tx.send(Cmd::Shutdown);
    }

    /// A copy of the message counters.
    pub fn stats(&self) -> Stats {
        self.0.stats.lock().unwrap().clone()
    }

    /// Replace the injected message losses; `seed` seeds random drops.
    pub fn inject(&self, losses: Vec<MessageLoss>, seed: Option<u64>) -> Result<(), String> {
        if !self.fault_injection() {
            return Err("fault injection is off".into());
        }
        let seed = seed.unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
        *self.0.losses.lock().unwrap() = Losses { losses, rng: Rng::seeded(seed, &[], "loss") };
        Ok(())
    }

    /// Run `f` on the node's thread and return its result (`None` if the
    /// node has stopped).
    pub async fn query<R: Send + 'static>(&self, f: impl FnOnce(&Core) -> R + Send + 'static) -> Option<R> {
        let (tx, rx) = oneshot::channel();
        let command = Cmd::Query(Box::new(move |core| {
            let _ = tx.send(f(core));
        }));
        self.0.tx.send(command).ok()?;
        rx.await.ok()
    }

    /// Remember the address a sender gave, to answer it with (see
    /// `Core::learn_address`).
    pub fn learn_address(&self, node_id: NodeId, url: String) {
        let _ = self.0.tx.send(Cmd::Learn(node_id, url));
    }

    fn metrics_value(&self, core: &Core) -> Value {
        let stats = self.0.stats.lock().unwrap().clone();
        let mut members = Map::new();
        let mut view = core.node.membership.members();
        view.sort_by(|a, b| a.node_id.name().cmp(b.node_id.name()));
        for member in view {
            members.insert(member.node_id.name().to_owned(), serde_json::to_value(member).unwrap_or(Value::Null));
        }
        json!({
            "node_id": self.node_id().name(),
            "uptime": now() - self.0.started_at,
            "messages_sent": stats.messages_sent,
            "bytes_sent": stats.bytes_sent,
            "messages_received": stats.messages_received,
            "send_failures": stats.send_failures,
            "dropped": stats.dropped,
            "observations": self.0.observations.lock().unwrap().len(),
            "learned_addresses": core.learned.len(),
            "left": self.left(),
            "members": members,
        })
    }
}

/// The node and everything only its thread touches.
pub struct Core {
    pub node: Node,
    addresses: FxMap<NodeId, String>,
    /// sender -> base URL, from `SENDER_ADDRESS_HEADER`, oldest first
    learned: IndexMap<NodeId, String>,
    timers: FxMap<TimerKey, (u64, AbortHandle)>,
    next_generation: u64,
    inner: Arc<Inner>,
    handle: Handle,
}

impl Core {
    fn run(mut self, mut rx: mpsc::UnboundedReceiver<Cmd>) {
        let mut out: Vec<Action> = Vec::new();
        while let Some(cmd) = rx.blocking_recv() {
            match cmd {
                Cmd::Event(event) => self.handle_event(&event, &mut out),
                Cmd::Timer(key, generation) => {
                    if self.timers.get(&key).is_some_and(|(g, _)| *g == generation) {
                        self.timers.remove(&key);
                        self.handle_event(&Event::TimerFired(key), &mut out);
                    }
                }
                Cmd::Learn(id, url) => self.learn_address(id, &url),
                Cmd::Query(f) => f(&self),
                Cmd::Left => self.cancel_all_timers(),
                Cmd::Shutdown => {
                    self.cancel_all_timers();
                    return;
                }
            }
        }
    }

    fn handle_event(&mut self, event: &Event, out: &mut Vec<Action>) {
        if self.inner.left.load(Ordering::SeqCst) {
            return;
        }
        out.clear();
        self.node.handle(event, now(), out);

        let actions = std::mem::take(out);
        for action in actions {
            self.apply(action);
        }
    }

    fn cancel_all_timers(&mut self) {
        for (_, (_, handle)) in self.timers.drain() {
            handle.abort();
        }
    }

    fn apply(&mut self, action: Action) {
        let me = self.inner.node_id;
        match action {
            Action::Send { to, msg } => {
                if to == me {
                    let _ = self.inner.tx.send(Cmd::Event(Event::Received { sender: me, msg }));
                } else {
                    let url = self.url_of(to);
                    let own = self.own_address();
                    self.handle.spawn(send_message(self.inner.clone(), to, msg, url, own));
                }
            }
            Action::SetTimer { key, delay } => {
                if let Some((_, old)) = self.timers.remove(&key) {
                    old.abort();
                }
                self.next_generation += 1;
                let generation = self.next_generation;
                let tx = self.inner.tx.clone();
                let task = self.handle.spawn(async move {
                    tokio::time::sleep(Duration::from_secs_f64(delay.max(0.0))).await;
                    let _ = tx.send(Cmd::Timer(key, generation));
                });
                self.timers.insert(key, (generation, task.abort_handle()));
            }
            Action::CancelTimer { key } => {
                if let Some((_, old)) = self.timers.remove(&key) {
                    old.abort();
                }
            }
            Action::Execute { reservation_id, job, gpu_type, .. } => {
                let Some(runtime) = job.runtime_on(gpu_type) else {
                    warn(format!("node {me}: job {} cannot run on {gpu_type}", job.job_id));
                    return;
                };
                let duration = runtime * self.inner.options.execution_scale;
                let tx = self.inner.tx.clone();
                self.handle.spawn(async move {
                    tokio::time::sleep(Duration::from_secs_f64(duration.max(0.0))).await;
                    let finished = Event::ExecutionFinished { reservation_id, succeeded: true, reason: None };
                    let _ = tx.send(Cmd::Event(finished));
                });
            }
            Action::Observe(metric) => {
                self.inner.observations.lock().unwrap().push(Observation { time: now(), node_id: me, metric });
            }
        }
    }

    /// Where to POST a message for `to`: the config, then membership, then
    /// what senders told us.
    fn url_of(&self, to: NodeId) -> Option<String> {
        self.addresses
            .get(&to)
            .map(String::as_str)
            .or_else(|| self.node.address_of(to))
            .or_else(|| self.learned.get(&to).map(String::as_str))
            .map(|u| u.trim_end_matches('/').to_owned())
    }

    /// The base URL this node tells the nodes it sends to.
    fn own_address(&self) -> Option<String> {
        self.addresses.get(&self.inner.node_id).cloned().or_else(|| self.node.info.address.clone())
    }

    /// The addresses learned from senders, oldest first.
    pub fn learned(&self) -> Vec<(NodeId, String)> {
        self.learned.iter().map(|(id, url)| (*id, url.clone())).collect()
    }

    /// Remember the address a sender gave, to answer it with. A node in
    /// another cell that forwards a job to us, or probes us as a contact, is
    /// not one of our members, so membership cannot say where it is. Senders
    /// we can already find (in the config, or in membership) are not kept.
    /// At most `learned_limit` are, the most recently heard from, so the
    /// table does not grow with the cluster. The cluster is trusted: a
    /// sender can claim any address.
    pub fn learn_address(&mut self, node_id: NodeId, url: &str) {
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            return;
        }
        if self.addresses.contains_key(&node_id) || self.node.address_of(node_id).is_some() {
            return;
        }
        self.learned.shift_remove(&node_id);
        self.learned.insert(node_id, url.trim_end_matches('/').to_owned());
        while self.learned.len() > self.inner.options.learned_limit {
            self.learned.shift_remove_index(0);
        }
    }
}

fn validate_token(token: &str) -> Result<(), String> {
    if token.len() < 16 {
        return Err("auth_token must be at least 16 characters".into());
    }
    if token.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("auth_token must not contain whitespace or control characters".into());
    }
    Ok(())
}

fn constant_time_eq(left: &str, right: &str) -> bool {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    if left.len() != right.len() {
        return false;
    }
    left.iter().zip(right).fold(0u8, |different, (a, b)| different | (a ^ b)) == 0
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let value = headers.get(AUTHORIZATION_HEADER)?.to_str().ok()?;
    let (scheme, token) = value.split_once(char::is_whitespace)?;
    (scheme.eq_ignore_ascii_case("bearer") && !token.is_empty()).then_some(token)
}

/// Let in a request that carries the user or the admin token.
fn require_auth(rt: &Runtime, headers: &HeaderMap) -> Result<(), Response> {
    let options = &rt.0.options;
    if options.auth_token.is_none() || carries(headers, &options.auth_token) || carries(headers, &options.admin_token) {
        Ok(())
    } else {
        Err(unauthorized())
    }
}

/// Let in a request that may control the cluster: the admin token if one is
/// configured, and otherwise whatever `require_auth` accepts.
fn require_admin(rt: &Runtime, headers: &HeaderMap) -> Result<(), Response> {
    let options = &rt.0.options;
    if options.admin_token.is_none() {
        require_auth(rt, headers)
    } else if carries(headers, &options.admin_token) {
        Ok(())
    } else if carries(headers, &options.auth_token) {
        Err(error(StatusCode::FORBIDDEN, "this needs the admin token"))
    } else {
        Err(unauthorized())
    }
}

fn carries(headers: &HeaderMap, expected: &Option<String>) -> bool {
    match (bearer_token(headers), expected) {
        (Some(token), Some(expected)) => constant_time_eq(expected, token),
        _ => false,
    }
}

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [(axum::http::header::WWW_AUTHENTICATE, "Bearer")],
        Json(json!({"detail": "missing or invalid bearer token"})),
    )
        .into_response()
}

fn count(stats: &Mutex<Stats>, pick: impl FnOnce(&mut Stats) -> &mut Counter, kind: &'static str, by: u64) {
    *pick(&mut stats.lock().unwrap()).entry(kind).or_default() += by;
}

async fn send_message(inner: Arc<Inner>, to: NodeId, msg: Message, url: Option<String>, own: Option<String>) {
    let kind = msg.kind_name();
    let me = inner.node_id;
    let Some(url) = url else {
        count(&inner.stats, |s| &mut s.send_failures, kind, 1);
        warn(format!("node {me}: no address for {to}; dropped {kind}"));
        return;
    };
    let body = match codec::encode(&msg) {
        Ok(body) => body,
        Err(e) => {
            count(&inner.stats, |s| &mut s.send_failures, kind, 1);
            warn(format!("node {me}: {e}"));
            return;
        }
    };
    count(&inner.stats, |s| &mut s.messages_sent, kind, 1);
    count(&inner.stats, |s| &mut s.bytes_sent, kind, body.len() as u64);
    {
        let mut losses = inner.losses.lock().unwrap();
        if !losses.losses.is_empty() {
            let Losses { losses, rng } = &mut *losses;
            if is_dropped(losses, &[], rng, now(), me, to, kind) {
                count(&inner.stats, |s| &mut s.dropped, kind, 1);
                return;
            }
        }
    }
    let mut request = inner
        .client
        .post(format!("{url}/messages"))
        .header("content-type", "application/json")
        .header(SENDER_HEADER, me.name());
    if let Some(token) = inner.options.admin_token.as_ref().or(inner.options.auth_token.as_ref()) {
        request = request.header(AUTHORIZATION_HEADER, format!("Bearer {token}"));
    }
    if let Some(own) = own {
        request = request.header(SENDER_ADDRESS_HEADER, own);
    }
    let result = match request.body(body).send().await {
        Ok(response) => response.error_for_status().map(|_| ()),
        Err(e) => Err(e),
    };
    if let Err(e) = result {
        count(&inner.stats, |s| &mut s.send_failures, kind, 1);
        warn(format!("node {me}: sending {kind} to {to} failed: {e}"));
    }
}

// ---- the HTTP API -----------------------------------------------------------

fn error(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(json!({ "detail": detail.into() }))).into_response()
}

/// The HTTP API for one node.
pub fn router(runtime: Runtime) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/messages", post(receive))
        .route("/jobs", post(submit).get(jobs))
        .route("/submit", post(submit))
        .route("/leave", post(leave))
        .route("/status", get(status))
        .route("/observations", get(observations))
        .route("/faults", axum::routing::put(faults).post(faults))
        .route("/metrics", get(metrics))
        .with_state(runtime)
}

async fn health(State(rt): State<Runtime>) -> Json<Value> {
    Json(json!({"node_id": rt.node_id().name(), "ok": true}))
}

async fn receive(State(rt): State<Runtime>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(response) = require_admin(&rt, &headers) {
        return response;
    }
    if rt.left() {
        return error(StatusCode::GONE, format!("{} left the cluster", rt.node_id()));
    }
    let sender = headers.get(SENDER_HEADER).and_then(|v| v.to_str().ok()).filter(|s| !s.is_empty());
    let Some(sender) = sender else {
        return error(StatusCode::BAD_REQUEST, "missing X-Tensor-Sender header");
    };
    let msg = match codec::decode(&body) {
        Ok(msg) => msg,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.to_string()),
    };
    let sender = NodeId::new(sender);
    count(&rt.0.stats, |s| &mut s.messages_received, msg.kind_name(), 1);
    if let Some(address) = headers.get(SENDER_ADDRESS_HEADER).and_then(|v| v.to_str().ok()) {
        rt.learn_address(sender, address.to_owned());
    }
    rt.deliver(Event::Received { sender, msg });
    StatusCode::ACCEPTED.into_response()
}

/// Submit a job, given as the fields of `Job`.
async fn submit(State(rt): State<Runtime>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(response) = require_auth(&rt, &headers) {
        return response;
    }
    if rt.left() {
        return error(StatusCode::GONE, format!("{} left the cluster", rt.node_id()));
    }
    if !rt.0.has_scheduler {
        return error(StatusCode::CONFLICT, format!("{} does not schedule jobs", rt.node_id()));
    }
    let job = match codec::decode_job(&body) {
        Ok(job) => job,
        Err(e) => return error(StatusCode::UNPROCESSABLE_ENTITY, format!("invalid job: {e}")),
    };
    let job_id = job.job_id;
    rt.deliver(Event::JobSubmitted(Arc::new(job)));
    (StatusCode::ACCEPTED, Json(json!({"job_id": job_id.name(), "node_id": rt.node_id().name()}))).into_response()
}

/// Leave the cluster gracefully. The node stops handling events
/// `leave_grace` seconds later; the process keeps serving reads.
async fn leave(State(rt): State<Runtime>, headers: HeaderMap) -> Response {
    if let Err(response) = require_admin(&rt, &headers) {
        return response;
    }
    if !rt.left() {
        let runtime = rt.clone();
        tokio::spawn(async move { runtime.leave().await });
    }
    (StatusCode::ACCEPTED, Json(json!({"node_id": rt.node_id().name(), "leave_grace": rt.leave_grace()}))).into_response()
}

/// Jobs this node's scheduler holds and has not finished (none for a node
/// without a scheduler).
async fn jobs(State(rt): State<Runtime>, headers: HeaderMap) -> Response {
    if let Err(response) = require_auth(&rt, &headers) {
        return response;
    }
    let owned = rt
        .query(|core| {
            let mut names: Vec<&'static str> =
                core.node.scheduler.as_ref().map_or_else(Vec::new, |s| s.owned_jobs()).into_iter().map(|j| j.name()).collect();
            names.sort_unstable();
            names
        })
        .await
        .unwrap_or_default();
    Json(json!({"node_id": rt.node_id().name(), "jobs": owned})).into_response()
}

/// This node's own worker status, or null for a node without GPUs.
async fn status(State(rt): State<Runtime>, headers: HeaderMap) -> Response {
    if let Err(response) = require_auth(&rt, &headers) {
        return response;
    }
    let local = rt
        .query(|core| core.node.worker.as_ref().map(|w| serde_json::to_value(&*w.status(now())).unwrap_or(Value::Null)))
        .await
        .flatten();
    Json(json!({"node_id": rt.node_id().name(), "status": local})).into_response()
}

#[derive(serde::Deserialize)]
struct Since {
    #[serde(default)]
    since: i64,
}

/// Metrics this node recorded, starting at index `since`.
async fn observations(State(rt): State<Runtime>, headers: HeaderMap, Query(q): Query<Since>) -> Response {
    if let Err(response) = require_auth(&rt, &headers) {
        return response;
    }
    let observed = rt.0.observations.lock().unwrap();
    let entries: Vec<Value> = observed
        .iter()
        .skip(q.since.max(0) as usize)
        .map(|o| {
            json!({
                "time": o.time,
                "node_id": o.node_id.name(),
                "type": o.metric.name(),
                "metric": serde_json::to_value(&o.metric).unwrap_or(Value::Null),
            })
        })
        .collect();
    Json(json!({"next": q.since + entries.len() as i64, "observations": entries})).into_response()
}

fn parse_faults(body: &[u8]) -> Result<(Vec<MessageLoss>, Option<u64>), String> {
    let data: Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let Some(object) = data.as_object().filter(|o| o.keys().all(|k| k == "losses" || k == "seed")) else {
        return Err(r#"expected {"losses": [...], "seed": ...}"#.into());
    };
    let losses = match object.get("losses") {
        None => Vec::new(),
        Some(Value::Array(entries)) => {
            entries.iter().map(|e| loss_from_data(e).map_err(|e| e.to_string())).collect::<Result<_, _>>()?
        }
        Some(other) => return Err(format!("losses must be a list: {other}")),
    };
    let seed = match object.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_i64().map(|n| n as u64).or_else(|| v.as_u64()).ok_or_else(|| format!("seed must be an integer: {v}"))?),
    };
    Ok((losses, seed))
}

/// Replace the injected message losses: `{"losses": [...], "seed": 1}`,
/// each loss as in a scenario file, with times on this node's wall clock.
/// Only when the node runs with fault injection enabled.
async fn faults(State(rt): State<Runtime>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(response) = require_admin(&rt, &headers) {
        return response;
    }
    if !rt.fault_injection() {
        return error(StatusCode::FORBIDDEN, "fault injection is off");
    }
    let (losses, seed) = match parse_faults(&body) {
        Ok(parsed) => parsed,
        Err(e) => return error(StatusCode::UNPROCESSABLE_ENTITY, format!("invalid faults: {e}")),
    };
    let echoed: Vec<Value> = losses.iter().map(loss_to_data).collect();
    if let Err(e) = rt.inject(losses, seed) {
        return error(StatusCode::FORBIDDEN, e);
    }
    Json(json!({"node_id": rt.node_id().name(), "losses": echoed})).into_response()
}

async fn metrics(State(rt): State<Runtime>, headers: HeaderMap) -> Response {
    if let Err(response) = require_auth(&rt, &headers) {
        return response;
    }
    let runtime = rt.clone();
    match rt.query(move |core| runtime.metrics_value(core)).await {
        Some(value) => Json(value).into_response(),
        None => error(StatusCode::SERVICE_UNAVAILABLE, "node stopped"),
    }
}
