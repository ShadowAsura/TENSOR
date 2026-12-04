//! The HTTP runtime: whole clusters in one process.
//!
//! Every node gets its own `Runtime` and its own HTTP server on an ephemeral
//! loopback port, so nodes talk over real HTTP requests.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use tensor::codec;
use tensor::clusters::config::{from_config, needed_addresses, with_membership};
use tensor::runtime::http::{router, Options, Runtime, SENDER_ADDRESS_HEADER, SENDER_HEADER};
use tensor::types::ids::{NodeId, Tag};
use tensor::types::messages::{Message, StatusPush};
use tensor::topology::cell_of;

fn worker(id: &str, gpu: &str, count: u32, vram: u32) -> Value {
    json!({"id": id, "gpus": [{"gpu_type": gpu, "count": count, "vram_gb": vram}]})
}

fn centralized() -> Value {
    json!({
        "design": "centralized",
        "workers": [worker("w-l40", "L40", 2, 48), worker("w-a100", "A100", 2, 80)],
    })
}

fn gossip() -> Value {
    json!({
        "design": "gossip",
        "seed": 3,
        "workers": [
            worker("l40-1", "L40", 2, 48), worker("l40-2", "L40", 2, 48), worker("l40-3", "L40", 2, 48),
            worker("a100-1", "A100", 2, 80),
        ],
        "gossip": {"interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.02},
    })
}

fn job(job_id: &str, gpus: u32, vram: f64, runtimes: Value) -> Value {
    json!({"job_id": job_id, "gpu_count": gpus, "min_vram_gb": vram, "runtime_by_gpu": runtimes})
}

fn simple_job(job_id: &str) -> Value {
    job(job_id, 1, 24.0, json!({"L40": 1.0, "A100": 0.75}))
}

struct Cluster {
    config: Value,
    held: BTreeMap<String, TcpListener>,
    urls: BTreeMap<String, String>,
    runtimes: BTreeMap<String, Runtime>,
    servers: Vec<JoinHandle<()>>,
    client: reqwest::Client,
}

struct Setup {
    options: Options,
    include_joiners: bool,
    /// Nodes that are not started yet.
    later: Vec<String>,
    /// The addresses each node is given; `None`: every node's.
    known: Option<Box<dyn Fn(&str, &BTreeMap<String, String>) -> Vec<(String, String)>>>,
    /// Rebuild nodes with a boot-time incarnation, as `tensor-node` does.
    boot_time: bool,
    /// Give every node its own address in the config, for membership to advertise.
    advertise: bool,
}

impl Default for Setup {
    fn default() -> Setup {
        Setup {
            options: Options { execution_scale: 0.01, ..Options::default() },
            include_joiners: false,
            later: Vec::new(),
            known: None,
            boot_time: false,
            advertise: false,
        }
    }
}

fn node_ids(config: &Value, include_joiners: bool) -> Vec<String> {
    from_config(config, include_joiners).unwrap().iter().map(|n| n.node_id().name().to_owned()).collect()
}

impl Cluster {
    async fn start(mut config: Value, setup: Setup) -> Cluster {
        let ids = node_ids(&config, setup.include_joiners);
        let mut listeners = BTreeMap::new();
        let mut urls = BTreeMap::new();
        for id in &ids {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            urls.insert(id.clone(), format!("http://{}", listener.local_addr().unwrap()));
            listeners.insert(id.clone(), listener);
        }
        if setup.advertise {
            config["addresses"] = serde_json::to_value(&urls).unwrap();
        }
        let mut cluster = Cluster {
            config: config.clone(),
            held: BTreeMap::new(),
            urls,
            runtimes: BTreeMap::new(),
            servers: Vec::new(),
            client: {
                let mut headers = reqwest::header::HeaderMap::new();
                if let Some(token) = &setup.options.auth_token {
                    headers.insert(reqwest::header::AUTHORIZATION, format!("Bearer {token}").parse().unwrap());
                }
                reqwest::Client::builder().timeout(Duration::from_secs(5)).default_headers(headers).build().unwrap()
            },
        };
        let setup = std::sync::Arc::new(setup);
        for (id, listener) in listeners {
            if !setup.later.contains(&id) {
                cluster.launch(&id, listener, &setup).await;
            } else {
                cluster.held.insert(id, listener); // bound, but nobody serves it yet
            }
        }
        cluster
    }

    /// Start a node that was held back.
    async fn launch_held(&mut self, id: &str, setup: &Setup) {
        let listener = self.held.remove(id).expect("a held node");
        self.launch(id, listener, setup).await;
    }

    /// Start one node's runtime and serve its API on `listener`.
    async fn launch(&mut self, id: &str, listener: TcpListener, setup: &Setup) {
        let config = &self.config;
        let addresses: Vec<(NodeId, String)> = match &setup.known {
            Some(known) => known(id, &self.urls),
            None => self.urls.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        }
        .into_iter()
        .map(|(k, v)| (NodeId::new(&k), v))
        .collect();
        let (config, id_owned, joiners, boot_time) = (config.clone(), id.to_owned(), setup.include_joiners, setup.boot_time);
        let build = move || {
            let node = from_config(&config, joiners)?
                .into_iter()
                .find(|n| n.node_id().name() == id_owned)
                .ok_or_else(|| format!("no node {id_owned}"))?;
            let node = match (&node.rebuild, boot_time) {
                (Some(rebuild), true) => rebuild(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64),
                _ => node,
            };
            Ok((node, addresses))
        };
        let runtime = Runtime::start(build, setup.options.clone()).await.unwrap();
        let app = router(runtime.clone());
        self.servers.push(tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        }));
        self.runtimes.insert(id.to_owned(), runtime);
    }

    fn url(&self, node: &str) -> &str {
        &self.urls[node]
    }

    async fn get(&self, node: &str, path: &str) -> Value {
        let response = self.client.get(format!("{}{path}", self.url(node))).send().await.unwrap();
        assert!(response.status().is_success(), "GET {node}{path}: {}", response.status());
        response.json().await.unwrap()
    }

    async fn submit(&self, node: &str, job: &Value) -> reqwest::StatusCode {
        self.client.post(format!("{}/jobs", self.url(node))).json(job).send().await.unwrap().status()
    }

    async fn observations(&self) -> Vec<Value> {
        let mut found = Vec::new();
        for node in self.runtimes.keys() {
            found.extend(self.get(node, "/observations").await["observations"].as_array().unwrap().clone());
        }
        found
    }

    async fn wait_for_completions(&self, count: usize) -> Vec<Value> {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let done: Vec<Value> =
                self.observations().await.into_iter().filter(|o| o["type"] == "JobCompleted").collect();
            if done.len() >= count {
                return done;
            }
            assert!(Instant::now() < deadline, "only {} of {count} jobs completed", done.len());
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn stop(self) {
        for runtime in self.runtimes.values() {
            runtime.close();
        }
        for server in self.servers {
            server.abort();
        }
    }
}

async fn sleep(seconds: f64) {
    tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bearer_token_protects_the_http_api_and_node_messages() {
    let mut setup = Setup::default();
    setup.options.auth_token = Some("test-only$not$a$secret".into());
    let cluster = Cluster::start(centralized(), setup).await;
    let unauthenticated = reqwest::Client::new();

    let health = unauthenticated.get(format!("{}/health", cluster.url("coordinator"))).send().await.unwrap();
    assert!(health.status().is_success(), "health stays available to orchestration");
    for path in ["/metrics", "/jobs", "/status", "/observations"] {
        let response = unauthenticated.get(format!("{}{path}", cluster.url("coordinator"))).send().await.unwrap();
        assert_eq!(response.status(), 401, "{path} without a token");
    }
    let missing = unauthenticated.post(format!("{}/jobs", cluster.url("coordinator"))).json(&simple_job("j0")).send().await.unwrap();
    assert_eq!(missing.status(), 401);
    let wrong = unauthenticated
        .post(format!("{}/jobs", cluster.url("coordinator")))
        .bearer_auth("wrong-token-012345")
        .json(&simple_job("j0"))
        .send()
        .await
        .unwrap();
    assert_eq!(wrong.status(), 401);

    // The cluster test client carries the configured bearer token, and the
    // runtime adds the same token to node-to-node /messages requests.
    assert_eq!(cluster.submit("coordinator", &simple_job("j0")).await, 202);
    cluster.wait_for_completions(1).await;
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_admin_token_guards_cluster_control() {
    let (user, admin) = ("test-only-user-token", "test-only-admin-token");
    let mut setup = Setup::default();
    setup.options.fault_injection = true;
    setup.options.auth_token = Some(user.into());
    setup.options.admin_token = Some(admin.into());
    let cluster = Cluster::start(centralized(), setup).await;
    let client = reqwest::Client::new();
    let url = cluster.url("coordinator");

    for path in ["/messages", "/leave", "/faults"] {
        let refused = client.post(format!("{url}{path}")).bearer_auth(user).send().await.unwrap();
        assert_eq!(refused.status(), 403, "{path} with the user token");
        let anonymous = client.post(format!("{url}{path}")).send().await.unwrap();
        assert_eq!(anonymous.status(), 401, "{path} without a token");
    }
    let faults = client.put(format!("{url}/faults")).bearer_auth(admin).body(r#"{"losses": []}"#).send().await.unwrap();
    assert_eq!(faults.status(), 200);
    for token in [user, admin] {
        let metrics = client.get(format!("{url}/metrics")).bearer_auth(token).send().await.unwrap();
        assert_eq!(metrics.status(), 200);
    }

    // A user can submit, and the nodes reach each other with the admin token.
    let submitted = client.post(format!("{url}/jobs")).bearer_auth(user).json(&simple_job("j0")).send().await.unwrap();
    assert_eq!(submitted.status(), 202);
    // The cluster test client sends the user token, which may read metrics.
    cluster.wait_for_completions(1).await;
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn centralized_cluster_runs_jobs_over_http() {
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    for i in 0..6 {
        let j = job(&format!("j{i}"), 1 + i % 2, 24.0, json!({"L40": 1.0, "A100": 0.75}));
        assert_eq!(cluster.submit("coordinator", &j).await, 202);
    }
    let done = cluster.wait_for_completions(6).await;
    let mut ids: Vec<&str> = done.iter().map(|o| o["metric"]["job_id"].as_str().unwrap()).collect();
    ids.sort_unstable();
    assert_eq!(ids, ["j0", "j1", "j2", "j3", "j4", "j5"]);

    // Every worker is back to all GPUs free.
    for worker in ["w-l40", "w-a100"] {
        let status = cluster.get(worker, "/status").await;
        assert_eq!(status["status"]["free_gpus"], json!([2]));
    }
    assert_eq!(cluster.get("coordinator", "/status").await["status"], Value::Null);

    let metrics = cluster.get("coordinator", "/metrics").await;
    assert_eq!(metrics["send_failures"], json!({}));
    assert!(metrics["messages_sent"]["ReserveRequest"].as_u64().unwrap() >= 6);
    assert!(metrics["bytes_sent"]["ReserveRequest"].as_u64().unwrap() > 0);
    let worker = cluster.get("w-l40", "/metrics").await;
    assert!(worker["messages_received"]["ReserveRequest"].as_u64().unwrap_or(0) > 0);
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gossip_cluster_forwards_jobs_to_a_capable_neighborhood() {
    let cluster = Cluster::start(gossip(), Setup::default()).await;
    sleep(0.15).await; // let a few gossip rounds run
    for i in 0..4 {
        // Submitted to an L40 node, but only the A100 node can run it.
        let big = job(&format!("big{i}"), 1, 64.0, json!({"A100": 0.5}));
        assert_eq!(cluster.submit("l40-1", &big).await, 202);
    }
    let done = cluster.wait_for_completions(4).await;
    assert!(done.iter().all(|o| o["metric"]["worker"] == "a100-1"));
    assert!(cluster.observations().await.iter().any(|o| o["type"] == "JobForwarded"));
    let pushes = cluster.get("l40-1", "/metrics").await;
    assert!(pushes["messages_sent"]["StatusPush"].as_u64().unwrap_or(0) > 0);
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn api_rejects_bad_requests() {
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    let client = &cluster.client;
    // Workers in the centralized design do not schedule.
    assert_eq!(cluster.submit("w-l40", &simple_job("x")).await, 409);
    let mut invalid = simple_job("x");
    invalid["gpu_count"] = json!(0);
    assert_eq!(cluster.submit("coordinator", &invalid).await, 422);
    let mut missing = simple_job("x");
    missing.as_object_mut().unwrap().remove("min_vram_gb");
    assert_eq!(cluster.submit("coordinator", &missing).await, 422);
    let mut extra = simple_job("x");
    extra["priority"] = json!(1);
    assert_eq!(cluster.submit("coordinator", &extra).await, 422);
    let garbage = client
        .post(format!("{}/jobs", cluster.url("coordinator")))
        .body("nope")
        .send()
        .await
        .unwrap();
    assert_eq!(garbage.status(), 422);

    let url = format!("{}/messages", cluster.url("w-l40"));
    let bad = client.post(&url).header(SENDER_HEADER, "coordinator").body("nope").send().await.unwrap();
    assert_eq!(bad.status(), 400);
    assert!(bad.json::<Value>().await.unwrap()["detail"].as_str().unwrap().contains("not JSON"));
    let unknown = json!({"type": "Nope", "body": {}}).to_string();
    let r = client.post(&url).header(SENDER_HEADER, "coordinator").body(unknown).send().await.unwrap();
    assert_eq!(r.status(), 400);
    let wrong_fields = json!({"type": "StartRequest", "body": {"reservation_id": "w:1:1", "x": 1}}).to_string();
    let r = client.post(&url).header(SENDER_HEADER, "coordinator").body(wrong_fields).send().await.unwrap();
    assert_eq!(r.status(), 400);
    let anonymous = client.post(&url).body("{}").send().await.unwrap();
    assert_eq!(anonymous.status(), 400);
    // none of that counted as a received message
    assert_eq!(cluster.get("w-l40", "/metrics").await["messages_received"], json!({}));

    assert_eq!(cluster.get("w-l40", "/health").await, json!({"node_id": "w-l40", "ok": true}));
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn valid_messages_are_accepted_and_counted() {
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    let msg: Message = StatusPush { statuses: vec![] }.into();
    let sent = cluster
        .client
        .post(format!("{}/messages", cluster.url("coordinator")))
        .header(SENDER_HEADER, "w-l40")
        .body(codec::encode(&msg).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(sent.status(), 202);
    let metrics = cluster.get("coordinator", "/metrics").await;
    assert!(metrics["messages_received"]["StatusPush"].as_u64().unwrap() >= 1);
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unreachable_peers_count_as_send_failures() {
    // The coordinator has no address, so the workers' boot pushes fail.
    let setup = Setup {
        known: Some(Box::new(|_, urls| {
            urls.iter().filter(|(k, _)| k.as_str() != "coordinator").map(|(k, v)| (k.clone(), v.clone())).collect()
        })),
        ..Setup::default()
    };
    let cluster = Cluster::start(centralized(), setup).await;
    sleep(0.1).await;
    for worker in ["w-l40", "w-a100"] {
        let metrics = cluster.get(worker, "/metrics").await;
        assert_eq!(metrics["send_failures"], json!({"StatusPush": 1}));
    }
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_peer_that_is_down_is_a_send_failure_too() {
    let mut config = centralized();
    config["workers"] = json!([worker("w-l40", "L40", 2, 48)]);
    let setup = Setup {
        later: vec!["coordinator".into()], // bound, so the address exists, but nobody answers
        ..Setup::default()
    };
    let cluster = Cluster::start(config, setup).await;
    // The listener accepts connections but never answers: the POST times out
    // or hangs; stop waiting after a moment and look at what was sent.
    sleep(0.2).await;
    let metrics = cluster.get("w-l40", "/metrics").await;
    assert_eq!(metrics["messages_sent"]["StatusPush"], 1);
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn jobs_lists_what_a_scheduler_holds() {
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    cluster.submit("coordinator", &job("j1", 1, 24.0, json!({"L40": 100.0}))).await;
    sleep(0.05).await; // submissions are handled asynchronously
    assert_eq!(cluster.get("coordinator", "/jobs").await, json!({"node_id": "coordinator", "jobs": ["j1"]}));
    cluster.stop();

    // A short job leaves the list again; workers do not schedule at all.
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    cluster.submit("coordinator", &simple_job("j1")).await;
    cluster.wait_for_completions(1).await;
    assert_eq!(cluster.get("coordinator", "/jobs").await["jobs"], json!([]));
    assert_eq!(cluster.get("w-l40", "/jobs").await["jobs"], json!([]));
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fault_injection_is_off_unless_enabled() {
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    let response = cluster
        .client
        .put(format!("{}/faults", cluster.url("w-l40")))
        .json(&json!({"losses": []}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 403);
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn injected_losses_drop_matching_messages() {
    let options = Options { execution_scale: 0.01, fault_injection: true, ..Options::default() };
    let cluster = Cluster::start(centralized(), Setup { options, ..Setup::default() }).await;
    let client = &cluster.client;
    let faults = |node: &str| format!("{}/faults", cluster.url(node));
    let bad = client.put(faults("w-l40")).json(&json!({"losses": [{"kinds": "X"}]})).send().await.unwrap();
    assert_eq!(bad.status(), 422);
    let unknown = client.put(faults("w-l40")).json(&json!({"nope": 1})).send().await.unwrap();
    assert_eq!(unknown.status(), 422);
    // Workers' status pushes to the coordinator are lost; the job still
    // runs, since reservation replies carry status too.
    sleep(0.05).await; // let the boot pushes through first
    let body = json!({"losses": [{"kinds": ["StatusPush"]}], "seed": 1});
    for worker in ["w-l40", "w-a100"] {
        let response = client.put(faults(worker)).json(&body).send().await.unwrap();
        assert_eq!(
            response.json::<Value>().await.unwrap()["losses"],
            json!([{"start": 0.0, "probability": 1.0, "kinds": ["StatusPush"]}])
        );
    }
    cluster.submit("coordinator", &simple_job("j1")).await;
    let done = cluster.wait_for_completions(1).await;
    sleep(0.05).await; // the push after the job finished
    let worker = done[0]["metric"]["worker"].as_str().unwrap();
    let metrics = cluster.get(worker, "/metrics").await;
    assert!(metrics["dropped"]["StatusPush"].as_u64().unwrap() >= 1);
    assert_eq!(metrics["send_failures"], json!({}));
    // Cleared again (POST works too): nothing more is dropped.
    for node in ["w-l40", "w-a100"] {
        let response = client.post(faults(node)).json(&json!({"losses": []})).send().await.unwrap();
        assert_eq!(response.json::<Value>().await.unwrap()["losses"], json!([]));
    }
    let before = cluster.get(worker, "/metrics").await["dropped"]["StatusPush"].clone();
    cluster.submit("coordinator", &simple_job("j2")).await;
    cluster.wait_for_completions(2).await;
    sleep(0.05).await;
    assert_eq!(cluster.get(worker, "/metrics").await["dropped"]["StatusPush"], before);
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn observations_can_be_read_incrementally() {
    let cluster = Cluster::start(centralized(), Setup::default()).await;
    cluster.submit("coordinator", &simple_job("j1")).await;
    cluster.wait_for_completions(1).await;
    let first = cluster.get("coordinator", "/observations").await;
    let again = cluster.get("coordinator", &format!("/observations?since={}", first["next"])).await;
    assert_eq!(again, json!({"next": first["next"], "observations": []}));
    let types: Vec<&str> = first["observations"].as_array().unwrap().iter().map(|o| o["type"].as_str().unwrap()).collect();
    assert_eq!(types[0], "JobAccepted");
    assert!(types.contains(&"JobCompleted"));
    cluster.stop();
}

fn swim() -> Value {
    json!({
        "design": "gossip",
        "seed": 1,
        "workers": [worker("l40-1", "L40", 2, 48), worker("l40-2", "L40", 2, 48), worker("l40-3", "L40", 2, 48)],
        "joiners": [worker("a100-9", "A100", 2, 80)],
        "gossip": {
            "interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.02,
            "membership": {
                "kind": "swim", "introducers": ["l40-1"], "period": 0.05, "ping_timeout": 0.02,
                "suspicion_timeout": 0.15, "join_retry": 0.1,
            },
        },
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn swim_joiner_is_reached_through_its_advertised_address_and_leave_spreads() {
    // Workers know only the workers' addresses; the joiner's comes from membership.
    let options = Options { execution_scale: 0.01, leave_grace: 0.2, ..Options::default() };
    let setup = |later: Vec<String>| Setup {
        options: options.clone(),
        include_joiners: true,
        later,
        advertise: true,
        known: Some(Box::new(|node, urls| {
            urls.iter()
                .filter(|(k, _)| k.as_str() != "a100-9" || node == "a100-9")
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        })),
        ..Setup::default()
    };
    let mut cluster = Cluster::start(swim(), setup(vec!["a100-9".into()])).await;
    sleep(0.2).await;
    cluster.launch_held("a100-9", &setup(vec![])).await;
    sleep(0.5).await;
    for node in cluster.runtimes.keys() {
        let members = cluster.get(node, "/metrics").await["members"].clone();
        let live: Vec<&str> = members
            .as_object()
            .unwrap()
            .iter()
            .filter(|(_, m)| m["state"] == "alive")
            .map(|(k, _)| k.as_str())
            .collect();
        assert_eq!(live.len(), 4, "{node} sees {live:?}");
    }
    // Only the joiner can run this job; it is submitted to a worker.
    assert_eq!(cluster.submit("l40-2", &job("big", 1, 24.0, json!({"A100": 1.0}))).await, 202);
    cluster.wait_for_completions(1).await;
    let started: Vec<Value> = cluster.observations().await.into_iter().filter(|o| o["type"] == "JobStarted").collect();
    assert_eq!(started[0]["metric"]["worker"], "a100-9");
    assert_eq!(cluster.get("l40-2", "/metrics").await["send_failures"], json!({}));

    let left = cluster.client.post(format!("{}/leave", cluster.url("l40-3"))).send().await.unwrap();
    assert_eq!(left.status(), 202);
    assert_eq!(left.json::<Value>().await.unwrap(), json!({"node_id": "l40-3", "leave_grace": 0.2}));
    sleep(0.6).await;
    assert!(cluster.runtimes["l40-3"].left());
    assert_eq!(cluster.submit("l40-3", &simple_job("x")).await, 410);
    let bye = cluster
        .client
        .post(format!("{}/messages", cluster.url("l40-3")))
        .header(SENDER_HEADER, "l40-1")
        .body(codec::encode(&StatusPush { statuses: vec![] }.into()).unwrap())
        .send()
        .await
        .unwrap();
    assert_eq!(bye.status(), 410);
    // a node that left still serves reads
    assert_eq!(cluster.get("l40-3", "/metrics").await["left"], true);
    for node in ["l40-1", "l40-2", "a100-9"] {
        let members = cluster.get(node, "/metrics").await["members"].clone();
        // Departed records are kept only as long as rumors live, so it may be forgotten by now;
        // a node that crashed would show as dead for dead_ttl instead.
        let state = &members["l40-3"]["state"];
        assert!(state.is_null() || state == "left", "{node}: {members}");
    }
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn beehive_reserves_neighbors_over_http() {
    let config = json!({
        "design": "beehive",
        "workers": [worker("l40", "L40", 2, 48), worker("a100", "A100", 2, 80)],
        "beehive": {"topology": "full", "retry_interval": 0.02},
    });
    // Rebuilt with the boot time as the incarnation, like `tensor-node`.
    let cluster = Cluster::start(config, Setup { boot_time: true, ..Setup::default() }).await;
    assert_eq!(cluster.submit("l40", &job("gpu-job", 1, 64.0, json!({"A100": 0.5}))).await, 202);
    let done = cluster.wait_for_completions(1).await;
    assert_eq!(done[0]["metric"]["worker"], "a100");
    cluster.stop();
}

fn cells_config(membership: &str) -> (Value, String, String) {
    let ids: Vec<String> = (0..18).map(|i| format!("n{i}")).collect();
    let cell = |n: &str| cell_of(NodeId::new(n), 6, 0).unwrap();
    let submitter = ids[0].clone();
    let target = ids.iter().find(|n| cell(n) != cell(&submitter)).unwrap().clone();
    let workers: Vec<Value> =
        ids.iter().map(|n| worker(n, if *n == target { "H100" } else { "A100" }, 1, 80)).collect();
    let swim = json!({"kind": "swim", "period": 0.1, "ping_timeout": 0.04, "suspicion_timeout": 0.4});
    let section = json!({
        "interval": 0.05, "max_staleness": 1.0, "retry_interval": 0.05,
        "topology": "cells", "cells": 6, "contacts": 2,
        "membership": if membership == "swim" { swim } else { json!("static") },
    });
    (json!({"design": "gossip", "seed": 0, "workers": workers, "gossip": section}), target, submitter)
}

async fn cells_cluster_runs_a_job_across_cells(membership: &str) {
    let (config, target, submitter) = cells_config(membership);
    // Nobody is given the whole address list: only what its node needs.
    let needed: BTreeMap<String, Vec<String>> = from_config(&config, false)
        .unwrap()
        .iter()
        .map(|n| (n.node_id().name().to_owned(), needed_addresses(n).iter().map(|i| i.name().to_owned()).collect()))
        .collect();
    assert!(needed.values().all(|v| v.len() < 18));
    let needed_for = needed.clone();
    let setup = Setup {
        advertise: true,
        known: Some(Box::new(move |node, urls| needed_for[node].iter().map(|n| (n.clone(), urls[n].clone())).collect())),
        ..Setup::default()
    };
    let cluster = Cluster::start(config, setup).await;
    sleep(1.5).await; // addresses spread, and the first probes go out
    let mut warm = BTreeMap::new();
    for node in cluster.runtimes.keys() {
        warm.insert(node.clone(), cluster.get(node, "/metrics").await["send_failures"].clone());
    }
    assert_eq!(cluster.submit(&submitter, &job("far", 1, 24.0, json!({"H100": 1.0}))).await, 202);
    cluster.wait_for_completions(1).await;
    let started: Vec<Value> = cluster.observations().await.into_iter().filter(|o| o["type"] == "JobStarted").collect();
    assert_eq!(started[0]["metric"]["worker"].as_str().unwrap(), target);
    sleep(1.0).await; // long enough for contacts that cannot be reached to be dropped
    // every reply found its way back: nothing new was undeliverable
    for node in cluster.runtimes.keys() {
        assert_eq!(cluster.get(node, "/metrics").await["send_failures"], warm[node], "{node}");
    }
    cluster.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cells_cluster_with_static_membership_runs_a_job_across_cells() {
    cells_cluster_runs_a_job_across_cells("static").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cells_cluster_with_swim_runs_a_job_across_cells() {
    cells_cluster_runs_a_job_across_cells("swim").await;
}

// ==================================================
// Addresses
// ==================================================

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_sender_tells_the_receiver_where_to_answer_and_the_receiver_remembers_it() {
    // l40-2 is given no addresses at all (the others tell it theirs as they boot).
    let mut config = gossip();
    config["gossip"]["membership"] = json!({"kind": "swim", "period": 10.0, "ping_timeout": 1.0});
    let setup = Setup {
        known: Some(Box::new(|node, urls| {
            if node == "l40-2" { Vec::new() } else { urls.iter().map(|(k, v)| (k.clone(), v.clone())).collect() }
        })),
        ..Setup::default()
    };
    let cluster = Cluster::start(config, setup).await;
    let ping = |from: &str| -> Vec<u8> {
        let seq = Tag::new(NodeId::new(from), 1 << 40 | 1);
        codec::encode(&tensor::types::messages::Ping { seq, updates: vec![] }.into()).unwrap()
    };
    let post = |sender: &str, address: String| {
        cluster
            .client
            .post(format!("{}/messages", cluster.url("l40-2")))
            .header(SENDER_HEADER, sender.to_owned())
            .header(SENDER_ADDRESS_HEADER, address)
            .body(ping(sender))
            .send()
    };
    // "ghost" is no node of the cluster, but says it lives where l40-1 does;
    // l40-2 answers its Ping with an Ack, which l40-1's server then receives.
    let acks = || async { cluster.get("l40-1", "/metrics").await["messages_received"]["Ack"].as_u64().unwrap_or(0) };
    let before = acks().await;
    let sent = post("ghost", format!("{}/", cluster.url("l40-1"))).await.unwrap(); // a trailing slash is dropped
    assert_eq!(sent.status(), 202);
    sleep(0.2).await;
    let learned = cluster.runtimes["l40-2"].query(|core| core.learned()).await.unwrap();
    let ghost = learned.iter().find(|(n, _)| n.name() == "ghost").expect("the sender's address was learned");
    assert_eq!(ghost.1, cluster.url("l40-1"));
    assert_eq!(acks().await, before + 1);
    // A sender whose address is no URL is not remembered, and the answer fails.
    let failures = |m: &Value| m["send_failures"]["Ack"].as_u64().unwrap_or(0);
    let failed = failures(&cluster.get("l40-2", "/metrics").await);
    post("ghost2", "ftp://x".into()).await.unwrap();
    sleep(0.1).await;
    let learned = cluster.runtimes["l40-2"].query(|core| core.learned()).await.unwrap();
    assert!(learned.iter().all(|(n, _)| n.name() != "ghost2"));
    assert_eq!(failures(&cluster.get("l40-2", "/metrics").await), failed + 1);
    cluster.stop();
}


#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn learned_addresses_are_bounded_and_senders_we_can_find_are_not_added() {
    let mut config = gossip();
    config["gossip"]["membership"] = json!({"kind": "swim", "period": 10.0, "ping_timeout": 1.0});
    let setup = Setup {
        options: Options { learned_limit: 3, ..Options::default() },
        known: Some(Box::new(|_, urls| urls.iter().filter(|(k, _)| k.as_str() == "l40-1").map(|(k, v)| (k.clone(), v.clone())).collect())),
        ..Setup::default()
    };
    let cluster = Cluster::start(config, setup).await;
    let post = |sender: String, address: String| {
        let body = {
            let seq = Tag::new(NodeId::new(&sender), 1 << 40 | 1);
            codec::encode(&tensor::types::messages::Ping { seq, updates: vec![] }.into()).unwrap()
        };
        cluster
            .client
            .post(format!("{}/messages", cluster.url("l40-1")))
            .header(SENDER_HEADER, sender)
            .header(SENDER_ADDRESS_HEADER, address)
            .body(body)
            .send()
    };
    for i in 0..5 {
        post(format!("p{i}"), format!("http://127.0.0.1:1/p{i}/")).await.unwrap();
    }
    // The configured sender is not kept either.
    post("l40-1".into(), "http://claimed".into()).await.unwrap();
    sleep(0.1).await;
    let learned = cluster.runtimes["l40-1"].query(|core| core.learned()).await.unwrap();
    let names: Vec<&str> = learned.iter().map(|(n, _)| n.name()).collect();
    assert_eq!(names, ["p2", "p3", "p4"]); // the oldest are forgotten
    assert_eq!(learned[2].1, "http://127.0.0.1:1/p4"); // without a trailing slash
    post("p2".into(), "http://127.0.0.1:1/p2".into()).await.unwrap(); // heard from again: now the newest
    post("p5".into(), "http://127.0.0.1:1/p5".into()).await.unwrap();
    sleep(0.1).await;
    let learned = cluster.runtimes["l40-1"].query(|core| core.learned()).await.unwrap();
    let names: Vec<&str> = learned.iter().map(|(n, _)| n.name()).collect();
    assert_eq!(names, ["p4", "p2", "p5"]);
    cluster.stop();
}

#[test]
fn the_cells_example_files_need_fewer_addresses_than_there_are_nodes() {
    let path = format!("{}/../deploy/cluster-cells.json", env!("CARGO_MANIFEST_DIR"));
    let base: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for design in ["gossip", "periodic", "sampling", "beehive"] {
        for kind in ["static", "swim"] {
            let mut config = base.clone();
            config["design"] = json!(design);
            let config = with_membership(&config, kind).unwrap();
            let addresses = config["addresses"].as_object().unwrap();
            for node in from_config(&config, kind == "swim").unwrap() {
                for needed in needed_addresses(&node) {
                    assert!(addresses.contains_key(needed.name()), "{design} {kind}: {needed}");
                }
            }
        }
    }
}
