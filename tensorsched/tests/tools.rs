//! `tensor-tools`, run as a subprocess: what `deploy/demo.py` relies on.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};

mod common;

fn run(args: &[&str], stdin: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tensor-tools"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(stdin.as_bytes()).unwrap();
    child.wait_with_output().unwrap()
}

fn ok(args: &[&str]) -> Value {
    let out = run(args, "");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    serde_json::from_slice(&out.stdout).unwrap()
}

fn scenario_file(name: &str, data: &Value) -> String {
    let path = std::env::temp_dir().join(format!("tensor-tools-{}-{name}.json", std::process::id()));
    std::fs::write(&path, data.to_string()).unwrap();
    path.to_str().unwrap().to_owned()
}

/// The workers `tensor-tools cluster` lists, as a cluster config.
fn cluster_config(nodes: &str) -> String {
    ok(&["cluster", "--nodes", nodes]).to_string()
}

#[test]
fn cluster_lists_the_workers_tensor_sweep_simulates() {
    let workers = ok(&["cluster", "--nodes", "12"])["workers"].as_array().unwrap().clone();
    let specs = tensor::experiments::runner::fleet_cluster(12);
    assert_eq!(workers.len(), 12);
    for (worker, spec) in workers.iter().zip(&specs) {
        assert_eq!(worker["id"], spec.node_id.name());
        assert_eq!(worker["gpus"], serde_json::to_value(&spec.gpus).unwrap());
    }
}

#[test]
fn workload_is_the_one_tensor_sweep_generates_for_the_same_cluster() {
    let trace = common::trace_file();
    let go = |seed: &str| {
        let args = ["workload", "--trace", &trace[..], "--load", "0.5", "--duration", "5", "--seed", seed];
        let out = run(&args, &cluster_config("12"));
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    let a = go("4");
    assert_eq!(a, go("4"));
    assert_ne!(a, go("5"));
    let setup = tensor::experiments::runner::Setup {
        trace: trace.clone(),
        load: 0.5,
        duration: 5.0,
        ..Default::default()
    };
    let jobs = tensor::workloads::load_trace(&trace).unwrap().workload(4, &setup.replay()).unwrap();
    let want: Vec<Value> = jobs.iter().map(|s| json!({"at": s.at, "job": &*s.job})).collect();
    // Compare after the same JSON round trip, which can move a float by one bit.
    let want: Value = serde_json::from_str(&json!(want).to_string()).unwrap();
    assert_eq!(a["submissions"], want);
    // The wire shape: jobs say how many GPUs they take on each type.
    let subs = a["submissions"].as_array().unwrap();
    assert!(subs.iter().any(|s| s["job"]["gpus_by_type"].is_object()));
    assert!(subs[0]["job"]["runtime_by_gpu"]["H100"].is_f64());
}

#[test]
fn the_aws_worker_list_is_up_to_date() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../deploy/aws/workers.json");
    let committed: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(committed, ok(&["cluster", "--nodes", "31"]), "regenerate: tensor-tools cluster --nodes 31");
}

#[test]
fn workload_rejects_workers_of_unknown_gpus() {
    let config = json!({"workers": [{"id": "x", "gpus": [{"gpu_type": "L40", "count": 2, "vram_gb": 48}]}]});
    let out = run(&["workload", "--trace", "/nonexistent", "--load", "0.5"], &config.to_string());
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("known type"));
}

#[test]
fn ingress_matches_the_library_order() {
    let nodes = "a100-1,a100-2,l40-1,l40-2,l40-3";
    let out = ok(&["ingress", "--seed", "4", "--nodes", nodes]);
    let ids: Vec<tensor::types::ids::NodeId> = nodes.split(',').map(tensor::types::ids::NodeId::new).collect();
    let want: Vec<&str> = tensor::workloads::ingress_order(4, &ids).iter().map(|n| n.name()).collect();
    assert_eq!(out["ingress"], json!(want));
    assert_eq!(run(&["ingress"], "").status.code(), Some(2));
}

#[test]
fn scenario_resolves_random_crashes_per_seed() {
    let file = scenario_file(
        "random",
        &json!({"crashes": [{"node": "a", "at": 1}], "random_crashes": {"count": 2, "downtime": 5}}),
    );
    let go = |seed: &str| ok(&["scenario", &file, "--seed", seed, "--nodes", "a,b,c,d", "--horizon", "10"]);
    let first = go("7");
    assert_eq!(first, go("7"));
    let crashes = first["crashes"].as_array().unwrap();
    assert_eq!(crashes.len(), 3);
    for c in crashes.iter().filter(|c| c["node"] != "a") {
        let at = c["at"].as_f64().unwrap();
        assert!((0.0..=10.0).contains(&at));
        assert_eq!(c["restart_at"].as_f64().unwrap(), at + 5.0);
    }
    assert_eq!(first["crashes"][0]["restart_at"], Value::Null);
    assert_eq!(first["crashed"].as_array().unwrap().len(), 3);
    assert!((8..14).any(|seed| go(&seed.to_string()) != first));
    // Too few nodes to crash.
    let out = run(&["scenario", &file, "--nodes", "a,b"], "");
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("random_crashes"));
}

#[test]
fn scenario_prints_every_section() {
    let file = scenario_file(
        "all",
        &json!({
            "partitions": [{"nodes": ["c", "b"], "at": 2, "heal_at": 8}],
            "losses": [{"probability": 0.5, "kinds": ["StatusPush"], "end": 3}],
            "joins": [{"node": "z", "at": 3, "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80}]}],
            "leaves": [{"node": "a", "at": 5}],
        }),
    );
    let s = ok(&["scenario", &file]);
    assert_eq!(s["partitions"], json!([{"nodes": ["b", "c"], "at": 2.0, "heal_at": 8.0}]));
    assert_eq!(s["losses"], json!([{"start": 0.0, "probability": 0.5, "end": 3.0, "kinds": ["StatusPush"]}]));
    assert_eq!(
        s["joins"],
        json!([{"node": "z", "at": 3.0, "gpus": [{"gpu_type": "A100", "count": 2, "vram_gb": 80.0}]}])
    );
    assert_eq!(s["leaves"], json!([{"node": "a", "at": 5.0}]));
    assert_eq!(s["partitioned"], json!(["b", "c"]));
    assert_eq!(s["joined"], json!(["z"]));
    assert_eq!(s["crashed"], json!([]));
    assert_eq!(s["nodes"], json!(["a", "b", "c", "z"]));
}

#[test]
fn bad_input_exits_nonzero_with_a_message_on_stderr() {
    let bad = scenario_file("bad", &json!({"crashes": [{"node": "a"}]}));
    for args in [vec!["scenario", &bad[..]], vec!["scenario", "/nonexistent.json"]] {
        let out = run(&args, "");
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert!(!out.stderr.is_empty());
    }
    assert_eq!(run(&["frobnicate"], "").status.code(), Some(2));
    assert_eq!(run(&["workload"], "").status.code(), Some(2));
    assert_eq!(run(&["cluster", "--nodes", "x"], "").status.code(), Some(2));
}

#[test]
fn membership_edits_the_cluster_config() {
    let config = json!({"design": "gossip", "workers": [], "gossip": {"topology": "ring"}});
    let out = run(&["membership", "swim"], &config.to_string());
    let new: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(new["gossip"], json!({"membership": "swim", "topology": "stable-ring"}));
    let central = json!({"design": "centralized"});
    let out = run(&["membership", "swim"], &central.to_string());
    let new: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(new["centralized"]["membership"], "registry");
    assert_eq!(run(&["membership", "bogus"], &config.to_string()).status.code(), Some(1));
}
