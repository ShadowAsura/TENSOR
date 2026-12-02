//! `torch-tools`, run as a subprocess: what `deploy/demo.py` relies on.

use std::io::Write;
use std::process::{Command, Output, Stdio};

use serde_json::{json, Value};

fn run(args: &[&str], stdin: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_torch-tools"))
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
    let path = std::env::temp_dir().join(format!("torch-tools-{}-{name}.json", std::process::id()));
    std::fs::write(&path, data.to_string()).unwrap();
    path.to_str().unwrap().to_owned()
}

#[test]
fn workload_is_seeded_and_in_the_wire_shape() {
    let a = ok(&["workload", "--seed", "4", "--jobs", "6", "--arrival-rate", "2"]);
    assert_eq!(a, ok(&["workload", "--seed", "4", "--jobs", "6", "--arrival-rate", "2"]));
    assert_ne!(a, ok(&["workload", "--seed", "5", "--jobs", "6", "--arrival-rate", "2"]));
    let subs = a["submissions"].as_array().unwrap();
    assert_eq!(subs.len(), 6);
    let job = &subs[0]["job"];
    assert_eq!(job["job_id"], "job-1");
    assert!(job["gpu_count"].is_u64() && job["min_vram_gb"].is_f64());
    assert!(job["runtime_by_gpu"]["L40"].is_f64() && job["runtime_by_gpu"]["A100"].is_f64());
    let times: Vec<f64> = subs.iter().map(|s| s["at"].as_f64().unwrap()).collect();
    assert!(times.windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn ingress_matches_the_library_order() {
    let nodes = "a100-1,a100-2,l40-1,l40-2,l40-3";
    let out = ok(&["ingress", "--seed", "4", "--nodes", nodes]);
    let ids: Vec<torch::types::ids::NodeId> = nodes.split(',').map(torch::types::ids::NodeId::new).collect();
    let want: Vec<&str> = torch::workloads::ingress_order(4, &ids).iter().map(|n| n.name()).collect();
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
    assert_eq!(run(&["workload", "--arrival-rate", "0"], "").status.code(), Some(1));
    assert_eq!(run(&["workload", "--jobs", "x"], "").status.code(), Some(2));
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
