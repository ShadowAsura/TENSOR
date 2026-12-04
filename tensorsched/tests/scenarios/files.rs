//! Every example scenario loads, and names nodes the deployed cluster has.

use std::path::PathBuf;

use serde_json::Value;
use tensor::types::ids::NodeId;
use tensor::scenarios::load_scenario;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn examples() -> Vec<PathBuf> {
    let mut v = Vec::new();
    for dir in ["deploy/scenarios", "experiments/scenarios"] {
        for e in std::fs::read_dir(root().join(dir)).unwrap() {
            let p = e.unwrap().path();
            if p.extension().map_or(false, |x| x == "json") {
                v.push(p);
            }
        }
    }
    v.sort();
    assert!(v.len() >= 15);
    v
}

#[test]
fn examples_load_and_name_deployed_nodes() {
    let text = std::fs::read_to_string(root().join("deploy/cluster.json")).unwrap();
    let cluster: Value = serde_json::from_str(&text).unwrap();
    let ids = |key: &str| -> Vec<NodeId> {
        cluster
            .get(key)
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|w| NodeId::new(w["id"].as_str().unwrap()))
            .collect()
    };
    let workers = ids("workers");
    let joiners = ids("joiners");
    let experiment: Vec<NodeId> = tensor::experiments::runner::fleet_cluster(12).iter().map(|s| s.node_id).collect();
    for path in examples() {
        let s = load_scenario(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let joined = s.joined();
        for node in s.nodes() {
            if joined.contains(&node) {
                assert!(joiners.contains(&node), "{}: {node}", path.display());
            } else {
                assert!(workers.contains(&node), "{}: {node}", path.display());
                assert!(experiment.contains(&node), "{}: {node} not in the 12-node cluster", path.display());
            }
        }
    }
}
