//! `torch-tools`: the crate's scenario, workload and cluster-config logic as
//! command-line tools for `deploy/demo.py`. Each prints JSON on stdout; an
//! error goes to stderr with exit code 1 (2 for a usage error).
//!
//! ```text
//! torch-tools scenario FILE [--seed N] [--nodes a,b,c] [--horizon SECONDS]
//! torch-tools workload [--seed N] [--jobs N] [--arrival-rate R]
//! torch-tools ingress [--seed N] --nodes a,b,c
//! torch-tools membership KIND            (cluster config JSON on stdin)
//! ```

use std::io::Read;
use std::process::exit;

use serde_json::{json, Value};

use torch::clusters::config::with_membership;
use torch::scenarios::{self, Scenario};
use torch::types::ids::NodeId;
use torch::util::FxSet;
use torch::workloads::{ingress_order, poisson_workload};

const USAGE: &str = "usage:
  torch-tools scenario FILE [--seed N] [--nodes a,b,c] [--horizon SECONDS]
      validate a scenario file; resolve its random crashes among --nodes
      (--horizon is the last job arrival, the end of the default crash window)
  torch-tools workload [--seed N] [--jobs N] [--arrival-rate R]
      the seeded workload: {\"submissions\": [{\"at\": s, \"job\": {POST /jobs body}}]}
  torch-tools ingress [--seed N] --nodes a,b,c
      the order jobs enter those nodes, as in torch-sweep: {\"ingress\": [node, ...]}
  torch-tools membership KIND
      read a cluster config on stdin, print it with membership static|swim|registry";

fn usage(msg: impl std::fmt::Display) -> ! {
    eprintln!("torch-tools: error: {msg}\n\n{USAGE}");
    exit(2)
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("torch-tools: error: {msg}");
    exit(1)
}

/// `--flag value` options and positional arguments.
struct Args {
    positional: Vec<String>,
    options: Vec<(String, String)>,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>, flags: &[&str]) -> Args {
        let mut out = Args { positional: vec![], options: vec![] };
        while let Some(arg) = args.next() {
            if let Some(name) = arg.strip_prefix("--") {
                if !flags.contains(&name) {
                    usage(format!("unknown option --{name}"));
                }
                let value = args.next().unwrap_or_else(|| usage(format!("--{name} needs a value")));
                out.options.push((name.to_owned(), value));
            } else {
                out.positional.push(arg);
            }
        }
        out
    }

    fn get<T: std::str::FromStr>(&self, name: &str, default: T) -> T {
        match self.options.iter().rev().find(|(k, _)| k == name) {
            None => default,
            Some((_, v)) => v.parse().unwrap_or_else(|_| usage(format!("bad value for --{name}: {v:?}"))),
        }
    }
}

fn names(set: &FxSet<NodeId>) -> Vec<&'static str> {
    let mut v: Vec<&'static str> = set.iter().map(|n| n.name()).collect();
    v.sort_unstable();
    v
}

/// The resolved scenario as the demo consumes it. Losses are in the shape
/// `PUT /faults` takes (times in scenario seconds; the demo converts them).
fn scenario_json(s: &Scenario) -> Value {
    json!({
        "crashes": s.crashes.iter().map(|c| json!({
            "node": c.node.name(), "at": c.at, "restart_at": c.restart_at,
        })).collect::<Vec<_>>(),
        "partitions": s.partitions.iter().map(|p| json!({
            "nodes": names(&p.nodes), "at": p.at, "heal_at": p.heal_at,
        })).collect::<Vec<_>>(),
        "losses": s.losses.iter().map(scenarios::loss_to_data).collect::<Vec<_>>(),
        "joins": s.joins.iter().map(|j| json!({
            "node": j.node().name(), "at": j.at, "gpus": j.spec.gpus,
        })).collect::<Vec<_>>(),
        "leaves": s.leaves.iter().map(|l| json!({"node": l.node.name(), "at": l.at})).collect::<Vec<_>>(),
        "crashed": names(&s.crashed()),
        "partitioned": names(&s.partitioned()),
        "joined": names(&s.joined()),
        "nodes": names(&s.nodes()),
    })
}

fn scenario(args: impl Iterator<Item = String>) -> Value {
    let args = Args::parse(args, &["seed", "nodes", "horizon"]);
    let [file] = args.positional.as_slice() else { usage("scenario takes exactly one FILE") };
    let nodes: String = args.get("nodes", String::new());
    let nodes: Vec<NodeId> = nodes.split(',').filter(|n| !n.is_empty()).map(NodeId::new).collect();
    let resolved = scenarios::load_scenario(file)
        .and_then(|s| s.resolve(args.get("seed", 1u64), &nodes, args.get("horizon", 0.0f64)))
        .unwrap_or_else(|e| fail(e));
    scenario_json(&resolved)
}

fn workload(args: impl Iterator<Item = String>) -> Value {
    let args = Args::parse(args, &["seed", "jobs", "arrival-rate"]);
    if !args.positional.is_empty() {
        usage("workload takes no positional arguments");
    }
    let rate: f64 = args.get("arrival-rate", 5.0);
    if !(rate > 0.0 && rate.is_finite()) {
        fail("--arrival-rate must be positive");
    }
    let submissions: Vec<Value> = poisson_workload(args.get("seed", 1u64), args.get("jobs", 20usize), rate)
        .iter()
        .map(|s| json!({"at": s.at, "job": &*s.job}))
        .collect();
    json!({ "submissions": submissions })
}

fn ingress(args: impl Iterator<Item = String>) -> Value {
    let args = Args::parse(args, &["seed", "nodes"]);
    if !args.positional.is_empty() {
        usage("ingress takes no positional arguments");
    }
    let nodes: String = args.get("nodes", String::new());
    let nodes: Vec<NodeId> = nodes.split(',').filter(|n| !n.is_empty()).map(NodeId::new).collect();
    if nodes.is_empty() {
        usage("ingress needs --nodes");
    }
    let order: Vec<&str> = ingress_order(args.get("seed", 1u64), &nodes).iter().map(|n| n.name()).collect();
    json!({ "ingress": order })
}

fn membership(args: impl Iterator<Item = String>) -> Value {
    let args = Args::parse(args, &[]);
    let [kind] = args.positional.as_slice() else { usage("membership takes exactly one KIND") };
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap_or_else(|e| fail(e));
    let config: Value = serde_json::from_str(&text).unwrap_or_else(|e| fail(format!("config: {e}")));
    with_membership(&config, kind).unwrap_or_else(|e| fail(e))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = match args.next().as_deref() {
        Some("scenario") => scenario(args),
        Some("workload") => workload(args),
        Some("ingress") => ingress(args),
        Some("membership") => membership(args),
        Some("--help" | "-h") => {
            println!("{USAGE}");
            return;
        }
        Some(other) => usage(format!("unknown command {other:?}")),
        None => usage("a command is required"),
    };
    println!("{out}");
}
