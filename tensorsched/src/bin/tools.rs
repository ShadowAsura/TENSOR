//! `tensor-tools`: the crate's scenario, workload and cluster-config logic as
//! command-line tools for `deploy/demo.py`. Each prints JSON on stdout; an
//! error goes to stderr with exit code 1 (2 for a usage error).
//!
//! ```text
//! tensor-tools scenario FILE [--seed N] [--nodes a,b,c] [--horizon SECONDS]
//! tensor-tools workload --trace FILE --load F [--duration S] [--seed N]  (cluster config JSON on stdin)
//! tensor-tools cluster [--nodes N]
//! tensor-tools ingress [--seed N] --nodes a,b,c
//! tensor-tools membership KIND            (cluster config JSON on stdin)
//! ```

use std::io::Read;
use std::process::exit;

use serde_json::{json, Value};

use tensor::clusters::config::with_membership;
use tensor::experiments::runner::fleet_cluster;
use tensor::scenarios::{self, Scenario};
use tensor::types::ids::NodeId;
use tensor::util::FxSet;
use tensor::workloads::{ingress_order, load_trace, Arrivals, Replay, FLEET, FLEET_NODE_GPUS};

const USAGE: &str = "usage:
  tensor-tools scenario FILE [--seed N] [--nodes a,b,c] [--horizon SECONDS]
      validate a scenario file; resolve its random crashes among --nodes
      (--horizon is the last job arrival, the end of the default crash window)
  tensor-tools workload --trace FILE --load F [--duration S] [--seed N] [--parallel-speedup F]
      read a cluster config on stdin; print the jobs tensor-sweep would generate for its
      workers: {\"submissions\": [{\"at\": s, \"job\": {POST /jobs body}}]}
  tensor-tools cluster [--nodes N]
      the workers of tensor-sweep's cluster of N nodes: {\"workers\": [...]}
  tensor-tools ingress [--seed N] --nodes a,b,c
      the order jobs enter those nodes, as in tensor-sweep: {\"ingress\": [node, ...]}
  tensor-tools membership KIND
      read a cluster config on stdin, print it with membership static|swim|registry";

fn usage(msg: impl std::fmt::Display) -> ! {
    eprintln!("tensor-tools: error: {msg}\n\n{USAGE}");
    exit(2)
}

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("tensor-tools: error: {msg}");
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

/// How many of the config's workers have each `FLEET` GPU type.
fn fleet_of(config: &Value) -> [usize; 6] {
    let workers = config["workers"].as_array().unwrap_or_else(|| fail("config: no \"workers\" list"));
    let mut counts = [0; 6];
    for worker in workers {
        let [group] = worker["gpus"].as_array().map_or(&[][..], |g| g.as_slice()) else {
            fail(format!("config: worker {} needs exactly one GPU group", worker["id"]))
        };
        let known = FLEET.iter().position(|m| {
            group["gpu_type"] == m.name
                && group["count"] == FLEET_NODE_GPUS
                && group["vram_gb"].as_f64() == Some(m.vram_gb)
        });
        let Some(i) = known else {
            fail(format!("config: worker {} is not {FLEET_NODE_GPUS} GPUs of a known type: {group}", worker["id"]))
        };
        counts[i] += 1;
    }
    counts
}

fn stdin_config() -> Value {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).unwrap_or_else(|e| fail(e));
    serde_json::from_str(&text).unwrap_or_else(|e| fail(format!("config: {e}")))
}

fn workload(args: impl Iterator<Item = String>) -> Value {
    let args = Args::parse(args, &["seed", "trace", "load", "duration", "parallel-speedup"]);
    if !args.positional.is_empty() {
        usage("workload takes no positional arguments");
    }
    let trace: String = args.get("trace", String::new());
    if trace.is_empty() {
        usage("workload needs --trace");
    }
    let replay = Replay {
        nodes: fleet_of(&stdin_config()),
        speedup: args.get("parallel-speedup", 1.8),
        load: args.get("load", 0.0),
        duration: args.get("duration", 20.0),
        arrivals: Arrivals::Poisson,
    };
    if !(replay.load > 0.0 && replay.load.is_finite()) {
        fail("--load must be positive");
    }
    if !(replay.duration > 0.0 && replay.duration.is_finite()) {
        fail("--duration must be positive");
    }
    let jobs = load_trace(&trace)
        .and_then(|t| t.workload(args.get("seed", 1u64), &replay))
        .unwrap_or_else(|e| fail(e));
    let submissions: Vec<Value> = jobs.iter().map(|s| json!({"at": s.at, "job": &*s.job})).collect();
    json!({ "submissions": submissions })
}

fn cluster(args: impl Iterator<Item = String>) -> Value {
    let args = Args::parse(args, &["nodes"]);
    if !args.positional.is_empty() {
        usage("cluster takes no positional arguments");
    }
    let nodes: usize = args.get("nodes", 12);
    if nodes < 1 {
        fail("--nodes must be positive");
    }
    let workers: Vec<Value> =
        fleet_cluster(nodes).iter().map(|s| json!({"id": s.node_id.name(), "gpus": s.gpus})).collect();
    json!({ "workers": workers })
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
    with_membership(&stdin_config(), kind).unwrap_or_else(|e| fail(e))
}

fn main() {
    let mut args = std::env::args().skip(1);
    let out = match args.next().as_deref() {
        Some("scenario") => scenario(args),
        Some("workload") => workload(args),
        Some("cluster") => cluster(args),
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
