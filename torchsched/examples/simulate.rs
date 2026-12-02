//! Simulate a six-node gossip cluster under a seeded workload.
//!
//!     cargo run --release --example simulate

use torch::clusters::{self, ForwardingSpec, Layout, PeerOptions, PlacementKind};
use torch::topology;
use torch::types::ids::NodeId;
use torch::types::metrics::Metric;
use torch::types::{GpuGroup, NodeSpec};
use torch::runtime::sim::Simulator;
use torch::workloads::poisson_workload;

fn main() -> Result<(), String> {
    let group = |kind: &str, vram_gb: f64| GpuGroup { gpu_type: kind.into(), count: 2, vram_gb };
    let mut specs = Vec::new();
    for i in 1..=3 {
        specs.push(NodeSpec::new(NodeId::new(&format!("l40-{i}")), vec![group("L40", 48.0)]));
        specs.push(NodeSpec::new(NodeId::new(&format!("a100-{i}")), vec![group("A100", 80.0)]));
    }
    let ids: Vec<NodeId> = specs.iter().map(|s| s.node_id).collect();

    let forwarding = ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 };
    let options = PeerOptions::new(PlacementKind::Backfill, Some(forwarding), 0.25, 0);
    let layout = Layout::Static {
        neighborhoods: topology::ring_with_shortcuts(&ids, 1, 0)?,
        members: None,
        links: None,
    };
    let nodes = clusters::gossip(&specs, layout, &options, 0.5, 3.0)?;

    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    for (i, submission) in poisson_workload(0, 50, 3.0).into_iter().enumerate() {
        sim.submit(submission.job, submission.at, ids[i % ids.len()]);
    }
    let result = sim.run(Some(10_000.0), true);

    let done = result.observations.iter().filter(|o| matches!(o.metric, Metric::JobCompleted { .. })).count();
    println!("{done} jobs done by t={:.1} s, {} messages", result.end_time, result.messages.total());
    Ok(())
}
