//! Simulate a six-node gossip cluster running a few hand-made jobs.
//!
//!     cargo run --release --example simulate

use std::sync::Arc;

use tensor::clusters::{self, ForwardingSpec, Layout, PeerOptions, PlacementKind};
use tensor::experiments::runner::fleet_cluster;
use tensor::runtime::sim::Simulator;
use tensor::topology;
use tensor::types::ids::{GpuType, JobId, NodeId};
use tensor::types::metrics::Metric;
use tensor::types::Job;

fn main() -> Result<(), String> {
    // Six 8-GPU nodes, one or two of each of most GPU types.
    let specs = fleet_cluster(6);
    let ids: Vec<NodeId> = specs.iter().map(|s| s.node_id).collect();

    let forwarding = ForwardingSpec::Ring { order: Some(ids.clone()), seed: 0, hold: 0.0, jitter: 0.0 };
    let options = PeerOptions::new(PlacementKind::Backfill, Some(forwarding), 0.25, 0);
    let layout = Layout::Static {
        neighborhoods: topology::ring_with_shortcuts(&ids, 1, 0)?,
        members: None,
        links: None,
    };
    let nodes = clusters::gossip(&specs, layout, &options, Default::default())?;

    let mut sim = Simulator::new(nodes, 0.02, 0, None);
    // 50 one-GPU jobs, one every third of a second, faster on faster GPUs.
    for i in 0..50 {
        let runtimes: Vec<(GpuType, f64)> = specs
            .iter()
            .zip([4.0, 3.0, 2.5, 2.0, 1.5, 1.0].into_iter().cycle())
            .map(|(spec, runtime)| (spec.gpus[0].gpu_type, runtime))
            .collect();
        let mut distinct = runtimes.clone();
        distinct.dedup_by_key(|r| r.0);
        let job = Job::checked(JobId::new(&format!("job-{i}")), 1, 0.0, distinct)?;
        sim.submit(Arc::new(job), i as f64 / 3.0, ids[i % ids.len()]);
    }
    let result = sim.run(Some(10_000.0), true);

    let done = result.observations.iter().filter(|o| matches!(o.metric, Metric::JobCompleted { .. })).count();
    println!("{done} jobs done by t={:.1} s, {} messages", result.end_time, result.messages.total());
    Ok(())
}
