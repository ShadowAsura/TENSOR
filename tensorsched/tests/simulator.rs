//! Foundation smoke test: a toy design exercising Node routing, timers,
//! sends, crashes with restart, and determinism.

use std::rc::Rc;
use std::sync::Arc;

use tensor::interfaces::*;
use tensor::types::events::*;
use tensor::types::ids::*;
use tensor::types::messages::*;
use tensor::types::metrics::Metric;
use tensor::node::*;
use tensor::runtime::sim::*;
use tensor::types::*;
use tensor::util::{ord_set, Rng};

struct Member1 {
    nodes: NodeSet,
}
impl Component for Member1 {
    fn accepts(&self) -> &'static [EventKind] {
        &[]
    }
    fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
}
impl MembershipRole for Member1 {
    fn view_len(&self) -> usize { self.nodes.len() }
    fn member(&self, _: NodeId) -> Option<&Member> { None }
    fn view_version(&self) -> u64 { 0 }
    fn live(&self) -> &NodeSet { &self.nodes }
    fn neighbors(&self) -> &NodeSet { &self.nodes }
    fn links(&self) -> &NodeSet { &self.nodes }
}

struct Dis;
impl Component for Dis {
    fn accepts(&self) -> &'static [EventKind] { &[] }
    fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
}
impl DisseminationRole for Dis {}

/// On Boot, arms a timer; each fire, pings a random other node. A job
/// submission executes immediately on a fake reservation.
struct Pinger {
    me: NodeId,
    rng: Rng,
    n: u64,
}
impl Component for Pinger {
    fn accepts(&self) -> &'static [EventKind] {
        &[EventKind::Msg(MsgKind::Ping), EventKind::JobSubmitted, EventKind::ExecutionFinished]
    }
    fn handle(&mut self, ev: &Event, _now: f64, ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        match ev {
            Event::Boot => out.push(Action::set_timer(TimerKey::local(1), 1.0)),
            Event::TimerFired(_) => {
                let peers: Vec<NodeId> = ctx.neighbors().iter().copied().filter(|n| *n != self.me).collect();
                let to = *self.rng.choice(&peers);
                self.n += 1;
                out.push(Action::send(to, Ping { seq: Tag::new(self.me, self.n), updates: vec![] }));
                out.push(Action::set_timer(TimerKey::local(1), 1.0));
            }
            Event::JobSubmitted(job) => {
                self.n += 1;
                out.push(Action::Execute {
                    reservation_id: Tag::new(self.me, self.n),
                    job: job.clone(),
                    group: 0,
                    gpu_type: GpuType::new("L40"),
                });
            }
            Event::ExecutionFinished { .. } => out.push(Action::Observe(Metric::JobCompleted {
                job_id: JobId::new("job-1"),
                worker: self.me,
            })),
            _ => {}
        }
    }
}
impl SchedulerRole for Pinger {
    fn owned_jobs(&self) -> Vec<JobId> { vec![] }
}

fn build(id: NodeId, all: &[NodeId], incarnation: u64) -> Node {
    let mut nodes = ord_set();
    nodes.extend(all.iter().copied());
    let info = NodeInfo {
        spec: NodeSpec::new(id, vec![]),
        incarnation,
        seed: 7,
        address: None,
    };
    let rng = Rng::seeded(7, &[id.hash(), incarnation], "ping");
    let mut node = Node::new(
        info,
        Box::new(Member1 { nodes }),
        Box::new(Dis),
        Some(Box::new(Pinger { me: id, rng, n: 0 })),
        None,
    );
    let all = all.to_vec();
    node.rebuild = Some(Rc::new(move |inc| build(id, &all, inc)));
    node
}

fn run() -> (u64, f64, usize) {
    let ids: Vec<NodeId> = (0..4).map(|i| NodeId::new(&format!("n{i}"))).collect();
    let nodes = ids.iter().map(|id| build(*id, &ids, 0)).collect();
    let mut sim = Simulator::new(nodes, 0.05, 1, None);
    let job = Arc::new(Job {
        job_id: JobId::new("job-1"),
        gpu_count: 1,
        min_vram_gb: 1.0,
        runtime_by_gpu: vec![(GpuType::new("L40"), 3.0)], gpus_by_type: Vec::new(),
    });
    sim.submit(job, 0.5, ids[0]);
    sim.crash(ids[1], 2.5, Some(4.0));
    let r = sim.run(Some(10.0), false);
    (r.messages.get(MsgKind::Ping), r.end_time, r.dropped.total() as usize)
}

#[test]
fn deterministic_and_sane() {
    let a = run();
    let b = run();
    assert_eq!(a, b);
    // 4 nodes ping once a second for ~10s (n1 is down for 1.5 of them)
    assert!(a.0 > 25 && a.0 <= 40, "pings: {}", a.0);
}

#[test]
fn execution_recorded_and_job_completes() {
    let ids: Vec<NodeId> = (0..2).map(|i| NodeId::new(&format!("m{i}"))).collect();
    let nodes = ids.iter().map(|id| build(*id, &ids, 0)).collect();
    let mut sim = Simulator::new(nodes, 0.0, 1, None);
    let job = Arc::new(Job {
        job_id: JobId::new("job-1"),
        gpu_count: 1,
        min_vram_gb: 1.0,
        runtime_by_gpu: vec![(GpuType::new("L40"), 3.0)], gpus_by_type: Vec::new(),
    });
    sim.submit(job, 0.5, ids[0]);
    let r = sim.run(Some(100.0), true);
    assert_eq!(r.executions.len(), 1);
    assert!((r.executions[0].end - 3.5).abs() < 1e-9);
    assert!(r.end_time < 4.0, "stopped when jobs done, got {}", r.end_time);
}
