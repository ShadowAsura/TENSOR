//! Tests ported from `tests/test_core_types.py` (model section).

use super::*;

fn g(t: &str, c: u32, v: f64) -> GpuGroup {
    GpuGroup { gpu_type: GpuType::new(t), count: c, vram_gb: v }
}
fn mixed() -> NodeSpec {
    NodeSpec::new(NodeId::new("ws-1"), vec![g("RTX4090", 1, 24.0), g("A6000", 2, 48.0)])
}
fn job(id: &str, count: u32, vram: f64, rt: &[(&str, f64)]) -> Job {
    Job {
        job_id: JobId::new(id),
        gpu_count: count,
        min_vram_gb: vram,
        runtime_by_gpu: rt.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(),
    }
}
fn j(count: u32, vram: f64) -> Job {
    job("j1", count, vram, &[("RTX4090", 2.0), ("A6000", 3.0)])
}
fn status(free: Vec<u32>, inc: u64, ver: u64) -> Status {
    Status { spec: mixed(), free_gpus: free, incarnation: inc, version: ver, observed_at: 2.0 }
}

#[test]
fn gpu_group_and_node_spec_validation() {
    let t = GpuType::new("A100");
    assert!(GpuGroup::new(t, 0, 80.0).is_err());
    assert!(GpuGroup::new(t, 1, 0.0).is_err());
    assert!(GpuGroup::new(t, 1, -1.0).is_err());
    assert!(GpuGroup::new(t, 1, f64::NAN).is_err());
    assert!(GpuGroup::new(GpuType::new(""), 1, 80.0).is_err());
    assert!(GpuGroup::new(t, 1, 80.0).is_ok());
    assert!(NodeSpec::checked(NodeId::new(""), vec![]).is_err());
    assert!(NodeSpec::checked(NodeId::new("n"), vec![g("A100", 0, 1.0)]).is_err());
    assert_eq!(mixed().gpu_count(), 3);
    let c = NodeSpec::checked(NodeId::new("coordinator"), vec![]).unwrap();
    assert!(c.gpus.is_empty() && c.gpu_count() == 0);
}

#[test]
fn job_validation() {
    assert!(j(1, 16.0).validate().is_ok());
    assert!(job("", 1, 16.0, &[("A", 1.0)]).validate().is_err());
    assert!(j(0, 16.0).validate().is_err());
    assert!(j(1, -1.0).validate().is_err());
    assert!(j(1, f64::NAN).validate().is_err());
    assert!(job("j", 1, 1.0, &[("A6000", 0.0)]).validate().is_err());
    assert!(job("j", 1, 1.0, &[("A6000", f64::NAN)]).validate().is_err());
    assert!(job("j", 1, 1.0, &[]).validate().is_err());
    assert!(job("j", 1, 0.0, &[("A6000", 1.0)]).validate().is_ok());
    assert!(Job::checked(JobId::new("j"), 0, 1.0, vec![(GpuType::new("A"), 1.0)]).is_err());
}

#[test]
fn compatibility_considers_each_group_separately() {
    let m = mixed();
    assert!(j(1, 16.0).can_use(&m.gpus[0]));
    let two = j(2, 16.0);
    assert!(!two.can_use(&m.gpus[0]));
    assert!(two.can_use(&m.gpus[1]));
    assert!(!m.gpus.iter().any(|x| j(3, 16.0).can_use(x)));
    let a100 = job("j", 1, 16.0, &[("A100", 1.0)]);
    assert!(!m.gpus.iter().any(|x| a100.can_use(x)));
    assert!(!j(1, 40.0).can_use(&m.gpus[0]));
    assert!(j(1, 40.0).can_use(&m.gpus[1]));
    assert!(j(1, 48.0).can_use(&m.gpus[1]));
    assert!(!j(1, 48.5).can_use(&m.gpus[1]));
}

#[test]
fn runtime_lookup_ignores_key_order() {
    let a = job("j", 1, 1.0, &[("RTX4090", 2.0), ("A6000", 3.0)]);
    let b = job("j", 1, 1.0, &[("A6000", 3.0), ("RTX4090", 2.0)]);
    for t in ["RTX4090", "A6000", "L40"] {
        assert_eq!(a.runtime_on(GpuType::new(t)), b.runtime_on(GpuType::new(t)));
    }
    assert_eq!(a.runtime_on(GpuType::new("L40")), None);
}

#[test]
fn status_reports_free_gpus_per_group() {
    let s = status(vec![1, 1], 1, 4);
    assert_eq!(s.node_id(), NodeId::new("ws-1"));
    assert_eq!(s.order_key(), (1, 4));
    assert_eq!(s.fitting_groups(&j(1, 16.0)).collect::<Vec<_>>(), vec![0, 1]);
    assert_eq!(s.fitting_groups(&j(1, 40.0)).collect::<Vec<_>>(), vec![1]);
    assert_eq!(s.fitting_groups(&j(2, 16.0)).count(), 0);
    assert!(s.validate().is_ok());
    assert!(status(vec![1], 1, 0).validate().is_err());
    assert!(status(vec![2, 0], 1, 0).validate().is_err());
    assert!(status(vec![1, 3], 1, 0).validate().is_err());
    assert!(status(vec![0, 0], 1, 0).validate().is_ok());
    assert!(Status::checked(mixed(), vec![9, 0], 1, 0, 0.0).is_err());
}

#[test]
fn status_order_puts_a_restart_after_any_earlier_version() {
    assert!(status(vec![1, 2], 2, 0).order_key() > status(vec![0, 0], 1, 50).order_key());
}

#[test]
fn member_ordering_and_liveness() {
    let mut m = Member::new(NodeId::new("a"), 2);
    for (st, live) in [(MemberState::Suspect, true), (MemberState::Dead, false), (MemberState::Left, false)] {
        let prev = m.key();
        m.state = st;
        assert!(m.key() > prev);
        assert_eq!(m.live(), live);
    }
    let mut newer = Member::new(NodeId::new("a"), 3);
    assert!(newer.key() > m.key());
    newer.boot = 2;
    newer.refute = 1;
    assert!(newer.key() > m.key());
}
