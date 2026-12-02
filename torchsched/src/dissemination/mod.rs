pub mod gossip;
pub mod periodic;
pub mod sampling;
pub mod centralized;

use crate::types::Status;
use std::sync::Arc;

/// Whether `new` may offer capacity that `old` did not: the node is new or
/// restarted, its hardware changed, or some group has more free GPUs.
pub fn gained_capacity(old: Option<&Status>, new: &Status) -> bool {
    let Some(old) = old else { return true };
    if old.incarnation != new.incarnation
        || !(Arc::ptr_eq(&old.spec.gpus, &new.spec.gpus) || old.spec == new.spec)
    {
        return true;
    }
    new.free_gpus.iter().zip(old.free_gpus.iter()).any(|(n, o)| n > o)
}

#[cfg(test)]
pub(crate) mod test_support {
    use crate::interfaces::{Component, Ctx, WorkerRole};
    use crate::types::events::{Action, Event, EventKind};
    use crate::types::ids::NodeId;
    use crate::types::{GpuGroup, NodeSpec, Status};
    use std::sync::Arc;

    pub fn spec(id: &str) -> NodeSpec {
        NodeSpec::new(NodeId::new(id), vec![GpuGroup { gpu_type: "A100".into(), count: 2, vram_gb: 80.0 }])
    }
    pub fn record(id: &str, version: u64, free: u32, at: f64, inc: u64) -> Arc<Status> {
        Arc::new(Status { spec: spec(id), free_gpus: vec![free], incarnation: inc, version, observed_at: at })
    }

    /// A worker that always reports a fixed status (observed_at = now).
    pub struct StubWorker(pub Status);
    impl Component for StubWorker {
        fn accepts(&self) -> &'static [EventKind] {
            &[]
        }
        fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
    }
    impl WorkerRole for StubWorker {
        fn status(&self, now: f64) -> Arc<Status> {
            let mut s = self.0.clone();
            s.observed_at = now;
            Arc::new(s)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    #[test]
    fn gained() {
        let a = record("a", 1, 1, 0.0, 1);
        assert!(gained_capacity(None, &a));
        assert!(!gained_capacity(Some(&a), &record("a", 2, 0, 0.0, 1)));
        assert!(gained_capacity(Some(&a), &record("a", 2, 2, 0.0, 1)));
        assert!(gained_capacity(Some(&a), &record("a", 0, 0, 0.0, 2)));
    }
}
