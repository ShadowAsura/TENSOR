//! Plain data shared by every component.

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::types::ids::{GpuType, GroupIndex, JobId, NodeId};

/// Identical GPUs on one node that a single job may span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuGroup {
    pub gpu_type: GpuType,
    pub count: u32,
    pub vram_gb: f64, // per GPU
}

impl GpuGroup {
    /// Validating constructor.
    pub fn new(gpu_type: GpuType, count: u32, vram_gb: f64) -> Result<GpuGroup, String> {
        let g = GpuGroup { gpu_type, count, vram_gb };
        g.validate()?;
        Ok(g)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.gpu_type.name().is_empty() {
            return Err("gpu_type must be nonempty".into());
        }
        if self.count < 1 {
            return Err("count must be positive".into());
        }
        if !(self.vram_gb > 0.0) {
            return Err("vram_gb must be positive".into());
        }
        Ok(())
    }
}

/// Static description of one node's hardware. Cheap to clone.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSpec {
    pub node_id: NodeId,
    pub gpus: Arc<[GpuGroup]>,
}

impl NodeSpec {
    pub fn new(node_id: NodeId, gpus: Vec<GpuGroup>) -> NodeSpec {
        NodeSpec { node_id, gpus: gpus.into() }
    }
    pub fn gpu_count(&self) -> u32 {
        self.gpus.iter().map(|g| g.count).sum()
    }
    /// Validating constructor.
    pub fn checked(node_id: NodeId, gpus: Vec<GpuGroup>) -> Result<NodeSpec, String> {
        let s = NodeSpec::new(node_id, gpus);
        s.validate()?;
        Ok(s)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.node_id.name().is_empty() {
            return Err("node_id must be nonempty".into());
        }
        self.gpus.iter().try_for_each(|g| g.validate())
    }
}

/// A request for whole, homogeneous GPUs on one node, inside one group.
/// `runtime_by_gpu` keys are exactly the compatible GPU types (a tiny
/// vector: linear scan beats a map). A job that is split differently on
/// different types, as a model needs more small GPUs than large ones, lists
/// those counts in `gpus_by_type`; other types take `gpu_count`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub job_id: JobId,
    pub gpu_count: u32,
    pub min_vram_gb: f64,
    /// On the wire an object `{"A100": 1.5}`.
    #[serde(with = "runtimes")]
    pub runtime_by_gpu: Vec<(GpuType, f64)>,
    /// On the wire an object `{"T4": 8}`, omitted when empty.
    #[serde(default, with = "counts", skip_serializing_if = "Vec::is_empty")]
    pub gpus_by_type: Vec<(GpuType, u32)>,
}

impl Job {
    /// Validating constructor.
    pub fn checked(
        job_id: JobId,
        gpu_count: u32,
        min_vram_gb: f64,
        runtime_by_gpu: Vec<(GpuType, f64)>,
    ) -> Result<Job, String> {
        let j = Job { job_id, gpu_count, min_vram_gb, runtime_by_gpu, gpus_by_type: Vec::new() };
        j.validate()?;
        Ok(j)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.job_id.name().is_empty() {
            return Err("job_id must be nonempty".into());
        }
        if self.gpu_count < 1 {
            return Err("gpu_count must be positive".into());
        }
        if !(self.min_vram_gb >= 0.0) {
            return Err("min_vram_gb must be nonnegative".into());
        }
        if self.runtime_by_gpu.is_empty() || self.runtime_by_gpu.iter().any(|(_, t)| !(*t > 0.0)) {
            return Err("runtime_by_gpu must be nonempty with positive runtimes".into());
        }
        if self.gpus_by_type.iter().any(|(_, n)| *n < 1) {
            return Err("gpus_by_type counts must be positive".into());
        }
        Ok(())
    }
    /// The GPUs the job takes on this type.
    pub fn gpus_on(&self, gpu_type: GpuType) -> u32 {
        self.gpus_by_type.iter().find(|(t, _)| *t == gpu_type).map_or(self.gpu_count, |(_, n)| *n)
    }
    pub fn runtime_on(&self, gpu_type: GpuType) -> Option<f64> {
        self.runtime_by_gpu.iter().find(|(t, _)| *t == gpu_type).map(|(_, r)| *r)
    }

    /// Whether this group could ever run the job, ignoring current load.
    pub fn can_use(&self, group: &GpuGroup) -> bool {
        self.runtime_on(group.gpu_type).is_some()
            && self.gpus_on(group.gpu_type) <= group.count
            && self.min_vram_gb <= group.vram_gb
    }
}

/// One worker's resource state at a point in time. Records from the same
/// node are ordered by `(incarnation, version)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Status {
    pub spec: NodeSpec,
    /// `free_gpus[i]` is the number of free GPUs in `spec.gpus[i]`.
    pub free_gpus: Vec<u32>,
    pub incarnation: u64,
    pub version: u64,
    pub observed_at: f64,
}

impl Status {
    /// Validating constructor.
    pub fn checked(
        spec: NodeSpec,
        free_gpus: Vec<u32>,
        incarnation: u64,
        version: u64,
        observed_at: f64,
    ) -> Result<Status, String> {
        let s = Status { spec, free_gpus, incarnation, version, observed_at };
        s.validate()?;
        Ok(s)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.free_gpus.len() != self.spec.gpus.len() {
            return Err("free_gpus must have one entry per GPU group".into());
        }
        for (free, group) in self.free_gpus.iter().zip(self.spec.gpus.iter()) {
            if *free > group.count {
                return Err("free_gpus entries must be within each group's count".into());
            }
        }
        Ok(())
    }
    pub fn node_id(&self) -> NodeId {
        self.spec.node_id
    }
    pub fn order_key(&self) -> (u64, u64) {
        (self.incarnation, self.version)
    }
    /// Groups that could run the job now, according to this (possibly stale) record.
    pub fn fitting_groups<'a>(&'a self, job: &'a Job) -> impl Iterator<Item = GroupIndex> + 'a {
        self.spec
            .gpus
            .iter()
            .zip(self.free_gpus.iter())
            .enumerate()
            .filter(move |(_, (g, free))| job.can_use(g) && job.gpus_on(g.gpu_type) <= **free)
            .map(|(i, _)| i)
    }
}

/// A placement decision: try `job_id` on one GPU group of `node_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Assignment {
    pub job_id: JobId,
    pub node_id: NodeId,
    pub group: GroupIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemberState {
    Alive,
    Suspect,
    Dead,
    Left,
}

impl MemberState {
    /// At the same (boot, refute), a later state overrides an earlier one.
    pub fn rank(self) -> u8 {
        match self {
            MemberState::Alive => 0,
            MemberState::Suspect => 1,
            MemberState::Dead => 2,
            MemberState::Left => 3,
        }
    }
}

/// One node's membership record, ordered by `key()`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub node_id: NodeId,
    pub boot: u64,
    pub refute: u64,
    pub state: MemberState,
    #[serde(deserialize_with = "crate::codec::required")]
    pub address: Option<Arc<str>>,
}

impl Member {
    pub fn new(node_id: NodeId, boot: u64) -> Member {
        Member { node_id, boot, refute: 0, state: MemberState::Alive, address: None }
    }
    pub fn key(&self) -> (u64, u64, u8) {
        (self.boot, self.refute, self.state.rank())
    }
    pub fn live(&self) -> bool {
        matches!(self.state, MemberState::Alive | MemberState::Suspect)
    }
}

#[cfg(test)]
mod tests {
    // Model validation and ordering rules.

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
            runtime_by_gpu: rt.iter().map(|(t, r)| (GpuType::new(t), *r)).collect(), gpus_by_type: Vec::new(),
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
}

/// `runtime_by_gpu` as a JSON object, keeping the order of the pairs.
mod counts {
    use serde::ser::SerializeMap;
    use serde::{Deserialize, Deserializer, Serializer};
    use std::collections::BTreeMap;

    use crate::types::ids::GpuType;

    pub fn serialize<S: Serializer>(pairs: &[(GpuType, u32)], s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(pairs.len()))?;
        for (gpu, count) in pairs {
            map.serialize_entry(gpu, count)?;
        }
        map.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(GpuType, u32)>, D::Error> {
        let map = BTreeMap::<String, u32>::deserialize(d)?;
        Ok(map.into_iter().map(|(t, n)| (GpuType::new(&t), n)).collect())
    }
}

mod runtimes {
    use serde::de::{MapAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::fmt;

    use crate::types::ids::GpuType;

    pub fn serialize<S: Serializer>(pairs: &[(GpuType, f64)], s: S) -> Result<S::Ok, S::Error> {
        let mut map = s.serialize_map(Some(pairs.len()))?;
        for (gpu, runtime) in pairs {
            map.serialize_entry(gpu, runtime)?;
        }
        map.end()
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<(GpuType, f64)>, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vec<(GpuType, f64)>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object of GPU type to runtime")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut pairs: Vec<(GpuType, f64)> = Vec::new();
                while let Some((gpu, runtime)) = map.next_entry::<GpuType, f64>()? {
                    match pairs.iter_mut().find(|(g, _)| *g == gpu) {
                        Some(entry) => entry.1 = runtime, // the last one wins, as in a dict
                        None => pairs.push((gpu, runtime)),
                    }
                }
                Ok(pairs)
            }
        }
        d.deserialize_map(V)
    }
}
