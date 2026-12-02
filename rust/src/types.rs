//! Plain data shared by every component (mirrors `torchsched/types/models.py`).

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::ids::{GpuType, GroupIndex, JobId, NodeId};

/// Identical GPUs on one node that a single job may span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuGroup {
    pub gpu_type: GpuType,
    pub count: u32,
    pub vram_gb: f64, // per GPU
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
}

/// A request for whole, homogeneous GPUs on one node, inside one group.
/// `runtime_by_gpu` keys are exactly the compatible GPU types (a tiny
/// vector: linear scan beats a map).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Job {
    pub job_id: JobId,
    pub gpu_count: u32,
    pub min_vram_gb: f64,
    /// On the wire an object `{"A100": 1.5}`, like Python's mapping.
    #[serde(with = "runtimes")]
    pub runtime_by_gpu: Vec<(GpuType, f64)>,
}

impl Job {
    pub fn runtime_on(&self, gpu_type: GpuType) -> Option<f64> {
        self.runtime_by_gpu.iter().find(|(t, _)| *t == gpu_type).map(|(_, r)| *r)
    }

    /// Whether this group could ever run the job, ignoring current load.
    pub fn can_use(&self, group: &GpuGroup) -> bool {
        self.runtime_on(group.gpu_type).is_some()
            && self.gpu_count <= group.count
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
            .filter(move |(_, (g, free))| job.can_use(g) && job.gpu_count <= **free)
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

/// `runtime_by_gpu` as a JSON object, keeping the order of the pairs.
mod runtimes {
    use serde::de::{MapAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::fmt;

    use crate::ids::GpuType;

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
