//! Observations components emit for metrics (mirrors `types/metrics.py`).

use std::borrow::Cow;

use serde::Serialize;

use crate::types::ids::{GpuType, GroupIndex, JobId, NodeId};

/// Free-text reasons. Prefer `Cow::Borrowed("static reason")`.
pub type Reason = Cow<'static, str>;

/// Serializes as the object of its fields (like Python's `to_data`); the
/// kind is [`Metric::name`].
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Metric {
    JobAccepted { job_id: JobId },
    JobForwarded { job_id: JobId, to: NodeId },
    ReservationRejected { job_id: JobId, worker: NodeId, reason: Reason },
    PlacementRetried { job_id: JobId, reason: Reason },
    /// `request` is the message type name, e.g. "ReserveRequest".
    RequestAbandoned { job_id: JobId, to: NodeId, request: &'static str },
    JobStarted { job_id: JobId, worker: NodeId, group: GroupIndex, gpu_type: GpuType, gpu_count: u32 },
    JobCompleted { job_id: JobId, worker: NodeId },
    JobInterrupted { job_id: JobId, worker: NodeId, reason: Reason },
    /// Terminal failure: the job will not be retried.
    JobFailed { job_id: JobId, reason: Reason },
}

impl Metric {
    /// The Python class name, e.g. `"JobCompleted"`.
    pub fn name(&self) -> &'static str {
        match self {
            Metric::JobAccepted { .. } => "JobAccepted",
            Metric::JobForwarded { .. } => "JobForwarded",
            Metric::ReservationRejected { .. } => "ReservationRejected",
            Metric::PlacementRetried { .. } => "PlacementRetried",
            Metric::RequestAbandoned { .. } => "RequestAbandoned",
            Metric::JobStarted { .. } => "JobStarted",
            Metric::JobCompleted { .. } => "JobCompleted",
            Metric::JobInterrupted { .. } => "JobInterrupted",
            Metric::JobFailed { .. } => "JobFailed",
        }
    }
}
