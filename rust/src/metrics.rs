//! Observations components emit for metrics (mirrors `types/metrics.py`).

use std::borrow::Cow;

use crate::ids::{GpuType, GroupIndex, JobId, NodeId};

/// Free-text reasons. Prefer `Cow::Borrowed("static reason")`.
pub type Reason = Cow<'static, str>;

#[derive(Clone, Debug)]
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
