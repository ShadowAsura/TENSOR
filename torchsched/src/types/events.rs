//! Inputs a runtime delivers to a node, and outputs a node returns
//! (mirrors `types/events.py` and `types/actions.py`).

use std::sync::Arc;

use crate::types::ids::{GpuType, GroupIndex, NodeId, ReservationId};
use crate::types::messages::{Message, MsgKind};
use crate::types::metrics::Metric;
use crate::types::Job;

/// What a component can be routed. Every `MsgKind` plus the two
/// non-message events a component may claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EventKind {
    Msg(MsgKind),
    JobSubmitted,
    ExecutionFinished,
}

#[derive(Clone, Debug)]
pub enum Event {
    /// The node (re)started with fresh state. Every component receives it.
    Boot,
    /// Asked to leave gracefully. Every component receives it.
    Leave,
    Received { sender: NodeId, msg: Message },
    /// Delivered to the component that armed the timer, with its own key.
    TimerFired(TimerKey),
    JobSubmitted(Arc<Job>),
    ExecutionFinished { reservation_id: ReservationId, succeeded: bool, reason: Option<&'static str> },
}

impl Event {
    /// The routing kind, for events that are routed by kind.
    pub fn kind(&self) -> Option<EventKind> {
        match self {
            Event::Received { msg, .. } => Some(EventKind::Msg(msg.kind())),
            Event::JobSubmitted(_) => Some(EventKind::JobSubmitted),
            Event::ExecutionFinished { .. } => Some(EventKind::ExecutionFinished),
            _ => None,
        }
    }
}

/// Which component of a node owns a timer. `Node` fills this in; components
/// never set it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Comp {
    Worker = 0,
    Membership = 1,
    Dissemination = 2,
    Scheduler = 3,
}

/// A timer's key within one component: a small `kind` the component defines
/// plus up to two integer arguments (e.g. an interned id's `.0` as `u64`, or
/// a `Tag::n`). Python used tuples like `("lease", "job-7")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TimerKey {
    pub comp: Comp, // stamped by Node; components pass any value (use `local`)
    pub kind: u8,
    pub a: u64,
    pub b: u64,
}

impl TimerKey {
    pub fn local(kind: u8) -> TimerKey {
        TimerKey { comp: Comp::Worker, kind, a: 0, b: 0 }
    }
    pub fn with(kind: u8, a: u64) -> TimerKey {
        TimerKey { comp: Comp::Worker, kind, a, b: 0 }
    }
    pub fn with2(kind: u8, a: u64, b: u64) -> TimerKey {
        TimerKey { comp: Comp::Worker, kind, a, b }
    }
}

#[derive(Clone, Debug)]
pub enum Action {
    /// Delivery may be delayed or lost. A send to self arrives at the same
    /// time, after events already queued, and is not network traffic.
    Send { to: NodeId, msg: Message },
    /// Re-arming an existing key replaces the pending timer. `delay >= 0`.
    SetTimer { key: TimerKey, delay: f64 },
    CancelTimer { key: TimerKey },
    /// Run `job` on GPUs reserved in `group`; the node later gets
    /// `ExecutionFinished`. Runtime is `job.runtime_on(gpu_type)`.
    Execute { reservation_id: ReservationId, job: Arc<Job>, group: GroupIndex, gpu_type: GpuType },
    /// Record a metric (no effect on behavior).
    Observe(Metric),
}

impl Action {
    pub fn send(to: NodeId, msg: impl Into<Message>) -> Action {
        Action::Send { to, msg: msg.into() }
    }
    pub fn set_timer(key: TimerKey, delay: f64) -> Action {
        debug_assert!(delay >= 0.0, "timer delay must be nonnegative");
        Action::SetTimer { key, delay }
    }
    pub fn cancel_timer(key: TimerKey) -> Action {
        Action::CancelTimer { key }
    }
}
