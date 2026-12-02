//! Messages exchanged between nodes, and between components of one node
//! (mirrors `torchsched/types/messages.py`).
//!
//! `Message` is an enum with one struct per kind, serialized as
//! `{"type": "<Kind>", "body": {...}}` like the Python wire format, so
//! `wire_size` approximates the Python byte counts. `Job` and `Status`
//! travel as `Arc`s: cloning a message never deep-copies them.

use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::types::ids::{GroupIndex, HandoffId, JobId, NodeId, RequestId, ReservationId};
use crate::types::{Job, Member, Status};

/// An optional failure reason. (An alias, so serde does not try to borrow it from the input.)
pub type ReasonField = Option<&'static str>;

macro_rules! messages {
    ($( $(#[$doc:meta])* $name:ident { $( $(#[$fdoc:meta])* $f:ident : $t:ty ),* $(,)? } ),* $(,)?) => {
        $(
            $(#[$doc])*
            #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
            #[serde(deny_unknown_fields)]
            pub struct $name { $( $(#[$fdoc])* pub $f : $t ),* }
        )*

        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(tag = "type", content = "body")]
        pub enum Message { $( $name($name) ),* }

        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum MsgKind { $( $name ),* }

        impl MsgKind {
            pub const ALL: &'static [MsgKind] = &[ $( MsgKind::$name ),* ];
            pub fn name(self) -> &'static str {
                match self { $( MsgKind::$name => stringify!($name) ),* }
            }
        }

        impl Message {
            pub fn kind(&self) -> MsgKind {
                match self { $( Message::$name(_) => MsgKind::$name ),* }
            }
            pub fn kind_name(&self) -> &'static str { self.kind().name() }
        }

        $( impl From<$name> for Message { fn from(m: $name) -> Message { Message::$name(m) } } )*
    };
}

messages! {
    // ---- Worker protocol: scheduler <-> worker --------------------------
    ReserveRequest {
        request_id: RequestId,
        job: Arc<Job>,
        /// The GPU group the policy chose; None lets the worker pick.
        #[serde(deserialize_with = "crate::codec::required")]
        group: Option<GroupIndex>,
    },
    ReserveReply {
        request_id: RequestId,
        job_id: JobId,
        granted: bool,
        #[serde(deserialize_with = "crate::codec::required")]
        reservation_id: Option<ReservationId>,
        /// The group actually reserved, when granted.
        #[serde(deserialize_with = "crate::codec::required")]
        group: Option<GroupIndex>,
        /// Set when not granted.
        #[serde(deserialize_with = "crate::codec::reason")]
        reason: ReasonField,
        /// The worker's `Status::order_key()` right after the grant.
        #[serde(deserialize_with = "crate::codec::required")]
        order_key: Option<(u64, u64)>,
        #[serde(deserialize_with = "crate::codec::required")]
        status: Option<Arc<Status>>,
    },
    /// Release an unstarted reservation owned by the sender.
    ReleaseRequest { reservation_id: ReservationId },
    ReleaseReply { reservation_id: ReservationId },
    StartRequest { reservation_id: ReservationId },
    StartReply {
        reservation_id: ReservationId,
        started: bool,
        #[serde(deserialize_with = "crate::codec::reason")]
        reason: ReasonField,
    },
    /// Worker -> the scheduler that started the job.
    JobFinished {
        job_id: JobId,
        reservation_id: ReservationId,
        succeeded: bool,
        order_key: (u64, u64),
        #[serde(deserialize_with = "crate::codec::reason")]
        reason: ReasonField,
    },
    /// Worker -> scheduler: these reservations are still running.
    Heartbeat { reservation_ids: Vec<ReservationId> },
    /// Scheduler -> worker: `JobFinished` arrived, stop resending.
    FinishedAck { reservation_id: ReservationId },
    /// Sampling-time state query (Sparrow-style).
    ProbeRequest { request_id: RequestId },
    ProbeReply { request_id: RequestId, status: Arc<Status> },

    // ---- State dissemination: node <-> node -----------------------------
    StatusPush { statuses: Vec<Arc<Status>> },

    // ---- Local notifications: between components of one node ------------
    /// Worker -> dissemination: this node's free GPUs changed.
    StatusChanged { status: Arc<Status> },
    /// Dissemination -> scheduler: the view gained free capacity.
    CapacityAvailable {},

    // ---- Discovery: scheduler <-> dissemination on the same node --------
    LookupRequest { lookup_id: RequestId },
    LookupReply { lookup_id: RequestId, candidates: Vec<Arc<Status>> },

    // ---- Scheduling: scheduler <-> scheduler ----------------------------
    /// Hand ownership of a job to another scheduler.
    ForwardJob { job: Arc<Job>, visited: Vec<NodeId>, handoff_id: HandoffId },
    ForwardAck { job_id: JobId, handoff_id: HandoffId },

    // ---- Membership (SWIM piggybacks `updates` on every message) --------
    Ping { seq: RequestId, updates: Vec<Member> },
    PingReq { seq: RequestId, target: NodeId, updates: Vec<Member> },
    Ack { seq: RequestId, target: NodeId, updates: Vec<Member> },
    Join { member: Member },
    JoinReply { members: Vec<Member> },
    JoinRedirect { cell: u32, members: Vec<Member> },
    ContactRequest { cell: u32, dead: Vec<NodeId> },
    ContactReply { cell: u32, members: Vec<Member> },
    /// Worker -> coordinator: renew this node's membership lease.
    Alive { member: Member },
    /// Membership -> scheduler on the same node: these records changed.
    MembershipChanged { changes: Vec<Member> },
    /// Membership -> dissemination on the same node: report status again.
    ReportStatus {},
}

/// Size of the message as the Python codec's compact JSON would encode it
/// (approximately: ids serialize as their names). Allocation-free.
pub fn wire_size(msg: &Message) -> usize {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0 += buf.len();
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, msg).expect("messages serialize");
    counter.0
}
