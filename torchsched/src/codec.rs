//! Encode messages to bytes and back (mirrors `torchsched/codec.py`).
//!
//! The format is compact JSON: `{"type": <message kind>, "body": {...}}`,
//! with nested models (`Job`, `Status`, ...) as objects of their fields and
//! tuples as arrays. Decoding is strict, like Python's: every field must be
//! present (an optional one as `null`), unknown fields and wrong types are
//! rejected, and models are validated (`GpuGroup`, `Job`, `Status`).

use std::borrow::Cow;
use std::fmt;
use std::sync::Mutex;

use serde::{Deserialize, Deserializer};

use crate::types::messages::Message;
use crate::types::{GpuGroup, Job, NodeSpec, Status};

/// Anything that is not a valid encoded message (Python: `ValueError`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecError(pub String);

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CodecError {}

fn invalid<T>(msg: impl Into<String>) -> Result<T, CodecError> {
    Err(CodecError(msg.into()))
}

/// For `Option` fields that must be present (as `null` or a value), unlike
/// serde's default of treating a missing `Option` as `None`.
pub fn required<'de, D: Deserializer<'de>, T: Deserialize<'de>>(d: D) -> Result<Option<T>, D::Error> {
    Option::<T>::deserialize(d)
}

static REASONS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
const MAX_REASONS: usize = 64;

/// A `&'static str` for a reason received off the wire. Reasons are a
/// handful of fixed phrases; each distinct one is leaked once, and past
/// `MAX_REASONS` distinct values a sender cannot grow memory further.
pub fn intern_reason(s: &str) -> &'static str {
    let mut seen = REASONS.lock().unwrap();
    if let Some(known) = seen.iter().find(|r| **r == s) {
        return known;
    }
    if seen.len() >= MAX_REASONS {
        return "unknown";
    }
    let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
    seen.push(leaked);
    leaked
}

/// `deserialize_with` for required `Option<&'static str>` reasons.
pub fn reason<'de, D: Deserializer<'de>>(d: D) -> Result<Option<&'static str>, D::Error> {
    Ok(Option::<Cow<'de, str>>::deserialize(d)?.map(|s| intern_reason(&s)))
}

fn check_group(g: &GpuGroup) -> Result<(), CodecError> {
    if g.gpu_type.name().is_empty() {
        return invalid("gpu_type must be nonempty");
    }
    if g.count < 1 {
        return invalid("count must be positive");
    }
    if !(g.vram_gb > 0.0 && g.vram_gb.is_finite()) {
        return invalid("vram_gb must be positive");
    }
    Ok(())
}

fn check_spec(spec: &NodeSpec) -> Result<(), CodecError> {
    if spec.node_id.name().is_empty() {
        return invalid("node_id must be nonempty");
    }
    spec.gpus.iter().try_for_each(check_group)
}

/// The invariants Python's `__post_init__` methods enforce, plus finiteness
/// (JSON has no NaN or infinity).
pub fn check_job(job: &Job) -> Result<(), CodecError> {
    if job.job_id.name().is_empty() {
        return invalid("job_id must be nonempty");
    }
    if job.gpu_count < 1 {
        return invalid("gpu_count must be positive");
    }
    if !(job.min_vram_gb >= 0.0 && job.min_vram_gb.is_finite()) {
        return invalid("min_vram_gb must be nonnegative");
    }
    if job.runtime_by_gpu.is_empty() || job.runtime_by_gpu.iter().any(|(_, r)| !(*r > 0.0 && r.is_finite())) {
        return invalid("runtime_by_gpu must be nonempty with positive runtimes");
    }
    Ok(())
}

fn check_status(status: &Status) -> Result<(), CodecError> {
    check_spec(&status.spec)?;
    if status.free_gpus.len() != status.spec.gpus.len() {
        return invalid("free_gpus must have one entry per GPU group");
    }
    for (free, group) in status.free_gpus.iter().zip(status.spec.gpus.iter()) {
        if *free > group.count {
            return invalid("free_gpus entries must be within each group's count");
        }
    }
    if !status.observed_at.is_finite() {
        return invalid("observed_at must be finite");
    }
    Ok(())
}

/// Check the models inside a message.
pub fn validate(msg: &Message) -> Result<(), CodecError> {
    use Message::*;
    match msg {
        ReserveRequest(m) => check_job(&m.job),
        ForwardJob(m) => check_job(&m.job),
        ReserveReply(m) => m.status.as_deref().map_or(Ok(()), check_status),
        ProbeReply(m) => check_status(&m.status),
        StatusChanged(m) => check_status(&m.status),
        StatusPush(m) => m.statuses.iter().try_for_each(|s| check_status(s)),
        LookupReply(m) => m.candidates.iter().try_for_each(|s| check_status(s)),
        _ => Ok(()),
    }
}

/// Compact JSON for `msg`. Fails for values JSON cannot carry (NaN).
pub fn encode(msg: &Message) -> Result<Vec<u8>, CodecError> {
    validate(msg).map_err(|e| CodecError(format!("cannot encode {}: {e}", msg.kind_name())))?;
    serde_json::to_vec(msg).map_err(|e| CodecError(format!("cannot encode {}: {e}", msg.kind_name())))
}

/// Parse an encoded message; every failure is a [`CodecError`].
pub fn decode(data: &[u8]) -> Result<Message, CodecError> {
    let payload: serde_json::Value = match serde_json::from_slice(data) {
        Ok(v) => v,
        Err(e) => return invalid(format!("not JSON: {e}")),
    };
    // Checked on the raw value so the errors read like Python's; the typed
    // parse below re-reads `data` to keep the order of object keys.
    let Some(object) = payload.as_object() else {
        return invalid("expected an object with exactly 'type' and 'body'");
    };
    if object.len() != 2 || !object.contains_key("type") || !object.contains_key("body") {
        return invalid("expected an object with exactly 'type' and 'body'");
    }
    match object["type"].as_str() {
        Some(name) if crate::types::messages::MsgKind::ALL.iter().any(|k| k.name() == name) => {}
        _ => return invalid(format!("unknown message type {}", object["type"])),
    }
    let name = object["type"].as_str().unwrap_or_default().to_owned();
    let msg: Message = match serde_json::from_slice(data) {
        Ok(m) => m,
        Err(e) => return invalid(format!("invalid {name}: {e}")),
    };
    validate(&msg).map_err(|e| CodecError(format!("invalid {name}: {e}")))?;
    Ok(msg)
}

/// Parse a job given as JSON (a `POST /jobs` body), with validation.
pub fn decode_job(data: &[u8]) -> Result<Job, CodecError> {
    let job: Job = serde_json::from_slice(data).map_err(|e| CodecError(e.to_string()))?;
    check_job(&job)?;
    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ids::{GpuType, JobId, NodeId, Tag};
    use crate::types::messages::*;
    use crate::types::{Member, MemberState};
    use serde_json::{json, Value};
    use std::sync::Arc;

    fn n(s: &str) -> NodeId {
        NodeId::new(s)
    }
    fn tag(node: &str, incarnation: u64, counter: u64) -> Tag {
        Tag::new(n(node), (incarnation << 40) | counter)
    }
    fn spec() -> NodeSpec {
        NodeSpec::new(
            n("w1"),
            vec![
                GpuGroup { gpu_type: GpuType::new("A100"), count: 2, vram_gb: 80.0 },
                GpuGroup { gpu_type: GpuType::new("L40"), count: 1, vram_gb: 48.0 },
            ],
        )
    }
    fn status() -> Arc<Status> {
        Arc::new(Status { spec: spec(), free_gpus: vec![1, 0], incarnation: 2, version: 7, observed_at: 3.25 })
    }
    fn job() -> Arc<Job> {
        Arc::new(Job {
            job_id: JobId::new("j1"),
            gpu_count: 2,
            min_vram_gb: 40.0,
            runtime_by_gpu: vec![(GpuType::new("A100"), 1.5), (GpuType::new("L40"), 2.0)],
        })
    }
    fn member() -> Member {
        Member {
            node_id: n("w1"),
            boot: 2,
            refute: 1,
            state: MemberState::Suspect,
            address: Some("http://w1:8000".into()),
        }
    }
    fn left() -> Member {
        Member { state: MemberState::Left, boot: 1, ..Member::new(n("w2"), 1) }
    }

    /// One instance of every message kind, using as many fields as possible.
    fn samples() -> Vec<Message> {
        let r = |k| tag("w1", 1, k);
        vec![
            ReserveRequest { request_id: tag("c", 1, 1), job: job(), group: Some(1) }.into(),
            ReserveRequest { request_id: tag("c", 1, 2), job: job(), group: None }.into(),
            ReserveReply {
                request_id: r(1),
                job_id: JobId::new("j1"),
                granted: true,
                reservation_id: Some(r(5)),
                group: Some(0),
                reason: None,
                order_key: Some((2, 8)),
                status: Some(status()),
            }
            .into(),
            ReserveReply {
                request_id: r(1),
                job_id: JobId::new("j1"),
                granted: false,
                reservation_id: None,
                group: None,
                reason: Some("no capacity"),
                order_key: None,
                status: None,
            }
            .into(),
            ReleaseRequest { reservation_id: r(5) }.into(),
            ReleaseReply { reservation_id: r(5) }.into(),
            StartRequest { reservation_id: r(5) }.into(),
            StartReply { reservation_id: r(5), started: false, reason: Some("expired") }.into(),
            JobFinished {
                job_id: JobId::new("j1"),
                reservation_id: r(5),
                succeeded: true,
                order_key: (2, 9),
                reason: None,
            }
            .into(),
            Heartbeat { reservation_ids: vec![r(5), r(6)] }.into(),
            FinishedAck { reservation_id: r(5) }.into(),
            ProbeRequest { request_id: r(2) }.into(),
            ProbeReply { request_id: r(2), status: status() }.into(),
            StatusPush {
                statuses: vec![
                    status(),
                    Arc::new(Status {
                        spec: NodeSpec::new(
                            n("w2"),
                            vec![GpuGroup { gpu_type: GpuType::new("T4"), count: 4, vram_gb: 16.0 }],
                        ),
                        free_gpus: vec![4],
                        incarnation: 1,
                        version: 0,
                        observed_at: 0.0,
                    }),
                ],
            }
            .into(),
            StatusChanged { status: status() }.into(),
            CapacityAvailable {}.into(),
            LookupRequest { lookup_id: r(3) }.into(),
            LookupReply { lookup_id: r(3), candidates: vec![status()] }.into(),
            ForwardJob { job: job(), visited: vec![n("a"), n("b")], handoff_id: tag("a", 1, 3) }.into(),
            ForwardAck { job_id: JobId::new("j1"), handoff_id: tag("a", 1, 3) }.into(),
            Ping { seq: tag("w1", 1, 3), updates: vec![member(), left()] }.into(),
            PingReq { seq: tag("w1", 1, 4), target: n("w2"), updates: vec![member()] }.into(),
            Ack { seq: tag("w1", 1, 4), target: n("w2"), updates: vec![] }.into(),
            Join { member: member() }.into(),
            JoinReply { members: vec![member(), left()] }.into(),
            JoinRedirect { cell: 3, members: vec![member()] }.into(),
            ContactRequest { cell: 2, dead: vec![n("w1")] }.into(),
            ContactReply { cell: 2, members: vec![member()] }.into(),
            Alive { member: left() }.into(),
            MembershipChanged { changes: vec![member()] }.into(),
            ReportStatus {}.into(),
        ]
    }

    #[test]
    fn every_message_kind_has_a_sample() {
        let kinds: Vec<_> = samples().iter().map(|m| m.kind()).collect();
        for kind in MsgKind::ALL {
            assert!(kinds.contains(kind), "no sample for {}", kind.name());
        }
    }

    #[test]
    fn round_trip_preserves_values() {
        for msg in samples() {
            let bytes = encode(&msg).unwrap();
            let decoded = decode(&bytes).unwrap_or_else(|e| panic!("{}: {e}", msg.kind_name()));
            assert_eq!(decoded, msg, "{}", msg.kind_name());
            assert_eq!(encode(&decoded).unwrap(), bytes);
        }
    }

    #[test]
    fn decoded_models_keep_their_values() {
        let StatusPush { statuses } = match decode(&encode(&StatusPush { statuses: vec![status()] }.into()).unwrap()).unwrap() {
            Message::StatusPush(m) => m,
            other => panic!("{other:?}"),
        };
        assert_eq!(statuses[0].free_gpus, vec![1, 0]);
        assert_eq!(statuses[0].spec.gpus[0].gpu_type.name(), "A100");
        let forward: Message = ForwardJob { job: job(), visited: vec![n("a")], handoff_id: tag("a", 1, 9) }.into();
        let Message::ForwardJob(f) = decode(&encode(&forward).unwrap()).unwrap() else { panic!() };
        assert_eq!(f.job.runtime_on(GpuType::new("L40")), Some(2.0));
        assert_eq!(f.handoff_id, tag("a", 1, 9));
    }

    #[test]
    fn enums_travel_as_their_values() {
        let data: Value = serde_json::from_slice(&encode(&Join { member: member() }.into()).unwrap()).unwrap();
        assert_eq!(data["body"]["member"]["state"], "suspect");
        let mut bad = data.clone();
        bad["body"]["member"]["state"] = json!("zombie");
        assert!(decode(bad.to_string().as_bytes()).is_err());
    }

    #[test]
    fn encoding_is_compact_json_with_a_type_tag() {
        let msg: Message = StartRequest { reservation_id: tag("w1", 1, 0) }.into();
        assert_eq!(
            encode(&msg).unwrap(),
            br#"{"type":"StartRequest","body":{"reservation_id":"w1:1:0"}}"#.to_vec()
        );
        // jobs carry their runtimes as an object, like Python's mapping
        let data: Value = serde_json::from_slice(&encode(&ReserveRequest { request_id: tag("c", 1, 1), job: job(), group: None }.into()).unwrap()).unwrap();
        assert_eq!(data["body"]["job"]["runtime_by_gpu"], json!({"A100": 1.5, "L40": 2.0}));
        assert_eq!(data["body"]["group"], Value::Null);
    }

    fn body(msg: Message) -> Value {
        serde_json::from_slice::<Value>(&encode(&msg).unwrap()).unwrap()["body"].clone()
    }

    fn raw(kind: &str, body: Value) -> Vec<u8> {
        json!({"type": kind, "body": body}).to_string().into_bytes()
    }

    fn rejected(data: &[u8], problem: &str) {
        let e = decode(data).expect_err(problem).to_string();
        assert!(e.contains(problem), "{e:?} does not mention {problem:?}");
    }

    #[test]
    fn malformed_input_is_rejected() {
        rejected(b"not json", "not JSON");
        rejected(b"[]", "exactly 'type' and 'body'");
        rejected(br#"{"type":"StartRequest","body":{},"x":1}"#, "exactly 'type' and 'body'");
        rejected(&raw("Nope", json!({})), "unknown message type");
        rejected(&raw("StartRequest", json!({})), "missing field");
        rejected(&raw("StartRequest", json!({"reservation_id": "w:1:1", "extra": 1})), "unknown field");
        rejected(&raw("StartRequest", json!({"reservation_id": 5})), "invalid type");
        rejected(&raw("StartRequest", json!({"reservation_id": "nonsense"})), "tag");
        rejected(&raw("StartReply", json!({"reservation_id": "w:1:1", "started": 1, "reason": null})), "invalid type");
        // an optional field may be null, but not absent
        rejected(&raw("StartReply", json!({"reservation_id": "w:1:1", "started": true})), "missing field");
        let finished: Message = JobFinished {
            job_id: JobId::new("j"),
            reservation_id: tag("w", 1, 1),
            succeeded: true,
            order_key: (1, 2),
            reason: None,
        }
        .into();
        let mut b = body(finished);
        b["order_key"] = json!([1]);
        rejected(&raw("JobFinished", b), "invalid length");
        let mut b = body(ReserveRequest { request_id: tag("c", 1, 1), job: job(), group: None }.into());
        b["group"] = json!(1.5);
        rejected(&raw("ReserveRequest", b), "invalid type");
        // model validation runs on decode: more free GPUs than the group has
        let mut b = body(StatusChanged { status: status() }.into());
        b["status"]["free_gpus"] = json!([9, 0]);
        rejected(&raw("StatusChanged", b), "within");
        let mut b = body(ReserveRequest { request_id: tag("c", 1, 1), job: job(), group: None }.into());
        b["job"]["gpu_count"] = json!(0);
        rejected(&raw("ReserveRequest", b), "gpu_count must be positive");
    }

    #[test]
    fn unencodable_values_are_rejected() {
        let mut nan = (*status()).clone();
        nan.observed_at = f64::NAN;
        assert!(encode(&StatusChanged { status: Arc::new(nan) }.into()).is_err()); // JSON has no NaN
    }

    #[test]
    fn reasons_are_interned() {
        let a = intern_reason("some reason");
        let b = intern_reason("some reason");
        assert!(std::ptr::eq(a, b));
    }

    #[test]
    fn tags_with_colons_in_the_node_id_round_trip() {
        let msg: Message = FinishedAck { reservation_id: tag("host:9", 3, 12) }.into();
        assert_eq!(decode(&encode(&msg).unwrap()).unwrap(), msg);
    }

    #[test]
    fn jobs_decode_with_validation() {
        let ok = br#"{"job_id":"x","gpu_count":1,"min_vram_gb":24,"runtime_by_gpu":{"L40":1.0,"A100":0.75}}"#;
        let job = decode_job(ok).unwrap();
        assert_eq!(job.runtime_by_gpu.len(), 2);
        assert!(decode_job(br#"{"job_id":"x","gpu_count":0,"min_vram_gb":24,"runtime_by_gpu":{"L40":1.0}}"#).is_err());
        assert!(decode_job(br#"{"job_id":"x","gpu_count":1,"runtime_by_gpu":{"L40":1.0}}"#).is_err());
        assert!(decode_job(br#"{"job_id":"x","gpu_count":1,"min_vram_gb":1,"runtime_by_gpu":{}}"#).is_err());
    }

    #[test]
    fn wire_size_matches_the_encoding() {
        for msg in samples() {
            // Ids print differently from Python, but the size is that of this encoding.
            assert_eq!(crate::types::messages::wire_size(&msg), encode(&msg).unwrap().len());
        }
    }
}
