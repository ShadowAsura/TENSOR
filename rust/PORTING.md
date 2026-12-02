# Porting guide (Python `torchsched` -> Rust `torch`)

Foundation (done): `ids`, `types`, `messages`, `events`, `metrics`,
`component`, `node`, `sim`, `util`, `workloads`, partial `scenarios`.
Read `src/component.rs`, `src/events.rs`, `src/node.rs`, `src/sim.rs` first.
`tests/sim_smoke.rs` shows a minimal component wired into a `Node`/`Simulator`.

Rules for every module:
* Behavior must match the Python module line for line (same protocol, same
  timers, same metrics, same message fields). Random *streams* may differ
  (new RNG), distributions must not.
* Determinism: never use `std::collections::HashMap/HashSet`; use
  `util::{FxMap, FxSet, OrdMap, OrdSet, ord_map(), ord_set()}`. If you
  iterate a map in a way that affects behavior, use an insertion-ordered
  `OrdMap`/`OrdSet` (or sort), never an `FxMap`.
* Randomness: `Rng::seeded(ctx.seed, &[node_id.hash(), incarnation], "purpose")`
  — one stream per purpose, created in the component constructor from
  the `NodeInfo` it is given (Python: `ctx.rng(purpose)`).
* Hot path: avoid allocation per event. Messages carry `Arc<Job>`/`Arc<Status>`;
  clone the `Arc`. Ids are `Copy`. Generated ids are `Tag::new(node, counter)`;
  fold the incarnation into the counter's high bits so a restarted node never
  reuses one.
* Timer keys: `TimerKey::local(kind)` / `with(kind, a)` / `with2(kind, a, b)`
  where `kind` is a small constant per component and `a`/`b` are ids' `.0 as u64`
  or `Tag.n`. `Node` stamps the owning component; you never set it.
* A component reads other components only through `Ctx` (neighbors, live,
  links, local_status) and changes them only by sending a message to its own node.
* Tests: port the relevant Python tests (`tests/test_*.py`) to `#[cfg(test)]`
  unit tests or `tests/*.rs`, driving your component directly with
  `testkit::{StubMembership, info}` and `NodeInfo::ctx`. Full-cluster tests
  come later, once `clusters.rs` exists.
* Do not edit foundation files. If you need a foundation change, make the
  smallest possible one, and call it out explicitly in your final report.
* Constructors: choose clean Rust signatures (take `&NodeInfo`, policy
  objects as `Box<dyn ...>`); `clusters.rs` will be written against them,
  so document them with a doc comment.

Retransmission (`retransmit.rs`, done): components that resend until acked own a
`Retransmitter`. Your own timer kinds must be < 128 (>= 128 is reserved for
resend timers); on every `TimerFired`, try `RtKey::from_timer(&key)` first.
Policy traits live in `component.rs` (`PlacementPolicy`, `ForwardingPolicy`,
`TopologyPolicy`); `membership::*` implement `MembershipRole`.
Run `cargo test` in your own worktree; commit to your branch when done.
