# TORCH in Rust

A Rust port of the `torchsched` package: the same message-driven nodes, a
deterministic simulator, a sweep tool, and an HTTP runtime that runs one node
per process.

## Layout

`src/` mirrors the Python package:

| Module | Contents |
| --- | --- |
| `types/` | ids, models, messages, events and actions, metrics |
| `interfaces/` | the component roles, and the placement/forwarding/topology policy traits |
| `worker`, `scheduler`, `beehive`, `retransmit`, `node` | the node and its components |
| `membership/`, `dissemination/`, `placement/`, `forwarding/`, `topology` | the pluggable protocols and policies |
| `scenarios`, `workloads` | faults and seeded job streams |
| `clusters/` | builders that assemble nodes into a design, and cluster-file loading (`config`) |
| `runtime/` | `sim` (deterministic simulator) and `http` (one node as a service) |
| `experiments/` | the seeded runner and sweep argument parsing |
| `codec` | the wire format |
| `util`, `testkit` | deterministic hashing/RNG/collections, and test helpers |

`src/bin/` holds `torch-sweep`, `torch-node` and `torch-tools`; `tests/` holds the integration tests.

## Build

```sh
cd torchsched
cargo build --release                       # torch-sweep, torch-node, torch-tools
cargo build --release --no-default-features # simulator and torch-sweep only
```

The `http` feature (on by default) adds `torch-node` and its dependencies
(tokio, axum, reqwest without TLS, clap). Nothing needs system libraries.

## `torch-sweep`: simulate

```sh
cargo run --release --bin torch-sweep -- --out results/rust --designs gossip beehive --seeds 30
```

Run it with `--help` for every option (designs, placement, membership,
sweeps, fault scenarios).

## `torch-node`: one node as an HTTP service

```sh
torch-node --cluster deploy/cluster.json --design gossip --node l40-1 --port 8101
```

Flags are those of `python -m torchsched.runtime.http`: `--cluster`,
`--node`, `--design`, `--membership static|swim|registry`, `--host`,
`--port`, `--execution-scale`, `--leave-grace`, `--allow-fault-injection`.
`--healthcheck [--port N]` asks a node on this host whether it is up (exit
code 0 or 1; used by the Compose health check). SIGTERM leaves gracefully
and then exits.

The cluster file is the one the Python runtime reads
(`deploy/cluster.json`, `deploy/cluster-cells.json`); see `src/clusters/config.rs` for
the keys and `needed_addresses` for which addresses a node must be given. The
HTTP API is the Python one: `GET /health`, `POST /messages` (sender in
`X-Torch-Sender`, its address in `X-Torch-Sender-Address`), `POST /jobs`
(also `/submit`), `GET /jobs`, `GET /status`, `GET /observations?since=`,
`GET /metrics`, `POST /leave`, and `PUT` or `POST /faults` with
`--allow-fault-injection`. `deploy/demo.py` and `deploy/cloud.py` drive it
unchanged. To try it by hand, copy a cluster file, set `"addresses"` to
`127.0.0.1` ports, and start one `torch-node` per node.

Messages travel as the Python codec's JSON, `{"type": ..., "body": ...}`
(`src/codec.rs`), except that run-time ids (reservations, requests, handoffs)
are `node:incarnation:counter` strings, so Rust and Python nodes do not
interoperate in one cluster.

## `torch-tools`: scenarios and workloads as JSON

`deploy/demo.py` has no Python copy of the scenario or workload logic; it
runs this binary (always built, no `http` feature needed). It prints JSON on
stdout; errors go to stderr with exit code 1 (2 for bad usage).

```sh
torch-tools scenario FILE [--seed N] [--nodes a,b,c] [--horizon SECONDS]
torch-tools workload [--seed N] [--jobs N] [--arrival-rate R]
torch-tools membership KIND < cluster.json
```

* `scenario` validates the file (`torch::scenarios`) and resolves its
  `random_crashes` among `--nodes` for `--seed`; `--horizon` is the last job
  arrival, the end of the default crash window. It prints `crashes`
  (`node`, `at`, `restart_at`), `partitions`, `losses` (the entries `PUT
  /faults` takes, in scenario seconds), `joins` (with `gpus`), `leaves`, and
  the derived sorted sets `crashed`, `partitioned`, `joined` and `nodes`.
* `workload` prints `{"submissions": [{"at": s, "job": {...}}]}`; each `job`
  is a `POST /jobs` body, ids `job-1`, `job-2`, ...
* `membership` rewrites a cluster config (stdin) for `static`, `swim` or
  `registry` membership (`clusters::config::with_membership`).

The demo finds the binary in `$TORCH_BIN_DIR`, then `torchsched/target/release/`,
then on the `PATH`.

## Test

```sh
cargo test                       # unit tests, simulated clusters, HTTP clusters
cargo test --no-default-features # without the HTTP runtime
```

`tests/http_runtime.rs` ports `tests/test_http_runtime.py`: whole clusters of
runtimes on ephemeral loopback ports.
