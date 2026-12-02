# TORCH in Rust

A Rust port of the `torchsched` package: the same message-driven nodes, a
deterministic simulator, a sweep tool, and an HTTP runtime that runs one node
per process. `PORTING.md` has the rules the port follows.

## Build

```sh
cd rust
cargo build --release                       # torch-sweep and torch-node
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
(`deploy/cluster.json`, `deploy/cluster-cells.json`); see `src/config.rs` for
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

## Test

```sh
cargo test                       # unit tests, simulated clusters, HTTP clusters
cargo test --no-default-features # without the HTTP runtime
```

`tests/http_runtime.rs` ports `tests/test_http_runtime.py`: whole clusters of
runtimes on ephemeral loopback ports.
