# TENSOR

**T**opology-aware **E**ventually-consistent **N**eighborhood **S**cheduling
for **O**rchestrated **R**esources.

TENSOR studies decentralized scheduling of GPU jobs on heterogeneous
clusters, and what different amounts of consistency cost. Every scheduling
design is written once, as message-driven state machines in the
`tensorsched` Rust crate. The same nodes run in a deterministic simulator for
experiments and as one HTTP process per node for deployments.

All compute is simulated: jobs run for their given runtime, so nothing
needs physical GPUs.

## Division of work

| Student | Responsible for |
| --- | --- |
| Eliot Hall | Simulator optimization, deployment, SWIM membership, and running the final experiments |
| Sriram Loganathan | Initial simulator prototype, initial experiment setup, the dissemination components, and security |
| Noah Ruderman | Placement strategies (including Beehive) and job forwarding |

## Designs

| Design | How schedulers learn about free capacity |
| --- | --- |
| `centralized` | Workers report to one coordinator, which schedules every job from a complete view. |
| `gossip` | A node keeps a record of every node. When it learns of a change (its own, or a newer record from a peer), it passes it to `fanout` random neighbors (default 3) after `rumor_delay` (default 10 ms). Every `sync_interval` (default 30 s) it also sends its whole view to one neighbor, which repairs what was missed. |
| `periodic` | Every interval, each node sends only its own status to every neighbor (Navigator-style bounded staleness). |
| `beehive` | Try local GPUs, then reserve on sampled neighbors and route jobs through the neighborhood. |
| `sampling` | No standing view. For each placement round, a scheduler probes `sample_size - 1` random neighbors (Sparrow-style). |

Every message goes to one node. IP multicast (as Navigator uses, in hardware)
would cut `periodic`'s send traffic to one copy per interval instead of one per
neighbor, but not its receive load, since every node still receives and
processes every status. It would need a UDP path beside the HTTP API and a
network that carries multicast, and is not implemented. The simulator charges
no CPU for sending, so it would not change simulated delays or node load.

The peer-to-peer designs (all but centralized) run a worker and a scheduler
on every node, with neighborhoods from a ring with seeded shortcuts, a
full mesh, or [cells](#cells). A node's neighbors are the nodes it sends to
and forwards to. Its gossip or periodic records cover whoever it hears about:
with gossip, the whole cluster (or cell) even on a ring, which only changes
the path news takes; with periodic, only its neighbors. In the experiment
runner the flat designs use a full mesh by default, except Beehive, which
uses a small world (a ring of `beehive_k` neighbors with a share `rewire` of
the edges moved to random nodes). In all of them:

- Workers own their GPUs. A reservation is granted or rejected atomically
  at the worker, so stale views can cause rejections but never overbooking.
  A rejection carries the worker's current status, which corrects a
  scheduler's standing view at once.
- With periodic, records older than the staleness limit count as unknown.
  Gossip records are replaced by newer ones and dropped with their node.
- An unplaceable job is forwarded to another scheduler, and waiting jobs
  retry on an interval. Beehive chooses a neighbor; other designs follow
  the ring.
- Placement is first fit, either strict FIFO or with backfill. Beehive uses
  its own local-first reservation strategy.

Centralized, gossip, periodic, and sampling can instead select Sia-style
placement with `"placement": {"kind": "sia"}` in the cluster config.
It jointly chooses placements for waiting jobs using their known runtimes on
each GPU type and a normalized utility inspired by Sia. Jobs keep their fixed
GPU count and stay within one GPU group; there is no training goodput model,
resizing, or migration. The optimizer uses the current capacity view, so
workers still reject reservations based on stale information. Its integer
solver has no search limit, so it gets slow on large clusters, and it falls
back to first-fit backfill if no valid solution is available. A cluster
config's default remains first fit;
`{"backfill": true}` continues to select first-fit backfill.
`{"kind": "fastest"}` backfills too, but gives each job the GPU group in view
that runs it fastest, without waiting for a faster one to free up.
`{"kind": "random"}` is adapted from OpenTela's default request routing: it
backfills too, and picks a node uniformly at random among those in view with
room for the job, ignoring GPU speed and how much is free. OpenTela itself picks
among the nodes serving the requested model and queues requests there.

Every design tolerates lost messages and crashed nodes:

- Requests between nodes (reserve, start, job handoffs, completions) are
  resent until acknowledged, and given up on after a few tries. Beehive's
  neighbor reservation probes are sent once and bounded by a timeout;
  unselected or unanswered grants are released or expire by lease.
- Workers send heartbeats for running jobs. A scheduler that stops hearing
  them, or sees the worker come back with a higher incarnation, reruns the
  job elsewhere.
- Jobs run at least once: a wrong guess that something was lost can run a
  job twice, and the first run to finish counts. Jobs held by a crashed
  scheduler are lost (reported, not yet retried).

## Membership

Membership decides which nodes are in the cluster. Every design can run it
statically or dynamically:

| Membership | Designs | How it works |
| --- | --- | --- |
| `static` (default) | all | A fixed node list and layout. Job heartbeats detect crashed workers. |
| `swim` | peer-to-peer | SWIM failure detection: random probes, indirect probes through other members, suspicion that a live node can refute, and updates piggybacked on probes. Nodes join through introducers and can leave gracefully. |
| `registry` | centralized | Workers register with the coordinator and renew a lease; a lapsed lease marks the worker dead. |

With static membership, the centralized coordinator asks a worker it has never
heard from to report its status, once a second until it does. Otherwise a lost
first report would leave that worker idle for the whole run.

Dynamic membership replaces job heartbeats. When a node dies or leaves,
schedulers interrupt the jobs running there and give up on requests to it
at once. Neighborhoods follow the live members:

- With SWIM, the ring is ordered by a hash of each node id.
- Each node also gets one rendezvous-hashed shortcut.
- A join or a death moves only the links near that node.
- Ring forwarding closes around dead nodes, so a node that stays down no
  longer blocks jobs that must pass it.

Records of departed and dead nodes are forgotten after a while:

- SWIM forgets a departed node once the rumors about it have died out:
  twice `retransmit_mult * ceil(log2(n + 1))` periods, about 9 s for 6
  nodes.
- SWIM keeps a dead node for `dead_ttl` seconds (default 300, and never
  less than the rumor lifetime). Until then it keeps probing it now and
  then, which is how the two sides of a healed partition find each other.
  **Set `dead_ttl` longer than any partition the cluster must survive.**
  If both sides forget each other before the network heals, they stay two
  (or more) separate clusters, each scheduling on its own nodes.
- The registry forgets a departed worker at once and a dead one after
  `dead_ttl` (the `centralized` section's `dead_ttl`). It needs no
  rumor bound, since only the coordinator holds a view.

Membership is a component (`MembershipRole`), and the neighborhood rule
is a policy (`TopologyPolicy`), so another protocol, for example a
consensus-based one, can be swapped in without touching the rest.

## Cells

By default every node holds the whole member list: a static layout names
every node, and SWIM keeps a record of each one. `"topology": "cells"`
removes that, so what a node holds stays the same size as the cluster grows.

- **Cells.** A node's cell is a hash of its id modulo `cells`, which any node
  can compute for any other without a list. Cells come out uneven.
- **Inside a cell** everyone is a neighbor by default, as on a full mesh.
  `"cell_topology": "ring"` makes the cell a ring with shortcuts instead
  (`inner_radius` nodes either side, default 1, in hashed order). Either way
  each cell runs its own SWIM (or, with static membership, is a fixed group),
  a node's member list is its whole cell, and gossip, periodic, sampling and
  Beehive run among its neighbors there as they do on a whole cluster.
- **Between cells.** Cells are linked in a small world: a ring of `radius`
  cells either side, plus one hashed shortcut each. The graph is computed
  from the cell count alone. A node keeps up to `contacts` links (default 5)
  into each cell its own cell links to. Links are not members and carry no
  status: they are only used to forward jobs.
- **Leaving a cell.** A job that fits nowhere is passed around its cell for
  `cell_hops` hops, then sent to a random contact in a linked cell it has not
  visited, and so on until no unvisited cell is linked; then the lap ends and
  waiting jobs retry. The default is 0 for gossip and periodic, whose nodes
  already see their whole cell, so a second node would add nothing, and 2 for
  sampling and Beehive, which only sampled it. `null` walks the whole cell.
  With a ring inside, no node sees its whole cell, so the default for gossip
  and periodic is 1. Setting 0 there often schedules faster when there are
  many cells, but in a single cell a job could then never move past the
  neighbors of the node holding it.

Unless a config names them, a flat cluster's introducers are its first three
workers, and with cells each cell uses its own first three.

With SWIM, cells also handle churn:

- **Joining.** A joiner joins through its own cell's nodes if the config has
  any. It also uses the `introducers`, a short list of entry points. An
  introducer in another cell answers with nodes of the joiner's cell, taken
  from a directory it keeps (a few initial workers of every cell, plus every
  joiner it has seen). If it knows none, the joiner is the first node of its
  cell.
- **Contacts.** Each node probes one contact every `link_probe_every` ticks.
  One miss hides a contact from forwarding and two drop it. A cell with fewer
  than `contacts` links is asked about, a different source each time (a live
  contact there, an entry point, a cell-mate), backing off up to a minute.
  New contacts are probed before they count. So a node's links recover when
  contacts die, and a cell formed later by joiners becomes reachable.
- **Static cells** are a fixed layout: contacts are never replaced and
  joiners are not allowed.

```json
"periodic": {
  "topology": "cells", "cells": 12, "contacts": 5, "cell_hops": 0,
  "interval": 0.5, "max_staleness": 3.0, "retry_interval": 0.25,
  "membership": {"kind": "swim", "introducers": ["w1", "w2", "w3"]}
}
```

`radius` is the cell graph's ring (`inner_radius` is the one inside a cell).
The SWIM options `directory_size`,
`redirect_size`, `link_probe_every`, `link_misses`, `contact_retry` and
`contact_retry_max` tune the above; see `tensorsched/src/clusters/config.rs`.
[deploy/cluster-cells.json](deploy/cluster-cells.json) is a working example.

**What it holds and what it costs.** The experiment runner reports each
node's records about other nodes at the end of a run (membership records,
links, the worker statuses that gossip and periodic keep, and the SWIM join
directory). In the
simulator, with static membership, cells of about 8 nodes, 5 contacts, a full
mesh and load 0.9 (5 seeds, 120 s of arrivals):

| Nodes | gossip | cells-gossip | sampling | cells-sampling |
| --- | --- | --- | --- | --- |
| 24 | 47 | 26 | 24 | 18 |
| 96 | 191 | 34 | 96 | 26 |
| 384 | 767 | 34 | 384 | 26 |

Gossip keeps a member record and a status per node. Sampling keeps no worker
status; its records are the list of nodes it can sample from. At 384 nodes
`cells-gossip` sent 103 MB against 3.1 GB for `gossip` and waited less (mean
delay 0.06 s against 0.12 s), but completion took twice as long (6.3 s
against 3.1 s): with `fastest` placement, a node that sees only 8 others
finds a fast GPU less often. See [experiments/README.md](experiments/README.md#cell-designs-no-node-holds-the-whole-cluster)
to rerun these and to compare larger cells.

**Limits.**
- The join directory holds up to `directory_size` nodes per cell it has heard
  of, so an entry point's state grows with the number of cells (it is counted
  in the state metric, but is not constant). Computing `cell_links` also scans
  every cell, a cost of O(cells²) per cell, cached and independent of nodes per
  cell.
- Hashed cells are uneven, and a cell smaller than `contacts` is always
  short of links and asks about it once a minute.
- The directory is a best-effort hint: it forgets nodes only when a requester
  reports them dead, and it holds a few entries per cell, not every node.
- The entry points are a short list every node may be told: a small global
  set, like introducers elsewhere.
- A job's walk across cells does not backtrack, so a lap can end before every
  cell is tried; retries start new laps.
- Jobs held by a crashed scheduler are still lost, as everywhere.
- Over HTTP, a node needs the addresses of its cell and links (static) or its
  introducers, entry points and initial links (SWIM). A node that sends it
  something from another cell gives its own address in the request, and the
  receiver keeps up to 256 of those to reply to.

## Layout

| Path | Contents |
| --- | --- |
| `tensorsched/` | The Rust crate: every design as message-driven nodes, the deterministic simulator, and the HTTP node. See [tensorsched/README.md](tensorsched/README.md) for the module map |
| `tensorsched/src/bin/` | `tensor-sweep` (run seeded experiments), `tensor-node` (one node as an HTTP service, what the Docker image runs) and `tensor-tools` (scenarios and workloads for the deployment scripts) |
| `experiments/` | Python reporting on top of `tensor-sweep`: summaries, charts and the HTML report |
| `deploy/` | Docker image, one cluster config and Compose file for every design, an end-to-end demo, and Terraform for AWS |

The core has no I/O. A node takes one event at a time (`Node::handle(event,
now)`) and returns actions (send, set timer, execute, observe) for a
runtime to carry out. A test enforces that only the runtimes touch I/O,
clocks or global randomness.

## Setup

**Prerequisites**

- Git
- Rust (stable, with `cargo`), which builds and tests everything that runs
  simulations or nodes
- Python 3.11 or newer, for the reporting and deployment scripts
- Docker with Compose, only to [deploy](#deploy) a cluster

Run every command from the repository root.

1. Get the code:

   ```sh
   git clone https://github.com/ShadowAsura/TORCH.git
   cd TORCH
   ```

2. Compile the Rust crate:

   ```sh
   cargo build --release --manifest-path tensorsched/Cargo.toml
   ```

3. Create a Python environment and install the dependencies (`httpx`, and
   `pytest` for the tests). The later `python` commands assume it is active.

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

4. Run the tests:

   ```sh
   cargo test --release --manifest-path tensorsched/Cargo.toml
   python -m pytest -q
   ```

5. Check the build with a small example that needs no data:

   ```sh
   cargo run --release --manifest-path tensorsched/Cargo.toml --example simulate
   ```

6. Prepare the workload, needed for experiments and the deployment demo.
   Download `trace.jsonl` (7 GB) from the
   [Swiss AI serving trace](https://huggingface.co/datasets/eth-easl/swissai-serving-trace),
   which is not part of this repository, then convert it:

   ```sh
   python -m experiments.prepare_trace trace.jsonl trace.tsv
   ```

7. Run an experiment, which writes its report to `results/baseline/index.html`:

   ```sh
   python -m experiments.sweep --out results/baseline --trace trace.tsv --load 0.9
   ```

## Generating the report data

`experiments/report_data.py` generates all of the simulation data for our
report in one run, after steps 2 and 6 above:

```sh
python -m experiments.report_data results/report --trace trace.tsv
```

It tunes every design, scores the best configurations on new seeds, and runs
the overload, churn, large-cluster and ring comparisons. The results are CSV
files in `results/report/`.

- The full run is large and uses every core. `--parallel` limits how many
  configurations run at once.
- On Linux, a new run waits until 15 GB of memory is available.
- It saves each finished configuration, so running the same command again
  continues where it stopped.
- `python -m experiments.report_data results/report --collect` joins the
  results finished so far.
- `--nodes`, `--large-nodes`, `--loads`, `--large-loads`, `--score-seeds` and
  `--large-seeds` make the run smaller.

See [experiments/README.md](experiments/README.md#report_datapy) for details.

## Simulate

`tensorsched/examples/simulate.rs` (step 5 of [Setup](#setup)) builds a six-node
gossip cluster and runs a few hand-made jobs:

```rust
let nodes = clusters::gossip(&specs, layout, &options, Default::default())?;
let mut sim = Simulator::new(nodes, 0.02, 0, None);
sim.submit(Arc::new(job), at, node); // for each job
let result = sim.run(Some(10_000.0), true);
```

`result` also holds every observed metric with its time and node, every
execution (worker, GPUs, start and end), and message counts and encoded
bytes by message type. Runs are deterministic for a given seed.

For experiments, `tensor-sweep` runs every design on paired seeded workloads
and writes `rows.json` and `rows.csv`; `python -m experiments.sweep` wraps it
and adds the summary, charts and HTML report. See
[experiments/README.md](experiments/README.md).

`Simulator` can also inject faults, described by a scenario
(`tensor::scenarios`, usually loaded from a JSON file):

```json
{
  "crashes": [{"node": "a100-1", "at": 5, "restart_at": 30}],
  "random_crashes": {"count": 2, "downtime": 5},
  "partitions": [{"nodes": ["t4-1", "l40s-1"], "at": 10, "heal_at": 40}],
  "losses": [{"probability": 0.05}, {"end": 3, "kinds": ["StatusPush"]}]
}
```

- A crash takes a whole node down, optionally restarting it with empty
  state.
- Random crashes are picked per seed (`Scenario::resolve`).
- A partition cuts nodes off from the rest (they still reach each other),
  optionally healing later.
- A loss drops messages by time window, type, sender or receiver,
  optionally at random.
- A join (`{"node", "at", "gpus"}`) starts a new node, and a leave
  (`{"node", "at"}`) asks a node to leave gracefully. Both need dynamic
  membership, and `Simulator::apply` needs a builder for joining nodes (for
  example from `clusters::peer_node`).

`sim.apply(&scenario, build, grace)` injects a resolved scenario;
`sim.crash(..)`, `sim.add_node(..)`, `sim.leave(..)` and the `losses` and
`partitions` fields do the same piece by piece. Times are workload seconds,
so the Docker demo runs the same files (examples in `deploy/scenarios/`).

For dynamic membership, pass `Layout::Dynamic(clusters::swim(SwimSetup::new(..))?)`
instead of fixed neighborhoods; `tensorsched/tests/cluster_membership.rs` has
worked examples.

## Deploy

`deploy/` has one cluster config and one Compose file for every design;
`TENSOR_DESIGN` picks the design. Every node is its own container, built
from one image. Published ports bind to 127.0.0.1 only. The HTTP API uses a
shared bearer token: generate one in `TENSOR_AUTH_TOKEN` before starting the
cluster; the same environment variable lets the demo authenticate. If the token contains shell-special characters such as `$`, quote it when exporting it.

```sh
export TENSOR_DESIGN=gossip
export TENSOR_AUTH_TOKEN=$(openssl rand -hex 32)
docker compose -f deploy/compose.yaml up --build -d
python -m deploy.demo --cluster deploy/cluster.json --design $TENSOR_DESIGN --trace trace.tsv
docker compose -f deploy/compose.yaml down
```

The demo needs the prepared serving trace
([experiments/README.md](experiments/README.md#the-workload)). It submits a
seeded workload from it, waits for every job to complete,
checks that every GPU is released and no message failed, and prints
per-job placements and the traffic. Set `TENSOR_DESIGN` to `periodic`,
`sampling` or `beehive` instead, or for `centralized` also set
`COMPOSE_PROFILES=centralized` so the coordinator starts. Every design
runs on the same six workers, one per GPU type (T4, A10G, L40S, A100, H100,
B200), each declaring 8 GPUs.

`TENSOR_MEMBERSHIP` picks membership: `static` (the default), `swim` for
the peer-to-peer designs, or `registry` for centralized. Pass the same
value to the demo with `--membership`. With dynamic membership a seventh
node, `a100-2`, can join; it is in the `joiners` profile, so it starts
only when a scenario joins it:

```sh
export TENSOR_DESIGN=gossip TENSOR_MEMBERSHIP=swim
docker compose -f deploy/compose.yaml up --build -d
python -m deploy.demo --cluster deploy/cluster.json --design gossip --membership swim \
    --trace trace.tsv --scenario deploy/scenarios/join-leave.json
docker compose -f deploy/compose.yaml --profile joiners down
```

To inject faults during the demo, give it a scenario file (see Simulate
above); random crashes are picked with `--seed`:

```sh
python -m deploy.demo --cluster deploy/cluster.json --design $TENSOR_DESIGN \
    --trace trace.tsv --duration 40 --scenario deploy/scenarios/everything.json
```

- **Crashes** kill the node's container (`docker compose kill`); restarts
  start it again with empty state.
- **Partitions** disconnect the containers from the cluster network (a group
  gets a network of its own), so the nodes keep running, and keep running
  their jobs, but cannot reach anyone else. The demo cannot reach them
  either, so in the demo every partition must heal.
- **Joins** start the joiner's container; **leaves** call `POST /leave`.
- **Losses** are injected in each node's runtime (`PUT /faults`), with the
  same rules as in the simulator. Packet-level tools such as `tc netem`
  would not do: TCP resends lost packets, so messages arrive late rather
  than not at all, and the network cannot tell message types apart.

Jobs go only to nodes the scenario never crashes, cuts off, adds or removes. The demo
reports interrupted runs, abandoned requests, injected drops, failed sends,
and the jobs lost with crashed nodes' schedulers, and still fails if any
other job does not complete. Nodes talk over a fresh connection per
message: a pooled keep-alive connection outlives a restarted peer or a
healed partition, and requests on it fail or hang.

Each node serves `GET /health`, `POST /messages` (node-to-node),
`POST /jobs`, `GET /jobs` (jobs its scheduler holds), `GET /status`,
`GET /observations`, `GET /metrics` (including its membership view) and
`POST /leave` (leave gracefully; stopping the process does the same), and with `--allow-fault-injection`
(set in compose.yaml for the demo) `PUT /faults`. Every endpoint except
`GET /health` requires `Authorization: Bearer $TENSOR_AUTH_TOKEN`; node-to-node
`/messages` requests carry the same token. If
`TENSOR_ADMIN_TOKEN` is also set, `/messages`, `/leave` and `/faults` require it
instead, and nodes use it with each other. Tokens are compared in constant
time, are read from the environment rather than cluster files, and are never
written to metrics or observations. `tensor-node` itself speaks plain HTTP, so
use it inside a trusted network or behind TLS; the [AWS deployment](deploy/aws/README.md#security)
puts HTTPS in front of every node.

To run a node outside Docker:

```sh
export TENSOR_AUTH_TOKEN=$(openssl rand -hex 32)
cargo run --release --manifest-path tensorsched/Cargo.toml --bin tensor-node -- \
    --cluster deploy/cluster.json --design gossip --node t4-1 --port 8000
```

`tensor-node` refuses to serve without a token unless given the explicit
`--allow-insecure-no-auth` escape hatch for local tests.

This is also what the Docker image runs (see
[tensorsched/README.md](tensorsched/README.md)).

To run the peer-to-peer designs in [cells](#cells), point `TENSOR_CLUSTER` at
[deploy/cluster-cells.json](deploy/cluster-cells.json) (and pass the same
file to the demo with `--cluster`). It has the same nodes, so every scenario
file works. A node's HTTP address map only has to list the nodes it talks to
(see the limits under Cells); the Compose setup lists them all.

## Beehive

`beehive` is a peer-to-peer adaptation of the paper. A node first tries its
own worker, then requests temporary reservations from up to `probe_count`
neighbors. It starts one grant and releases the others; leases recover
reservations when messages are lost. Unplaced jobs wait `route_wait`
before routing to a random live unvisited neighbor, up to `max_hops` per
lap, then retry locally. In cells, the random walk runs for `cell_hops` hops
and then goes on to other cells. Each node handles one placement attempt at a time,
so a slow probe can delay other queued jobs at that node. The seeded ring-with-shortcuts topology and SWIM
membership are TENSOR's existing approximations of the paper's overlay.

Select it with `"design": "beehive"`; the section in
[deploy/cluster.json](deploy/cluster.json) shows its settings. Defaults are
two neighbors, a one-second probe timeout, 5 ms route wait, 20 hops, and
0.25 s retry. The experiment runner includes it in design comparisons under its own placement
label; strict FIFO and backfill settings do not apply to it.
Job priorities, preemption, and the paper's CMS and dispatcher are not
implemented, and the next hop is a random unvisited neighbor. SWIM stands in
for the CMS, which also resubmits tasks: here a job lost with its node stays
lost. In the experiment runner, flat Beehive's overlay is the small world set
by `beehive_k` (default 20) and `rewire` (default 0.1). Fault recovery retains TENSOR's at-least-once semantics.
