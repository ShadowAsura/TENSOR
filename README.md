# TORCH

TORCH studies decentralized scheduling of GPU jobs on heterogeneous
clusters, and what different amounts of consistency cost. Every scheduling
design is written once, as message-driven state machines in the
`torchsched` package. The same nodes run in a deterministic simulator for
experiments and as one HTTP process per node for deployments.

All compute is simulated: jobs run for their given runtime, so nothing
needs physical GPUs.

## Designs

| Design | How schedulers learn about free capacity |
| --- | --- |
| `centralized` | Workers report to one coordinator, which schedules every job from a complete view. |
| `gossip` | Every interval, each node sends its own status plus every fresh record it knows to one random neighbor. Nodes keep records only about their neighbors. On a full mesh this is "global gossip", OpenTela-style. |
| `periodic` | Every interval, each node sends only its own status to every neighbor (Navigator-style bounded staleness). |
| `beehive` | Try local GPUs, then reserve on sampled neighbors and route jobs through the neighborhood. |
| `sampling` | No standing view. For each placement round, a scheduler probes `sample_size - 1` random neighbors (Sparrow-style). |

The peer-to-peer designs (all but centralized) run a worker and a scheduler
on every node, with neighborhoods from a ring with seeded shortcuts or a
full mesh. In all of them:

- Workers own their GPUs. A reservation is granted or rejected atomically
  at the worker, so stale views can cause rejections but never overbooking.
  A rejection carries the worker's current status, which corrects a
  scheduler's standing view at once.
- For designs with standing views, records older than the staleness limit
  count as unknown.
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
workers still reject reservations based on stale information. It uses an
integer solver with a 10,000-node search limit and falls back to first-fit
backfill if no valid solution is available. The default remains first fit;
`{"backfill": true}` continues to select first-fit backfill.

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
| `static` (default) | all | A fixed node list and layout, as in the legacy code. Job heartbeats detect crashed workers. |
| `swim` | peer-to-peer | SWIM failure detection: random probes, indirect probes through other members, suspicion that a live node can refute, and updates piggybacked on probes. Nodes join through introducers and can leave gracefully. |
| `registry` | centralized | Workers register with the coordinator and renew a lease; a lapsed lease marks the worker dead. |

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

## Layout

| Path | Contents |
| --- | --- |
| `torchsched/types/` | Models (`NodeSpec`, `GpuGroup`, `Job`, `Status`), messages, events, actions, metrics |
| `torchsched/interfaces/` | Component roles and policy protocols |
| `torchsched/node.py` | `Node`: routes events to its worker, membership, dissemination and scheduler components |
| `torchsched/worker.py`, `scheduler.py` | Two-phase reserve and start at workers; queued placement rounds at schedulers |
| `torchsched/dissemination/` | `centralized`, `gossip`, `periodic`, `sampling` |
| `torchsched/placement/`, `forwarding/`, `topology.py` | First fit, ring forwarding, neighborhood layouts and policies |
| `torchsched/membership/` | Static, SWIM, and the centralized registry |
| `torchsched/clusters.py` | Builds every node of a design, in code or from a JSON config |
| `torchsched/runtime/` | `sim.py` (deterministic simulator) and `http.py` (FastAPI + httpx) |
| `experiments/` | Paired comparisons with recorded legacy results, and performance history |
| `deploy/` | Docker image, one cluster config and Compose file for every design, and an end-to-end demo |

The core has no I/O. A node takes one event at a time (`Node.handle(event,
now)`) and returns actions (send, set timer, execute, observe) for a
runtime to carry out. A test enforces that only runtimes import I/O
libraries.

## Setup

Python 3.11 or newer:

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

## Simulate

```python
from torchsched import clusters, topology
from torchsched.forwarding.ring import RingForwarding
from torchsched.placement.first_fit import FirstFit
from torchsched.runtime.sim import Simulator
from torchsched.types.metrics import JobCompleted
from torchsched.types.models import GpuGroup, NodeSpec
from torchsched.workloads import poisson_workload

specs = [NodeSpec(f"l40-{i}", [GpuGroup("L40", 2, 48)]) for i in range(1, 4)] + [
    NodeSpec(f"a100-{i}", [GpuGroup("A100", 2, 80)]) for i in range(1, 4)
]
ids = [spec.node_id for spec in specs]
nodes = clusters.gossip(
    specs,
    neighborhoods=topology.ring_with_shortcuts(ids, radius=1, seed=0),
    placement=FirstFit(backfill=True),
    forwarding=RingForwarding(ids),
    interval=0.5,
    max_staleness=3.0,
    retry_interval=0.25,
)
sim = Simulator(nodes, latency=0.02)
for i, submission in enumerate(poisson_workload(seed=0, count=50, arrival_rate=3.0)):
    sim.submit(submission.job, at=submission.at, node_id=ids[i % len(ids)])
result = sim.run(until=10_000, until_jobs_done=True)

done = sum(isinstance(o.metric, JobCompleted) for o in result.observations)
print(f"{done} jobs done by t={result.end_time:.1f} s, {sum(result.messages.values())} messages")
```

`result` also holds every observed metric with its time and node, every
execution (worker, GPUs, start and end), and message counts and encoded
bytes by message type. Runs are deterministic for a given seed.

`Simulator` can also inject faults, described by a scenario
(`torchsched.scenarios`, usually loaded from a JSON file):

```json
{
  "crashes": [{"node": "a100-1", "at": 5, "restart_at": 30}],
  "random_crashes": {"count": 2, "downtime": 5},
  "partitions": [{"nodes": ["l40-1", "l40-2"], "at": 10, "heal_at": 40}],
  "losses": [{"probability": 0.05}, {"end": 3, "kinds": ["StatusPush"]}]
}
```

- A crash takes a whole node down, optionally restarting it with empty
  state.
- Random crashes are picked per seed (`scenario.resolve(seed, ...)`).
- A partition cuts nodes off from the rest (they still reach each other),
  optionally healing later.
- A loss drops messages by time window, type, sender or receiver,
  optionally at random.
- A join (`{"node", "at", "gpus"}`) starts a new node, and a leave
  (`{"node", "at"}`) asks a node to leave gracefully. Both need dynamic
  membership, and `sim.apply(scenario, build=...)` needs a builder for
  joining nodes (for example `clusters.peer_node(...)`).

`sim.apply(scenario)` injects a resolved scenario; `sim.crash(...)`,
`sim.add_node(...)`, `sim.leave(...)` and
`Simulator(losses=..., partitions=...)` do the same piece by piece. Times
are workload seconds, so the Docker demo runs the same files (examples in
`deploy/scenarios/`).

To compare a design with the legacy simulator's results on the same 100
workloads, or to measure what faults cost it, see
[experiments/README.md](experiments/README.md):

```sh
python -m experiments.compare_with_legacy --design periodic --seeds 100
python -m experiments.faults --design gossip --scenario experiments/scenarios/two-crashes-5s.json
python -m experiments.faults --design gossip --membership swim \
    --scenario experiments/scenarios/two-crashes-permanent.json
```

In code, pass a membership factory instead of fixed neighborhoods:

```python
from torchsched.topology import StableRing

nodes = clusters.gossip(
    specs,
    membership=clusters.swim(topology=StableRing(radius=1, seed=0), introducers=ids[:3], seeds=ids),
    placement=FirstFit(backfill=True),
    forwarding=RingForwarding(seed=0),
    interval=0.5,
    max_staleness=3.0,
    retry_interval=0.25,
)
```

## Deploy

`deploy/` has one cluster config and one Compose file for every design;
`TORCH_DESIGN` picks the design. Every node is its own container, built
from one image. Published ports bind to 127.0.0.1 only, because the HTTP API
has no authentication.

```sh
export TORCH_DESIGN=gossip
docker compose -f deploy/compose.yaml up --build -d
python -m deploy.demo --cluster deploy/cluster.json --design $TORCH_DESIGN
docker compose -f deploy/compose.yaml down
```

The demo submits a seeded workload, waits for every job to complete,
checks that every GPU is released and no message failed, and prints
per-job placements and the traffic. Set `TORCH_DESIGN` to `periodic` or
`sampling` instead, or for `centralized` also set
`COMPOSE_PROFILES=centralized` so the coordinator starts. Every design
runs on the same four workers.

`TORCH_MEMBERSHIP` picks membership: `static` (the default), `swim` for
the peer-to-peer designs, or `registry` for centralized. Pass the same
value to the demo with `--membership`. With dynamic membership a fifth
node, `a100-2`, can join; it is in the `joiners` profile, so it starts
only when a scenario joins it:

```sh
export TORCH_DESIGN=gossip TORCH_MEMBERSHIP=swim
docker compose -f deploy/compose.yaml up --build -d
python -m deploy.demo --cluster deploy/cluster.json --design gossip --membership swim \
    --scenario deploy/scenarios/join-leave.json
docker compose -f deploy/compose.yaml --profile joiners down
```

To inject faults during the demo, give it a scenario file (see Simulate
above); random crashes are picked with `--seed`:

```sh
python -m deploy.demo --cluster deploy/cluster.json --design $TORCH_DESIGN \
    --scenario deploy/scenarios/everything.json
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
(set in compose.yaml for the demo) `PUT /faults`. To run a node outside
Docker:

```sh
python -m torchsched.runtime.http --cluster deploy/cluster.json --design gossip --node l40-1 --port 8000
```

## Status

An experimental HTTP bootstrap can assign nodes to local SWIM groups. Start
the chosen introducer with `--membership swim --assignment-db PATH
--local-cluster-size N --assignment-url INTRODUCER_URL`, and the other nodes
with `--membership swim --assignment-url INTRODUCER_URL`. The SQLite file
must persist across introducer restarts. Nodes need their own advertised
address in the config; local peer addresses are learned from the introducer.
`GET /metrics` includes the assigned `cluster_id`. The assignment endpoint
shares the node HTTP API's lack of authentication.

Nodes need not be listed in the shared cluster config. Supply a JSON worker
description with `--node-spec PATH` (the same `id` and `gpus` fields used in
`workers`) and its reachable HTTP base URL with `--advertise-address URL`.
Graceful departures release their assignment after the leave grace period;
the node retries if the introducer is unavailable. If the process is killed
before the release succeeds, its slot stays reserved until it rejoins and
leaves gracefully. A restarted node keeps its assignment unless it previously
left. Assignment fencing uses node incarnations derived from boot time, so
restarts of the same node ID require a strictly later system clock.

Each local group elects the smallest live node ID as its gateway. Gateways
register expiring bootstrap records with the introducer and run a separate
SWIM overlay. Membership views can disagree during failures or partitions,
so a group can temporarily have multiple gateways. Each gateway shares a
few remote bootstrap contacts locally; a replacement can use those contacts
if the introducer is temporarily unavailable. `GET /metrics` reports gateway
status and its cluster-level view. The introducer remains a single point of
failure for new assignments and fresh bootstrap records.

When local forwarding is exhausted, the scheduler asks its local gateway to
transfer the job to another cluster. The originating scheduler retains the
job until the destination scheduler acknowledges ownership. Gateway relays
retry on lost messages and cycle through known remote clusters; if none is
available, the job waits and retries. `--max-cluster-visits` bounds the
number of distinct clusters in one attempt, including the starting cluster
(default 8). Set the same limit on all nodes. After an unsuccessful attempt,
a later retry may revisit clusters. As with other handoffs, a lost response
or failed node can cause duplicate executions. Independent scheduler copies
may each report completion, so clients must deduplicate by job ID.

The simulator does not yet bootstrap groups or maintain the gateway directory,
so hierarchical comparisons currently require the HTTP runtime.

See [ROADMAP.md](ROADMAP.md) for what is done and what is next.

The earlier SimPy simulator (`simulator.py`, `distributed.py`,
`experiment.py`) and HTTP prototype (`torch_net/`) were replaced by
`torchsched` and removed after commit `0abb0e6`. Their results are recorded
in `experiments/data/` and `tests/data/`, and new code is checked against
them.

## Beehive

`beehive` is a peer-to-peer adaptation of the paper. A node first tries its
own worker, then requests temporary reservations from up to `probe_count`
neighbors. It starts one grant and releases the others; leases recover
reservations when messages are lost. Unplaced jobs wait `route_wait`
before routing to a random live unvisited neighbor, up to `max_hops` per
lap, then retry locally. Each node handles one placement attempt at a time,
so a slow probe can delay other queued jobs at that node. The seeded ring-with-shortcuts topology and SWIM
membership are TORCH's existing approximations of the paper's overlay.

Select it with `"design": "beehive"`; the section in
[deploy/cluster.json](deploy/cluster.json) shows its settings. Defaults are
two neighbors, a one-second probe timeout, 5 ms route wait, 20 hops, and
0.25 s retry. The experiment runner includes it in design comparisons under its own placement
label; strict FIFO and backfill settings do not apply to it.
Job priorities, preemption, and the paper's CMS and dispatcher are not
implemented. Fault recovery retains TORCH's at-least-once semantics.
