# Experiments

Python here is only the reporting layer (standard library only: no numpy or
matplotlib). The simulations run in the Rust `tensor-sweep` binary.

| File | Role |
| --- | --- |
| `sweep.py` | driver: runs `tensor-sweep`, then writes the report |
| `report_data.py` | generates the simulation data for our report |
| `prepare_trace.py` | converts the serving trace to the file `tensor-sweep` reads |
| `stats.py` | confidence intervals, per-case summaries, column and metric tables |
| `paired.py` | paired differences between designs, or between two runs |
| `charts.py` | dependency-free SVG charts |
| `compare_cloud.py` | cluster runs against `tensor-sweep` simulations |

## Building and finding the binary

```sh
cargo build --release --manifest-path tensorsched/Cargo.toml
```

The driver looks for `tensor-sweep` in `$TENSOR_BIN_DIR`, then
`tensorsched/target/release/`, then on `PATH`, and tells you to run the build
command above if it finds none. Everything the report needs about the cases
(labels, swept values, which designs a sweep applied to) comes from the rows
the binary writes; the driver deletes its temporary `rows.json` afterwards.

## `sweep.py`

Runs every scheduling design on the same seeded workloads and writes a
self-contained experiment report. Options are those of `tensor-sweep --help`
and are passed to it unchanged; options you leave out keep its defaults.

Every run needs `--trace FILE`, the prepared serving trace, and `--load`, the
offered load. [The workload](#the-workload) says how to get the trace and what
the jobs are. The examples below call it `trace.tsv`.

```sh
python -m experiments.sweep --out results/baseline --trace trace.tsv --load 0.9
python -m experiments.sweep --out results/sweeps --trace trace.tsv --load 0.9 --seeds 100 \
    --sweep max-staleness=0.5,1,3 --sweep interval=0.25,0.5,1 \
    --sweep sample-size=2,3,4 --sweep radius=1,2,3
```

The default compares centralized, gossip, periodic, sampling and Beehive. The
first four use `fastest` placement (backfill, taking the group with room that
runs the job fastest); Beehive uses its own local-first scheduling strategy.
Each runs on static and dynamic membership.

**Who sees whom.** Flat designs use a full mesh: gossip and periodic keep every
node's status, and sampling probes any node. `--flat-topology ring` (with
`--radius`) limits whom they send to instead, which for periodic and sampling
also limits what they see. Flat Beehive uses a small world: a ring of
`--beehive-k` neighbors (default 20) with a share `--rewire` (default 0.1) of
the edges moved to random nodes. `--fanout` (3), `--rumor-delay` (0.01 s) and
`--sync-interval` (30 s) set gossip. `--probe-count` (2) is the number of other
nodes Beehive asks for a reservation; sampling's `--sample-size` counts the
sampling node itself, so it asks one node fewer.

Every case uses the
same workload for a given seed: centralized jobs enter through the
coordinator, while peer-to-peer jobs enter round-robin over the workers in a
seeded random order (the Docker demo uses the same order).
`--designs`, `--placement`, `--nodes`, `--load`,
network latency and protocol settings are configurable. Include staleness
values near or below the push interval if the sweep should exercise expired
records; values much larger than the interval mostly measure the baseline.
Independent runs
use every core by default; limit that with `--processes`.

`--placement` selects `strict`, `backfill`, `sia`, `fastest` (default), `random`
(adapted from OpenTela's routing), `both` (strict and backfill) or `all`. Beehive always uses its own policy. Sia's
solver has no search limit and is slow on large clusters. For example:

```sh
python -m experiments.sweep --designs centralized gossip --placement all \
    --trace trace.tsv --load 0.9 --out results/sia
```

### Output

The output directory contains:

| File | Contents |
| --- | --- |
| `results.json` | full configuration, every per-seed row, summaries and traffic by message type |
| `rows.csv` | one row per case and seed |
| `summary.csv` | means and 95% confidence intervals over seeds |
| `paired.csv` | paired differences from the reference design, when there is one |
| `index.html` | report tables with the generated charts |
| `charts/` | dependency-free SVG bar charts for the baseline, traffic composition, and line charts for sweeps |

Metrics are mean scheduling delay (submission until the job first runs on a
worker, not until its scheduler hears that it has), mean job
completion time (submission to first completion), makespan (first
submission to last completion), throughput (completions per makespan
second), GPU utilization (busy GPU-seconds over capacity GPU-seconds during
the makespan), rejected reservations, network messages and encoded traffic
bytes. Percentile columns add p95 delay and completion time. Runs are
deterministic: the same code and arguments produce the same metrics.

### The workload

Jobs are LLM requests, run as short jobs on a mixed cluster. Arrival times,
token counts and model sizes come from the
[Swiss AI serving trace](https://huggingface.co/datasets/eth-easl/swissai-serving-trace)
released with OpenTela. The trace is not part of this repository and its card
gives only "other" as the license. Download `trace.jsonl` (7 GB), then:

```sh
python -m experiments.prepare_trace trace.jsonl trace.tsv
python -m experiments.sweep --trace trace.tsv --nodes 96 \
    --load 0.9 --duration 120 --warmup 24 --out results/trace
```

**Cluster.** `--nodes N` (default 12) 8-GPU nodes:

| Type | VRAM | Share of nodes | Dense FP16/BF16 TFLOPS | Memory GB/s |
| --- | --- | --- | --- | --- |
| T4 | 16 GB | 25% | 65 | 320 |
| A10G | 24 GB | 25% | 70 | 600 |
| L40S | 48 GB | 20% | 362 | 864 |
| A100 | 80 GB | 15% | 312 | 2039 |
| H100 | 80 GB | 10% | 989 | 3350 |
| B200 | 180 GB | 5% | 2250 | 7700 |

**Jobs.** One request is one job holding its GPUs until done. A model of `P`
billion parameters needs `1.2 * 2P` GB (16-bit weights plus a fifth for the
KV cache), split over 1, 2, 4 or 8 GPUs of one node, so the GPU count depends
on the type; a 70B model does not fit on T4s. On one GPU, each prompt token
takes `2P * 1e9 / (TFLOPS * 1e12)` seconds and each output token
`2P / bandwidth` seconds. Each doubling of GPUs multiplies speed by
`--parallel-speedup` (default 1.8).

**Arrivals.** `--trace-arrivals` picks one of two:

* `poisson` (default, the main experiments): Poisson arrivals, each a request
  drawn at random from the whole trace, much as OpenTela's evaluation drives
  its system with Poisson arrivals and lengths taken from the trace. A seed
  draws the same requests at every load.
* `full` (final check): every request in order, all timestamps divided by one
  factor so the average offered load is `--load`. Bursts and quiet spells
  stay. Seeds change only placement and protocol randomness, `--duration` does
  not apply, and `--time-limit` counts from the last arrival.

**What is assumed.** Runtimes come from peak datasheet figures (A10G and B200
from third-party listings), one request at a time: no batching, no model
loading, and every node can serve every model that fits. The node shares,
memory overhead and parallel speedup are choices. The trace's recorded
latencies are not used.

**Load.** It is set as if each job landed on its eligible GPUs in proportion
to their numbers, checked for the most constrained set. Real placement gives
slow GPUs fewer jobs, so measured utilization is well below `--load`, and
`--load` may need to exceed 1 for queues to form. Report utilization with it.

Runs of Sia-style placement use known fixed-size job runtimes as a throughput
proxy, not training goodput. Solver wall time does not advance simulator time.

`--membership static|dynamic|both` (default `both`) picks membership.
Static is the legacy fixed ring with shortcuts (or a full mesh) with job
heartbeats. Dynamic is SWIM for the peer-to-peer designs, over a stable
ring (or a full mesh) with ring forwarding in the same hashed order, and
the lease registry for centralized; neither sends job heartbeats. Every
node starts knowing the cluster, so without faults the dynamic rows
measure what membership traffic and the hashed ring layout cost. Each
membership gets its own baseline and sweeps, and the sweep charts draw
one line per design and membership.

Each `--sweep` is one factor at a time: only that parameter changes while
the rest stay at their baseline values. Parameters apply only where they
mean something: interval and staleness to periodic designs, fanout,
rumor-delay and sync-interval to gossip ones, sample size to sampling,
beehive-k and rewire to flat Beehive, probe-count to Beehive, and radius to designs with a ring (flat
ones with `--flat-topology ring`, and between cells). Repeat `--sweep` for
several parameters. Values equal to the baseline are not rerun.

### Target load and warm-up

`--load` is the offered load as a share of the cluster's GPU capacity,
whatever its size, so a `nodes` sweep keeps the same load per node, and
`--sweep load=...` varies it. `--duration` (default 120 s of Poisson arrivals)
sets how long jobs keep coming. See the note on load [above](#the-workload).

The cluster starts empty, so early jobs find free GPUs far too easily.
`--warmup 30` runs them but leaves jobs arriving in the first 30 s out of
delay and completion times (`measured` counts the rest), and measures
utilization and throughput from 30 s to the last arrival, without the
final drain. Rejections, retries, messages, bytes, lost jobs and makespan
still cover the whole run. Without `--warmup` every metric is as before.

```sh
python -m experiments.sweep --out results/load --trace trace.tsv \
    --designs centralized gossip cells-gossip --placement backfill \
    --load 0.9 --warmup 30 --sweep nodes=24,96,384
```

### Overloaded runs

By default a run in which some job never finishes is an error.
`--allow-unfinished` reports it instead, usually with `--time-limit`.
`completed` and `never_started` count the jobs, and `delay_early`,
`delay_middle` and `delay_late` are the mean delay of the jobs arriving in
each third of the measured window (a job that never started counts as having
waited until the end of the run). A design that cannot keep up shows delay
growing from the first third to the last; `max_node_busy` shows whether a
node is the bottleneck. When jobs are unfinished, completion times cover only
the finished ones.

### Over simulated time

`--sample-interval SECONDS` also writes `timeline.csv`, one line per run and
interval of simulated time, as the run goes: a run that is killed keeps what it
had written. Sampling only pauses the simulator, so results are the same with
or without it.

| Column | Meaning |
| --- | --- |
| `time`, `seconds` | end and length of the interval (the last one ends with the run) |
| `arrived_total`, `completed_total`, `lost_total` | jobs so far |
| `waiting` | jobs that arrived, were not lost and have not started yet |
| `gpus_in_use` | GPUs held by running jobs at `time` |
| `started`, `delay` | jobs that first started in the interval, and their mean delay |
| `completed`, `completion_time` | the same for jobs that finished |
| `rejected` | reservations rejected in the interval |
| `messages`, `traffic_bytes` | sent in the interval |
| `max_node_busy`, `mean_node_busy` | share of the interval spent handling messages |

Warm-up does not apply: every job counts. `delay` covers only jobs that
started, so read it with `waiting`, which grows when a design falls behind.

### Percentiles and request length

Delay and completion time also have their spread over a run's requests, for
box plots: `min_*`, `p25_*`, `p50_*`, `p75_*`, `p95_*`, `p99_*` and `max_*`.

`delay_short`, `delay_medium`, `delay_long` and the same for
`completion_time` are means over the shortest half of the requests, the next
40% and the longest tenth. A request's length is its runtime on the fastest
GPU type that can serve it, and the cuts come from all of a seed's requests,
so every design groups them alike.

### Paired differences

A seed gives every case the same jobs. Subtracting one design from another
seed by seed removes the noise of some seeds being harder than others, so
the 95% interval on the difference is much tighter than the two designs'
separate intervals suggest. A difference whose interval excludes zero is
unlikely to be seed noise. The report (and `paired.csv`) compares every
`cells-*` design with its flat design; `--compare-to centralized` compares
every design with one instead. Cases whose workload or cluster differ are
not paired.

To compare two runs, such as ring and full cells (`--cell-topology` is one
per run), give both output directories; each case is paired with the same
design in the second:

```sh
python -m experiments.paired results/ring results/full
```

### Scaling the cluster

`--sweep nodes=24,96,384,1536` resizes the cluster (keeping its mix of GPU
types) for every design. The load stays the same, so the number of jobs grows
with the cluster. `latency` can be swept too.

`--forward-hold SECONDS` makes a node keep a job it cannot place for that
long before forwarding it (`--forward-jitter` varies it). Without it, an
unplaceable job circulates continuously, and nearly all messages are
`ForwardJob` and its ack. The default is 0.1; 0 forwards at once.

### Cell designs: no node holds the whole cluster

`cells-gossip`, `cells-periodic`, `cells-sampling` and `cells-beehive` run
the same design inside cells (`"topology": "cells"`, see `tensorsched/src/clusters/`): the
cluster is split into `round(nodes / cell-size)` cells by hashing node ids,
each cell has its own SWIM (when dynamic), and cells link
in a ring with shortcuts through `--contacts` fixed contacts per linked
cell. A job that fits nowhere in its cell moves on to another cell. They
are opt-in: the default `--designs` leaves them out.

This reruns the [table in the main README](../README.md#cells):

```sh
python -m experiments.sweep --out results/cells --trace trace.tsv --load 0.9 \
    --designs gossip sampling cells-gossip cells-sampling \
    --placement fastest --membership static --seeds 5 \
    --sweep nodes=24,96,384
```

Inside a cell everyone is a neighbor (`--cell-topology full`, the default),
or the cell is a ring with shortcuts (`--cell-topology ring`, with
`--inner-radius`, default 1). One run uses one cell topology, so compare
them with two runs on the same seeds. With a ring, gossip and periodic
default to one hop inside the cell instead of none (see the main README).

`--cell-size` (default 8) and `--contacts` (default 5) set the baseline;
`--sweep cell-size=...`, `--sweep contacts=...` and `--sweep radius=...`
vary them for the cell designs only (as does `--sweep inner-radius=...`, with
a ring inside). Because the cell count follows the
node count, a `nodes` sweep keeps cells the same size as the cluster grows.

Every row reports the records each node holds about others when the run
ends: `mean_node_state` over all nodes and `max_node_state` for the
fullest one. A record is a membership record, a contact, or a peer's worker
status (`Node.state_size`). It counts what the code holds, so a static
member list counts in full, and a design that keeps no global state shows a
number that does not grow with `nodes`.

### Node service time

Every node has a single-server queue, so that a centralized coordinator does
not look free at any scale. A message from another node or a submitted job
takes `--service-event` seconds (default 0.0003), plus `--service-status`
(default 0.000005) for each `Status` record it carries. Set both to 0 to make
nodes instantaneous. A node's timers and messages to itself stay in process,
as in the HTTP runtime, so they cost nothing, but they still wait in the
queue. Messages a node sends leave when its work finishes. Scheduling itself
is not charged (see below).

The report adds the busiest node's load: the share of the arrival period (from
`--warmup` to the last arrival) it spent handling events
(`mean_max_node_busy`). A value near 100% means a bottleneck.

**Where the defaults come from.** We measured them on our AWS deployment on
2026-12-02 and 2026-12-03, on `t3.micro` VMs (2 vCPUs, Xeon Platinum 8259CL).

*Messages.* One `tensor-node` container received `StatusPush` messages from a
second VM, each on a new TCP connection as between real nodes. The figures are
the node process's CPU time divided by the messages it received.

| Records per message | Messages per second | CPU per message |
| --- | --- | --- |
| 1 | 20 | 0.36 ms |
| 1 | 100 | 0.29 to 0.35 ms |
| 1 | 400 | 0.21 ms |
| 8 | 100 | 0.38 ms |
| 32 | 100 | 0.42 ms |
| 128 | 100 | 0.93 to 1.01 ms |
| 512 | 100 | 2.85 ms |

A line through the 100 messages per second rows gives 0.32 ms per message
plus 5.0 microseconds per record.

*Why scheduling is not charged.* We also timed the simulator's scheduling on a
`t3.micro`: about 36 ns for each candidate node or waiting job examined. We
then charged that, and for the centralized coordinator at 1536 nodes and load
1.8, where it was busy all the time, scheduling was only 1 to 3% of its busy
time; receiving messages was the rest. So the simulator leaves it out. This
slightly favors `centralized`, and the share would grow with larger clusters
and longer queues. Sia's solver was not measured.

Limits of these measurements:

* Each is from one VM type, and the message costs from one run.
* Process CPU time leaves out some of the kernel's network handling, so the
  real cost of a message is somewhat higher.
* Sending also costs CPU (0.16 to 0.19 ms per message sent), which the
  simulator does not charge.

So also report results at larger values (for example 0.001 and 0.00001 for
messages) when a conclusion depends on them, as comparisons with
`centralized` can.

At 100 messages per second and above, the `t3.micro`'s connection tracking
table filled (`nf_conntrack: table full` in the kernel log) and dropped up to
1% of messages, because every message opens a connection. The simulator does
not model this.

## `report_data.py`

The data behind the report, all with SWIM. At 200, 400 and 800 nodes it tunes every
configuration (5 seeds), picks each family's lowest mean completion time and
scores the picks on 30 new seeds. At 800 nodes it leaves out the settings that
did poorly at the smaller sizes, unless one was picked there. It also scores
the best 32-node cell configurations at every size, for curves with the cell
size fixed. At 1600 and 3200 nodes it runs the 800-node
picks, and shows where `centralized` and flat `periodic` stop keeping up. It
also repeats the peer picks with nodes crashing and returning, and compares
ring neighbors with full ones at 400 nodes. Its docstring has the stages,
their order and the output files. Build the release binary first; the run keeps
its own copy, with the commit and any uncommitted changes in `build.txt`. Each
stage also gets a `{stage}_timeline.csv` ([over simulated time](#over-simulated-time)). All
stages share one queue, so a score starts as soon as its own tuning is done.

```sh
python -m experiments.report_data results/report --trace trace.tsv
python -m experiments.report_data results/report --collect
```

`--nodes`, `--large-nodes`, `--loads`, `--large-loads`, `--score-seeds` and
`--large-seeds` make the run smaller.

## `compare_cloud.py`

Compares cluster runs (`python -m deploy.demo --results DIR`, one JSON per
run) with simulated runs of the same design, seed, workload and number of
nodes. The simulated side comes from `tensor-sweep`, so build it first. It
takes AWS runs; the Docker demo's one-node-per-type cluster has no simulated
match.

`delay` differs slightly between the two sides. The simulator measures until
the job first runs on its worker. The cluster measures until the scheduler
hears that the run which completed had started, and counts from when the first
node accepted the job. Without message loss or crashes the start differs by
about one network hop; with them the gap can be much larger.

```sh
python -m experiments.compare_cloud results/aws --trace trace.tsv --latency 0.0002
python -m experiments.compare_cloud results/aws --trace trace.tsv \
    --scenario experiments/scenarios/two-crashes-5s.json
```

It prints per-design means over seeds for cluster and simulator side by side,
and the gap. `--latency` is the one-way time (half the measured round trip);
`--forward-hold` must match the deployment, and the cluster runs must have
used `--execution-scale 1`.
