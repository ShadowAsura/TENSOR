# Experiments

Python here is only the reporting layer (standard library only: no numpy or
matplotlib). The simulations run in the Rust `torch-sweep` binary.

| File | Role |
| --- | --- |
| `sweep.py` | driver: runs `torch-sweep`, then writes the report |
| `stats.py` | confidence intervals, per-case summaries, column and metric tables |
| `paired.py` | paired differences between designs, or between two runs |
| `charts.py` | dependency-free SVG charts |
| `compare_cloud.py` | cluster runs against `torch-sweep` simulations |

## Building and finding the binary

```sh
cargo build --release --manifest-path torchsched/Cargo.toml
```

The driver looks for `torch-sweep` in `$TORCH_BIN_DIR`, then
`torchsched/target/release/`, then on `PATH`, and tells you to run the build
command above if it finds none. Everything the report needs about the cases
(labels, swept values, which designs a sweep applied to) comes from the rows
the binary writes; the driver deletes its temporary `rows.json` afterwards.

## `sweep.py`

Runs every scheduling design on the same seeded workloads and writes a
self-contained experiment report. Options are those of `torch-sweep --help`
and are passed to it unchanged; options you leave out keep its defaults.

```sh
python -m experiments.sweep --out results/baseline
python -m experiments.sweep --out results/sweeps --seeds 100 \
    --sweep max-staleness=0.5,1,3 --sweep interval=0.25,0.5,1 \
    --sweep sample-size=2,3,4 --sweep radius=1,2,3
```

The default compares centralized, global gossip, ring gossip, periodic,
sampling and Beehive. The first five use strict FIFO and backfill placement;
Beehive uses its own local-first scheduling strategy, each on static and
dynamic membership. Every case uses the
same workload for a given seed: centralized jobs enter through the
coordinator, while peer-to-peer jobs enter round-robin over the workers in a
seeded random order (the Docker demo uses the same order).
`--designs`, `--placement`, `--jobs`, `--arrival-rate`, cluster sizes,
network latency and protocol settings are configurable. Include staleness
values near or below the push interval if the sweep should exercise expired
records; values much larger than the interval mostly measure the baseline.
Independent runs
use every core by default; limit that with `--processes`.

Use `--placement sia` to run the Sia-style fixed-size placement policy, or
`--placement all` to include it alongside strict FIFO and backfill. The
default `--placement both` retains the original comparison. Beehive always
uses its own policy. The opt-in `--workload heterogeneous` keeps the legacy
arrival times and job profiles but assigns seeded, job-specific A100/L40
runtime ratios, so GPU-type preferences differ across jobs. For example:

```sh
python -m experiments.sweep --designs centralized gossip --placement all \
    --workload heterogeneous --seeds 30 --out results/sia
```

`--placement fastest` is a cheap speed-aware alternative: backfill, taking the
group with room that runs the job fastest. Beehive ignores it.

### Serving trace on six GPU types

`--workload trace` replays LLM requests as short jobs on a mixed cluster. It
takes arrival times, token counts and model sizes from the
[Swiss AI serving trace](https://huggingface.co/datasets/eth-easl/swissai-serving-trace)
released with OpenTela. The trace is not part of this repository and its card
gives only "other" as the license. Download `trace.jsonl` (7 GB), then:

```sh
python -m experiments.prepare_trace trace.jsonl trace.tsv
python -m experiments.sweep --workload trace --trace trace.tsv --nodes 96 \
    --load 0.9 --duration 120 --warmup 24 --placement fastest --out results/trace
```

**Cluster.** `--nodes N` 8-GPU nodes:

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
mean something: interval and staleness to gossip/periodic designs, sample
size to sampling, and radius to ring-topology designs. Repeat `--sweep` for
several parameters. Values equal to the baseline are not rerun.

### Target load and warm-up

`--load 0.7` offers jobs at 70% of the cluster's GPU capacity, whatever its
size: the arrival rate comes from the GPU count and the mean job's
GPU-seconds, and `--duration` (default 120 s of arrivals) sets the job
count. It replaces `--jobs` and `--arrival-rate`, and `--sweep load=...`
varies it. With a `nodes` sweep every size gets the same load, so
`--scale-load` is not needed. The load is nominal: it assumes work splits
over GPU types in proportion to their numbers.

The cluster starts empty, so early jobs find free GPUs far too easily.
`--warmup 30` runs them but leaves jobs arriving in the first 30 s out of
delay and completion times (`measured` counts the rest), and measures
utilization and throughput from 30 s to the last arrival, without the
final drain. Rejections, retries, messages, bytes, lost jobs and makespan
still cover the whole run. Without `--warmup` every metric is as before.

```sh
python -m experiments.sweep --out results/load \
    --designs centralized gossip cells-gossip --placement backfill \
    --load 0.7 --warmup 30 --forward-hold 0.1 --sweep nodes=24,96,384
```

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

`--sweep nodes=24,96,384,1536` resizes the cluster (keeping the L40/A100
ratio) for every design. By default the workload stays fixed, so a larger
cluster just gets emptier. Add `--scale-load` to scale `--jobs` and
`--arrival-rate` with the node count, so every node sees the same load
and the sizes are comparable. `arrival-rate`, `jobs` and `latency` can be
swept too.

`--forward-hold SECONDS` makes a node keep a job it cannot place for that
long before forwarding it (`--forward-jitter` varies it). Without it, an
unplaceable job circulates continuously and about 96% of all messages are
`ForwardJob` and its ack. 0.1 s cuts messages about 5x at 96 and 384 nodes
with about the same mean delay, and jitter made no measurable difference.
The default is 0 (the legacy behavior); use 0.1 for scaling experiments.

### Cell designs: no node holds the whole cluster

`cells-gossip`, `cells-periodic`, `cells-sampling` and `cells-beehive` run
the same design inside cells (`"topology": "cells"`, see `torchsched/src/clusters/`): the
cluster is split into `round(nodes / cell-size)` cells by hashing node ids,
each cell has its own SWIM (when dynamic), and cells link
in a ring with shortcuts through `--contacts` fixed contacts per linked
cell. A job that fits nowhere in its cell moves on to another cell. They
are opt-in: the default `--designs` leaves them out.

```sh
python -m experiments.sweep --out results/cells \
    --designs gossip sampling beehive cells-gossip cells-sampling cells-beehive \
    --placement backfill --membership static --seeds 5 \
    --forward-hold 0.1 --scale-load --sweep nodes=24,96,384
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

By default a node handles an event instantly, so a centralized coordinator
looks free at any scale. `--service-event` and `--service-status` give every
node a single-server queue. A message from another node or a submitted job
takes `service-event` seconds, and any event takes `service-status` for each
`Status` record it carries or scans (a pushed or reported status, or each
candidate in a lookup reply). A node's timers and messages to itself stay in
process, as in the HTTP runtime, so they cost nothing beyond their records,
but they still wait in the queue. The
coordinator therefore pays for every update it ingests and for scanning
every worker when it plans, while a node with a small neighborhood pays for
its neighbors only. Messages a node sends leave when its work finishes.

The report adds the busiest node's load: the share of the run it spent
handling events (`mean_max_node_busy`). A value near 100% means a
bottleneck. With 100 microseconds per request and 5 microseconds per status
and constant load per node (`--forward-hold 0.1`, 5 seeds), the coordinator's
load was 3% at 96 nodes, 10% at 384 and 38% at 1,536, while every distributed
design's busiest node stayed under 1.5%.

These costs are assumptions, not measurements. The simulator's own handlers
take about 2 microseconds per event and 1 to 4 per status, because it does
no HTTP or JSON work, so they cannot calibrate a real deployment. Sweep
`service-event` and `service-status` and calibrate them against the HTTP
runtime or the cloud deployment.

The output directory contains:

| File | Contents |
| --- | --- |
| `results.json` | full configuration, every per-seed row, summaries and traffic by message type |
| `rows.csv` | one row per case and seed |
| `summary.csv` | means and 95% confidence intervals over seeds |
| `paired.csv` | paired differences from the reference design, when there is one |
| `index.html` | report tables with the generated charts |
| `charts/` | dependency-free SVG bar charts for the baseline, traffic composition, and line charts for sweeps |

Metrics are mean scheduling delay (submission to first start), mean job
completion time (submission to first completion), makespan (first
submission to last completion), throughput (completions per makespan
second), GPU utilization (busy GPU-seconds over capacity GPU-seconds during
the makespan), rejected reservations, network messages and encoded traffic
bytes. Percentile columns add p95 delay and completion time. Runs are
deterministic: the same code and arguments produce the same metrics.

## `compare_cloud.py`

Compares cluster runs (`python -m deploy.demo --results DIR`, one JSON per
run) with simulated runs of the same design, seed, job count and cluster. The
simulated side comes from `torch-sweep`, so build it first.

```sh
python -m experiments.compare_cloud results/aws --latency 0.0002
python -m experiments.compare_cloud results/aws --scenario experiments/scenarios/two-crashes-5s.json
```

It prints per-design means over seeds for cluster and simulator side by side,
and the gap. `--latency` is the one-way time (half the measured round trip);
`--l40-nodes`, `--a100-nodes` and `--forward-hold` must match the deployment.

## Older measurements

Performance tables from the Python simulator, the `compare_with_legacy.py`
checks against the recorded legacy baseline, and the Python-only
`faults.py` experiment were removed with the Python simulator; they are in
the git history (see `git log -- experiments/README.md`). Use `--scenario`
with `sweep.py` for fault experiments, for example
`experiments/scenarios/two-crashes-permanent.json` with `--membership both`.
