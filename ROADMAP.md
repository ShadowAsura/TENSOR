# TENSOR roadmap

## Done

- **One implementation, two runtimes.** Every design is written once as
  sans-I/O state machines in `tensorsched`. It runs in a deterministic
  simulator and as one HTTP process per node, with a compact JSON message
  encoding.
- **Workers.** GPU groups (a node can mix GPU types). Atomic two-phase
  reservations (reserve, then start) with leases, and idempotent grants.
  Versioned status, ordered by `(incarnation, version)`.
- **Schedulers.** Queued placement rounds with strict FIFO, backfill, or
  Sia-style heterogeneity-aware fixed-size placement. Ring forwarding of
  jobs that don't fit and retries on an
  interval. A ledger of assumed placements that prevents double booking
  between status updates. Rejections carry the worker's current status.
- **Designs.** Centralized, gossip (on a ring or a full mesh), periodic,
  sampling, and the core Beehive adaptation.
- **Rust implementation.** The nodes, the simulator and the HTTP runtime are
  one Rust crate (`tensorsched/`), about two orders of magnitude faster than
  the Python version it replaced. It was checked against that version on
  seeded workloads: over 200 seeds for every design, with static and
  dynamic membership, and under crashes at 48 and 96 nodes, the metrics
  agree within sampling noise. Runs use their own random streams, so
  individual seeds differ from the old Python runs. The Docker demo runs
  the Rust node. A small AWS cluster ran it with an earlier two-GPU-type
  setup; it has not been rerun on the current six types.
- **Deployment.** A Docker image, one cluster config and Compose file for
  every design, and an end-to-end demo that checks completions, released
  GPUs and failed messages.
- **Measurements.** Per-type message counts and encoded bytes, rejections,
  scheduling delay, and an execution log for utilization and overbooking
  checks.
- **Failure handling.** Resending with acknowledgements for every request
  between nodes; worker heartbeats and incarnation checks to rerun jobs
  from crashed workers; restartable nodes (boot-time incarnations over
  HTTP); message loss and crash injection in the simulator; the three
  demonstration scenarios (`tensorsched/tests/scenarios/`); and `tensor-sweep
  --scenario` to measure what faults cost. Faults are described
  by scenario files (crashes, random crashes, partitions, message loss) that
  run both in the simulator and in the Docker demo.
- **Experiment runner and parameter sweeps.** `tensor-sweep` (wrapped by `experiments/sweep.py`) runs
  every design on the same seeded workloads, sweeps staleness, interval,
  sample size and radius one factor at a time, and writes raw rows,
  seed-level confidence intervals, an HTML report and SVG charts for delay,
  completion time, utilization, throughput, rejections and traffic.
- **Dynamic membership.** A membership component (`MembershipRole`) with
  three implementations: static, SWIM for the peer-to-peer designs
  (probes, indirect probes, refutable suspicion, piggybacked updates,
  joins through introducers, graceful leave, partition healing, and
  forgetting departed nodes and, after `dead_ttl`, dead ones), and a
  lease-based registry at the centralized coordinator. Neighborhoods come
  from a `TopologyPolicy` over the live members (a hash-ordered ring with
  rendezvous-hashed shortcuts, or a full mesh), and ring forwarding
  closes around dead nodes. Schedulers act on membership changes at once,
  which replaces job heartbeats. Scenarios, the simulator and the Docker
  demo support joins and leaves. A consensus-based membership can be added
  as another `MembershipRole`. Once dynamic membership is trusted, remove
  the static ring (`ring_with_shortcuts` and fixed-order
  `RingForwarding`) and its comparisons.

- **Cells: no node holds the whole cluster.** The cluster is split into
  hash-assigned cells, each a full mesh with its own SWIM, linked in a
  small world through a few contacts per neighboring cell. Jobs cross cells
  through those contacts. SWIM cells handle joins through introducers (a
  directory of cells, redirects to the joiner's cell) and keep contacts
  alive (probing, replacement, and learning of cells formed later). Works
  in the simulator, the experiment runner (`cells-*` designs, a state-size
  metric) and the HTTP runtime. See the Cells section of the README.

## Possible Enhancements

1. **Remaining failure gaps**:
   - jobs held by a crashed scheduler are lost; add a retry policy, for
     example client resubmission or replicated ownership
   - a duplicate run is not cancelled when the first run finishes
   - the centralized coordinator never learns about a worker whose first
     status report was lost under static membership (the registry fixes
     this); coordinator failover
   - graceful leave hands off jobs running elsewhere, so they run again;
     a leaving node could drain instead
   - a SWIM partition that outlasts `dead_ttl` never merges again; a
     periodic full-state sync with an introducer would repair it
   - the sets of finished jobs and seen handoffs grow without bound
   - timeouts (1 s) are fixed and conservative next to a 20 ms network
2. **Cells.**
   - a churn scenario (crashes, joins, leaves) inside the sweep, so cells
     and flat designs compare under faults as a normal experiment
   - the directory is best-effort and the entry points are a fixed short
     list; a periodic refresh would make both sturdier
   - the SWIM sweep at 384 nodes for the flat designs is slow; compare it
     with the cell designs once it is cheaper
   - a job's walk across cells does not backtrack
3. **Lower traffic.** `ForwardJob` lapping is about 70% of bytes and full
   `NodeSpec`s in status records about 25% (see the experiments README).
4. **Course deliverables.** The IEEE report with UML diagrams and
   demonstration snapshots, the recorded presentation and slides, and the
   division of work.
