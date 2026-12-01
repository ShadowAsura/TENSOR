# TORCH roadmap

## Done

- **One implementation, two runtimes.** Every design is written once as
  sans-I/O state machines in `torchsched`. It runs in a deterministic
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
- **Checked against the legacy code.** The centralized baseline matches
  legacy job by job. The workload generator and ring layouts match exactly.
  For every peer-to-peer design, backfill placement matches legacy
  scheduling delay over 100 paired seeds. See
  [experiments/README.md](experiments/README.md).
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
  legacy demonstration scenarios (`tests/test_scenarios.py`); and
  `experiments/faults.py` to measure what faults cost. Faults are described
  by scenario files (crashes, random crashes, partitions, message loss) that
  run both in the simulator and in the Docker demo.
- **Experiment runner and parameter sweeps.** `experiments/sweep.py` runs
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
  the legacy static ring (`ring_with_shortcuts` and fixed-order
  `RingForwarding`) and its comparisons.

## Next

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
2. **Lower traffic.** `ForwardJob` lapping is about 70% of bytes and full
   `NodeSpec`s in status records about 25% (see the experiments README).
3. **Cloud deployment.** Terraform for AWS, an SSH launcher and a crash
   backend for the demo are written (`deploy/aws`, `deploy/cloud.py`), with
   CPU VMs that declare GPUs and simulated execution. Not yet run against
   a real account: apply it, run each design and a crash scenario, and
   compare with the simulator. Real GPU VMs (L40S, A100) remain optional
   and need quota.
4. **Course deliverables.** The IEEE report with UML diagrams and
   demonstration snapshots, the recorded presentation and slides, and the
   division of work.
