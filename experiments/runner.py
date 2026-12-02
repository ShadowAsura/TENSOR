"""
Reusable experiment execution and aggregation for seeded scheduling runs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from statistics import NormalDist, mean, stdev

from torchsched import clusters, topology
from torchsched.forwarding.cells import DEFAULT_CELL_HOPS, ring_in_cells
from torchsched.forwarding.ring import RingForwarding
from torchsched.node import Node
from torchsched.placement.first_fit import FirstFit
from torchsched.placement.sia import SiaPlacement
from torchsched.runtime.sim import ServiceModel, Simulator
from torchsched.types.metrics import (
    JobCompleted,
    JobInterrupted,
    JobStarted,
    PlacementRetried,
    ReservationRejected,
)
from torchsched.scenarios import Scenario
from torchsched.types.models import GpuGroup, NodeSpec
from torchsched.workloads import PROFILES, heterogeneous_workload, poisson_workload

DESIGNS = ("centralized", "global-gossip", "gossip", "periodic", "sampling", "beehive")
# Each runs its base design (the name after "cells-") inside cells that link
# to each other, so no node holds the whole member list.
CELL_DESIGNS = ("cells-gossip", "cells-periodic", "cells-sampling", "cells-beehive")
# Periodic status pushes on a full mesh: every node sends to every other, the
# dense baseline that `periodic` (a sparse ring) and `cells-periodic` avoid.
# Opt-in, like the cell designs.
GLOBAL_PERIODIC = "global-periodic"
ALL_DESIGNS = DESIGNS + CELL_DESIGNS + (GLOBAL_PERIODIC,)
PLACEMENTS = ("strict", "backfill", "sia")
DEFAULT_PLACEMENTS = ("strict", "backfill")
PEER_DESIGNS = (
    "global-gossip", "gossip", "periodic", "sampling", "beehive", GLOBAL_PERIODIC
) + CELL_DESIGNS
FULL_MESH_DESIGNS = ("global-gossip", GLOBAL_PERIODIC)
# "dynamic" is SWIM for peer-to-peer designs and the registry for centralized.
MEMBERSHIPS = ("static", "dynamic")


def membership_for(design: str, membership: str) -> str:
    """
    The concrete membership a design runs for `static` or `dynamic`.
    """
    if membership not in MEMBERSHIPS:
        raise ValueError(f"unknown membership {membership!r}")
    if membership == "static":
        return "static"
    return "registry" if design == "centralized" else "swim"


# CLI spellings are hyphenated; these are the corresponding Setup fields.
SWEEP_PARAMETERS = {
    "interval": "interval",
    "max-staleness": "max_staleness",
    "staleness": "max_staleness",
    "sample-size": "sample_size",
    "radius": "radius",
    "forward-hold": "forward_hold",
    "forward-jitter": "forward_jitter",
    "nodes": "nodes",
    "arrival-rate": "arrival_rate",
    "jobs": "jobs",
    "latency": "latency",
    "service-event": "service_event",
    "service-status": "service_status",
    "cell-size": "cell_size",
    "contacts": "contacts",
    "cell-hops": "cell_hops",
}
PARAMETER_APPLICABILITY = {
    "interval": frozenset(
        {"global-gossip", GLOBAL_PERIODIC, "gossip", "periodic", "cells-gossip", "cells-periodic"}
    ),
    "max_staleness": frozenset(
        {"global-gossip", GLOBAL_PERIODIC, "gossip", "periodic", "cells-gossip", "cells-periodic"}
    ),
    "sample_size": frozenset({"sampling", "cells-sampling"}),
    "radius": frozenset({"gossip", "periodic", "sampling", "beehive"} | set(CELL_DESIGNS)),
    "forward_hold": frozenset(
        {"global-gossip", GLOBAL_PERIODIC, "gossip", "periodic", "sampling",
         "cells-gossip", "cells-periodic", "cells-sampling"}
    ),
    "forward_jitter": frozenset(
        {"global-gossip", GLOBAL_PERIODIC, "gossip", "periodic", "sampling",
         "cells-gossip", "cells-periodic", "cells-sampling"}
    ),
    "nodes": frozenset(ALL_DESIGNS),
    "arrival_rate": frozenset(ALL_DESIGNS),
    "jobs": frozenset(ALL_DESIGNS),
    "latency": frozenset(ALL_DESIGNS),
    "service_event": frozenset(ALL_DESIGNS),
    "service_status": frozenset(ALL_DESIGNS),
    "cell_size": frozenset(CELL_DESIGNS),
    "contacts": frozenset(CELL_DESIGNS),
    "cell_hops": frozenset(CELL_DESIGNS),
}


@dataclass(frozen=True, slots=True)
class Setup:
    """
    Workload, cluster, network, and protocol settings shared by cases.
    """

    jobs: int = 100
    arrival_rate: float = 5.0
    l40_nodes: int = 6
    a100_nodes: int = 6
    latency: float = 0.02
    interval: float = 0.5
    max_staleness: float = 3.0
    retry_interval: float = 0.25
    radius: int = 1
    sample_size: int = 2
    # Cell designs: about `cell_size` nodes per cell, so the cluster has
    # round(nodes / cell_size) cells; each node keeps `contacts` links into
    # every cell its own cell links to. `radius` is the cell graph's ring.
    cell_size: int = 8
    contacts: int = 5
    # How many nodes of its cell a job is passed to before it leaves for
    # another cell. None: each design's default (`DEFAULT_CELL_HOPS`).
    cell_hops: int | None = None
    forward_hold: float = 0.0
    forward_jitter: float = 0.0
    # When sweeping `nodes`, scale `jobs` and `arrival_rate` with the cluster
    # so that each node sees the same load.
    scale_load: bool = False
    # Node service times in seconds (see `torchsched.runtime.sim.ServiceModel`).
    # Both zero means handling is instantaneous.
    service_event: float = 0.0
    service_status: float = 0.0
    time_limit: float = 10_000.0
    workload: str = "legacy"

    def validate(self) -> None:
        if self.workload not in ("legacy", "heterogeneous"):
            raise ValueError(f"unknown workload {self.workload!r}")
        if self.jobs < 1:
            raise ValueError("jobs must be positive")
        if self.arrival_rate <= 0:
            raise ValueError("arrival_rate must be positive")
        if self.l40_nodes < 0 or self.a100_nodes < 0:
            raise ValueError("node counts must be nonnegative")
        if self.l40_nodes + self.a100_nodes < 1:
            raise ValueError("the cluster needs at least one worker")
        groups = [
            group
            for spec in cluster(self.l40_nodes, self.a100_nodes)
            for group in spec.gpus
        ]
        for gpu_count, min_vram, _, _ in PROFILES:
            if not any(
                group.gpu_type in {"L40", "A100"}
                and gpu_count <= group.count
                and min_vram <= group.vram_gb
                for group in groups
            ):
                raise ValueError("the cluster cannot run every workload profile")
        numeric = (
            "arrival_rate",
            "latency",
            "interval",
            "max_staleness",
            "retry_interval",
            "time_limit",
        )
        if any(not math.isfinite(getattr(self, name)) for name in numeric):
            raise ValueError("experiment settings must be finite")
        if self.latency < 0:
            raise ValueError("latency must be nonnegative")
        for name in ("interval", "retry_interval", "time_limit"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.max_staleness < 0:
            raise ValueError("max_staleness must be nonnegative")
        if self.radius < 1:
            raise ValueError("radius must be positive")
        if not math.isfinite(self.forward_hold) or self.forward_hold < 0:
            raise ValueError("forward_hold must be finite and nonnegative")
        if self.service_event < 0 or self.service_status < 0:
            raise ValueError("service times must be nonnegative")
        if not math.isfinite(self.service_event + self.service_status):
            raise ValueError("service times must be finite")
        if not 0 <= self.forward_jitter <= 1:
            raise ValueError("forward_jitter must be between 0 and 1")
        if self.sample_size < 1:
            raise ValueError("sample_size must be at least 1")
        if self.cell_size < 1:
            raise ValueError("cell_size must be at least 1")
        if self.contacts < 1:
            raise ValueError("contacts must be at least 1")
        if self.cell_hops is not None and self.cell_hops < 0:
            raise ValueError("cell_hops must be nonnegative")

    def hops_in_cell(self, design: str) -> int:
        """
        How many nodes of its cell a cell design passes a job to before the
        job leaves: `cell_hops`, or the design's default.
        """
        if self.cell_hops is not None:
            return self.cell_hops
        return DEFAULT_CELL_HOPS[design.removeprefix("cells-")]

    @property
    def cells(self) -> int:
        """
        How many cells the cell designs split the cluster into.
        """
        return max(1, round((self.l40_nodes + self.a100_nodes) / self.cell_size))


@dataclass(frozen=True, slots=True)
class Case:
    """
    One design/configuration point. Seeds pair workloads across cases.
    """

    design: str
    placement: str
    membership: str  # "static", "swim" or "registry"
    sweep: str  # "baseline" or the Setup field being varied
    value: float | int | None  # the varied value; None for baseline
    setup: Setup


def cluster(l40_nodes: int, a100_nodes: int) -> list[NodeSpec]:
    """
    The standard experiment cluster: L40 nodes first, then A100 nodes.
    """
    return [
        NodeSpec(f"{gpu_type.lower()}-{i + 1}", [GpuGroup(gpu_type, 2, vram)])
        for gpu_type, count, vram in [
            ("L40", l40_nodes, 48),
            ("A100", a100_nodes, 80),
        ]
        for i in range(count)
    ]


def build_nodes(case: Case, seed: int) -> list[Node]:
    """
    Build a case's nodes, using ring forwarding for peer-to-peer designs.

    Static membership uses the legacy ring with shortcuts (or a full mesh)
    over the configured order. SWIM uses a stable ring over the live
    members (or a full mesh), with ring forwarding in the same hashed
    order; every node starts knowing the cluster, as from a config file.

    The cell designs instead split the cluster into `setup.cells` cells,
    each a full mesh of its own (with its own SWIM, if dynamic), linked
    through a few contacts per neighboring cell, and forward jobs from cell
    to cell.
    """
    setup = case.setup
    specs = cluster(setup.l40_nodes, setup.a100_nodes)
    placement = (
        SiaPlacement() if case.placement == "sia"
        else FirstFit(backfill=case.placement == "backfill")
    )
    if case.design == "centralized":
        return clusters.centralized(
            specs, placement=placement, seed=seed, membership=case.membership
        )

    ids = [spec.node_id for spec in specs]
    base = case.design.removeprefix("cells-")
    celled = case.design in CELL_DESIGNS
    cells = setup.cells
    hops = setup.hops_in_cell(case.design) if celled else None
    shared: dict = {
        "placement": placement,
        "retry_interval": setup.retry_interval,
        "seed": seed,
    }
    if celled and case.membership == "swim":
        shared["membership"] = clusters.swim(
            topology=topology.FullMesh(), introducers=None, seeds=ids, cells=cells,
            cell_seed=seed, cell_radius=setup.radius, contacts=setup.contacts,
        )
        shared["forwarding"] = ring_in_cells(
            cells=cells, seed=seed, hops=hops,
            hold=setup.forward_hold, jitter=setup.forward_jitter,
        )
    elif celled and case.membership == "static":
        groups = topology.cell_members(ids, cells=cells, seed=seed)
        shared["neighborhoods"] = {node: cell - {node} for node, cell in groups.items()}
        shared["members"] = groups
        shared["links"] = topology.cell_contacts(
            ids, cells=cells, radius=setup.radius, contacts=setup.contacts, seed=seed
        )
        shared["forwarding"] = ring_in_cells(
            cells=cells, seed=seed, hops=hops,
            hold=setup.forward_hold, jitter=setup.forward_jitter,
        )
    elif case.membership == "swim":
        policy = (
            topology.FullMesh()
            if case.design in FULL_MESH_DESIGNS
            else topology.StableRing(radius=setup.radius, seed=seed)
        )
        shared["membership"] = clusters.swim(
            topology=policy, introducers=ids[:1], seeds=ids
        )
        shared["forwarding"] = RingForwarding(seed=seed, hold=setup.forward_hold, jitter=setup.forward_jitter)
    elif case.membership == "static":
        shared["neighborhoods"] = (
            topology.full_mesh(ids)
            if case.design in FULL_MESH_DESIGNS
            else topology.ring_with_shortcuts(ids, radius=setup.radius, seed=seed)
        )
        shared["forwarding"] = RingForwarding(
            ids, seed=seed, hold=setup.forward_hold, jitter=setup.forward_jitter
        )
    else:
        raise ValueError(f"{case.design} cannot use {case.membership!r} membership")
    if base == "beehive":
        shared.pop("placement")
        shared.pop("forwarding")
        if celled:
            return clusters.beehive(specs, cells=cells, cell_hops=hops, **shared)
        return clusters.beehive(specs, **shared)
    if base == "sampling":
        return clusters.sampling(specs, sample_size=setup.sample_size, **shared)
    if base in ("global-gossip", "gossip"):
        return clusters.gossip(
            specs,
            interval=setup.interval,
            max_staleness=setup.max_staleness,
            **shared,
        )
    if base in ("periodic", GLOBAL_PERIODIC):
        return clusters.periodic(
            specs,
            interval=setup.interval,
            max_staleness=setup.max_staleness,
            **shared,
        )
    raise ValueError(f"unknown design {case.design!r}")


def percentile(values: Sequence[float], percent: float) -> float:
    """
    Linearly interpolated percentile, with no input mutation.
    """
    if not values:
        raise ValueError("percentile needs at least one value")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def simulate(case: Case, seed: int, scenario: Scenario | None = None) -> dict:
    """
    Run one seeded workload once and return flat metrics plus traffic by type.

    With a `scenario` (see `torchsched.scenarios`), its faults are applied,
    jobs are submitted only to nodes the scenario never crashes, cuts off or
    removes (as `deploy/demo.py` does), and jobs lost with a crashed
    scheduler are counted in `lost` instead of raising. Delay and completion
    time then cover the jobs that completed.
    """
    case.setup.validate()
    setup = case.setup
    service = (
        ServiceModel(setup.service_event, setup.service_status)
        if setup.service_event or setup.service_status
        else None
    )
    sim = Simulator(
        build_nodes(case, seed), latency=setup.latency, seed=seed, service=service
    )
    generator = (
        heterogeneous_workload if case.setup.workload == "heterogeneous" else poisson_workload
    )
    workload = generator(seed, case.setup.jobs, case.setup.arrival_rate)
    ids = list(sim.nodes)
    workers = [node_id for node_id in ids if node_id != "coordinator"]
    resolved = None
    if scenario is not None:
        resolved = scenario.resolve(seed, workers, horizon=workload[-1].at)
        affected = resolved.crashed | resolved.partitioned | resolved.joined
        affected |= {leave.node for leave in resolved.leaves}
        ids = [node_id for node_id in ids if node_id not in affected]
    submission_nodes = (
        ["coordinator"] * len(workload)
        if case.design == "centralized"
        else [ids[index % len(ids)] for index in range(len(workload))]
    )
    arrivals: dict[str, float] = {}
    for submission, node_id in zip(workload, submission_nodes):
        arrivals[submission.job.job_id] = submission.at
        sim.submit(submission.job, at=submission.at, node_id=node_id)
    if resolved is not None:
        sim.apply(resolved)
    result = sim.run(until=case.setup.time_limit, until_jobs_done=True)

    started: dict[str, float] = {}
    completed: dict[str, float] = {}
    rejected = 0
    retries = 0
    interrupted = 0
    for observation in result.observations:
        metric = observation.metric
        if isinstance(metric, JobStarted):
            started.setdefault(metric.job_id, observation.time)
        elif isinstance(metric, JobCompleted):
            completed.setdefault(metric.job_id, observation.time)
        elif isinstance(metric, ReservationRejected):
            rejected += 1
        elif isinstance(metric, PlacementRetried):
            retries += 1
        elif isinstance(metric, JobInterrupted):
            interrupted += 1

    missing = sorted(set(arrivals) - set(completed))
    if missing and scenario is not None:
        arrivals = {job_id: at for job_id, at in arrivals.items() if job_id in completed}
    elif missing:
        raise RuntimeError(
            f"{case.design}/{case.placement} seed {seed}: "
            f"{len(missing)} jobs did not complete, first {missing[:3]}"
        )

    delays = [started[job_id] - arrivals[job_id] for job_id in arrivals]
    completion_times = [completed[job_id] - arrivals[job_id] for job_id in arrivals]
    first_arrival = min(arrivals.values())
    makespan = result.end_time - first_arrival
    busy_gpu_seconds = sum(
        execution.gpu_count * (execution.end - execution.start)
        for execution in result.executions
    )
    gpu_capacity = sum(
        spec.gpu_count for spec in cluster(case.setup.l40_nodes, case.setup.a100_nodes)
    )
    utilization = busy_gpu_seconds / (gpu_capacity * makespan)
    # Share of the run each node spent handling events, as the busiest node
    # and on average; zero unless a service model is set.
    busy = result.busy_seconds
    max_node_busy = max(busy.values(), default=0.0) / result.end_time
    mean_node_busy = sum(busy.values()) / (len(sim.nodes) * result.end_time)
    # Records about other nodes each node holds when the run ends.
    sizes = [node.state_size() for node in sim.nodes.values()]
    state = [size.total for size in sizes]
    row = {
        "design": case.design,
        "placement": case.placement,
        "membership": case.membership,
        "sweep": case.sweep,
        "value": case.value,
        "seed": seed,
        **asdict(case.setup),
        # the hops this design actually used, not the setup's None
        "cell_hops": case.setup.hops_in_cell(case.design) if case.design in CELL_DESIGNS else None,
        "completed": len(completed),
        "delay": mean(delays),
        "p95_delay": percentile(delays, 95),
        "completion_time": mean(completion_times),
        "p95_completion_time": percentile(completion_times, 95),
        "makespan": makespan,
        "throughput": len(completed) / makespan,
        "utilization": utilization,
        "rejected": rejected,
        "retries": retries,
        "lost": len(missing),
        "interrupted": interrupted,
        "messages": sum(result.messages.values()),
        "traffic_bytes": sum(result.message_bytes.values()),
        "max_node_busy": max_node_busy,
        "mean_node_busy": mean_node_busy,
        "mean_node_state": sum(state) / len(state),
        "max_node_state": max(state),
        "mean_node_members": sum(size.members for size in sizes) / len(sizes),
        "mean_node_links": sum(size.links for size in sizes) / len(sizes),
        "mean_node_statuses": sum(size.statuses for size in sizes) / len(sizes),
        "mean_node_directory": sum(size.directory for size in sizes) / len(sizes),
        "max_node_directory": max(size.directory for size in sizes),
        "message_counts": dict(result.messages),
        "message_bytes": dict(result.message_bytes),
    }
    return row


def parameter_applies(parameter: str, design: str) -> bool:
    return design in PARAMETER_APPLICABILITY[parameter]


def current_value(setup: Setup, parameter: str, design: str | None = None) -> float | int:
    """
    The setup's value for a sweep parameter (`nodes` is the cluster total;
    `cell_hops` is the design's own default unless the setup sets it).
    """
    if parameter == "nodes":
        return setup.l40_nodes + setup.a100_nodes
    if parameter == "cell_hops" and design in CELL_DESIGNS:
        return setup.hops_in_cell(design)
    return getattr(setup, parameter)


def vary(setup: Setup, parameter: str, value: float | int) -> Setup:
    """
    The setup with one sweep parameter changed.

    `nodes` resizes the cluster keeping its L40/A100 ratio. With
    `scale_load`, it also scales `jobs` and `arrival_rate` by the same
    factor, so load per node stays constant while the cluster grows.
    """
    if parameter != "nodes":
        return replace(setup, **{parameter: value})
    base = setup.l40_nodes + setup.a100_nodes
    total = int(value)
    l40 = round(total * setup.l40_nodes / base)
    changes: dict = {"l40_nodes": l40, "a100_nodes": total - l40}
    if setup.scale_load:
        changes["jobs"] = max(1, round(setup.jobs * total / base))
        changes["arrival_rate"] = setup.arrival_rate * total / base
    return replace(setup, **changes)


def expand_cases(
    setup: Setup,
    designs: Iterable[str] = DESIGNS,
    placements: Iterable[str] = DEFAULT_PLACEMENTS,
    sweeps: Mapping[str, Sequence[float | int]] | None = None,
    memberships: Iterable[str] = ("static",),
) -> list[Case]:
    """
    Baseline cases plus one-factor-at-a-time variations.

    Every sweep value replaces only its own parameter while all others stay
    at the baseline. The shared baseline point is emitted once and reused by
    every sweep chart. Inapplicable parameters are skipped for a design.
    Each design, placement and membership (`static` or `dynamic`) gets its
    own baseline and sweeps.
    """
    setup.validate()
    cases: list[Case] = []
    sweeps = sweeps or {}
    memberships = list(memberships)
    placements = list(placements)
    for placement in placements:
        if placement not in PLACEMENTS:
            raise ValueError(f"unknown placement {placement!r}")
    for membership in memberships:
        if membership not in MEMBERSHIPS:
            raise ValueError(f"unknown membership {membership!r}")
    for parameter in sweeps:
        if parameter not in PARAMETER_APPLICABILITY:
            raise ValueError(f"unknown sweep parameter {parameter!r}")
    for design in designs:
        if design not in ALL_DESIGNS:
            raise ValueError(f"unknown design {design!r}")
        beehive = design in ("beehive", "cells-beehive")
        for placement in (["beehive"] if beehive and placements else placements):
            for membership in memberships:
                kind = membership_for(design, membership)
                cases.append(Case(design, placement, kind, "baseline", None, setup))
                for parameter, values in sweeps.items():
                    if not parameter_applies(parameter, design):
                        continue
                    for value in values:
                        if value == current_value(setup, parameter, design):
                            continue
                        varied = vary(setup, parameter, value)
                        varied.validate()
                        cases.append(
                            Case(design, placement, kind, parameter, value, varied)
                        )
    return cases


def _run_task(task: tuple[int, Case, int, Scenario | None]) -> tuple[int, dict]:
    case_index, case, seed, scenario = task
    return case_index, simulate(case, seed, scenario)


def run_cases(
    cases: Sequence[Case],
    *,
    first_seed: int,
    seed_count: int,
    processes: int = 1,
    scenario: Scenario | None = None,
) -> list[dict]:
    """
    Run every case on every seed, preserving deterministic result order.
    With a `scenario`, every run injects its faults (see `simulate`).
    """
    if seed_count < 1:
        raise ValueError("seed_count must be positive")
    tasks = [
        (case_index, case, seed, scenario)
        for case_index, case in enumerate(cases)
        for seed in range(first_seed, first_seed + seed_count)
    ]
    if processes < 1:
        raise ValueError("processes must be positive")
    if processes == 1 or len(tasks) == 1:
        pairs = [_run_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=processes) as executor:
            pairs = list(executor.map(_run_task, tasks, chunksize=1))
    rows = []
    for case_index, row in pairs:
        row["case_index"] = case_index
        rows.append(row)
    return rows


def confidence_interval(values: Sequence[float]) -> tuple[float, float]:
    """
    Mean and 95% normal-approximation half-width.
    """
    if not values:
        raise ValueError("confidence interval needs values")
    center = mean(values)
    if len(values) == 1:
        return center, 0.0
    return center, NormalDist().inv_cdf(0.975) * stdev(values) / len(values) ** 0.5


def summarize(rows: Sequence[dict]) -> list[dict]:
    """
    Aggregate rows over seeds within each case.
    """
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["case_index"]].append(row)

    metrics = (
        "completed",
        "lost",
        "interrupted",
        "delay",
        "p95_delay",
        "completion_time",
        "p95_completion_time",
        "makespan",
        "throughput",
        "utilization",
        "rejected",
        "retries",
        "messages",
        "traffic_bytes",
        "max_node_busy",
        "mean_node_busy",
        "mean_node_state",
        "max_node_state",
        "mean_node_members",
        "mean_node_links",
        "mean_node_statuses",
        "mean_node_directory",
        "max_node_directory",
    )
    summaries = []
    for case_index in sorted(grouped):
        rows_for_case = grouped[case_index]
        first = rows_for_case[0]
        summary = {
            key: first[key]
            for key in (
                "case_index",
                "design",
                "placement",
                "membership",
                "sweep",
                "value",
                "jobs",
                "arrival_rate",
                "l40_nodes",
                "a100_nodes",
                "latency",
                "interval",
                "max_staleness",
                "retry_interval",
                "radius",
                "sample_size",
                "cell_size",
                "contacts",
                "cell_hops",
                "forward_hold",
                "forward_jitter",
                "service_event",
                "service_status",
                "time_limit",
                "workload",
            )
        }
        summary["seeds"] = len(rows_for_case)
        for metric in metrics:
            values = [row[metric] for row in rows_for_case]
            center, half = confidence_interval(values)
            summary[f"mean_{metric}"] = center
            summary[f"{metric}_ci95"] = half
        types = sorted(
            {kind for row in rows_for_case for kind in row["message_counts"]}
        )
        summary["mean_message_counts"] = {
            kind: mean(row["message_counts"].get(kind, 0) for row in rows_for_case)
            for kind in types
        }
        summary["mean_message_bytes"] = {
            kind: mean(row["message_bytes"].get(kind, 0) for row in rows_for_case)
            for kind in types
        }
        summaries.append(summary)
    return summaries
