"""
Aggregation over the rows `tensor-sweep` writes: confidence intervals, per-case
summaries, and the column tables the reports use.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import NormalDist, mean, stdev

# (key, title, scale, unit) for every metric the charts and tables show.
METRICS = (
    ("delay", "Mean scheduling delay", 1.0, "s"),
    ("completion_time", "Mean completion time", 1.0, "s"),
    ("makespan", "Mean makespan", 1.0, "s"),
    ("throughput", "Mean throughput", 1.0, "jobs/s"),
    ("utilization", "Mean GPU utilization", 100.0, "%"),
    ("rejected", "Mean rejected reservations", 1.0, ""),
    ("retries", "Mean placement retries", 1.0, ""),
    ("messages", "Mean network messages", 1.0, ""),
    ("traffic_bytes", "Mean network traffic", 0.001, "KB"),
    ("max_node_busy", "Busiest node's load", 100.0, "%"),
    ("mean_node_state", "Mean records held per node", 1.0, ""),
    ("max_node_state", "Most records held by one node", 1.0, ""),
    ("mean_node_members", "Mean membership records per node", 1.0, ""),
    ("mean_node_statuses", "Mean worker-status records per node", 1.0, ""),
    ("mean_node_directory", "Mean join-directory records per node", 1.0, ""),
    ("max_node_directory", "Most directory records on one node", 1.0, ""),
)

# Every setting a row records, in column order.
SETTINGS = (
    "jobs",
    "arrival_rate",
    "load",
    "duration",
    "warmup",
    "nodes",
    "latency",
    "interval",
    "max_staleness",
    "retry_interval",
    "radius",
    "sample_size",
    "cell_size",
    "contacts",
    "cell_hops",
    "cell_topology",
    "inner_radius",
    "forward_hold",
    "forward_jitter",
    "service_event",
    "service_status",
    "time_limit",
    "trace_arrivals",
    "parallel_speedup",
    "flat_topology",
    "fanout",
    "rumor_delay",
    "sync_interval",
    "beehive_k",
    "rewire",
    "probe_count",
)

# Columns of rows.csv, in order (the Rust crate's `ROW_FIELDS` must match).
ROW_FIELDS = (
    "case_index",
    "design",
    "placement",
    "membership",
    "sweep",
    "value",
    "seed",
    *SETTINGS,
    "completed",
    "measured",
    "lost",
    "interrupted",
    "never_started",
    "delay_early",
    "delay_middle",
    "delay_late",
    "delay",
    "min_delay",
    "p25_delay",
    "p50_delay",
    "p75_delay",
    "p95_delay",
    "p99_delay",
    "max_delay",
    "completion_time",
    "min_completion_time",
    "p25_completion_time",
    "p50_completion_time",
    "p75_completion_time",
    "p95_completion_time",
    "p99_completion_time",
    "max_completion_time",
    "delay_short",
    "delay_medium",
    "delay_long",
    "completion_time_short",
    "completion_time_medium",
    "completion_time_long",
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

# Per-seed metrics `summarize` averages (each gets `mean_<m>` and `<m>_ci95`).
SUMMARY_METRICS = (
    "completed",
    "lost",
    "interrupted",
    "never_started",
    "delay_early",
    "delay_middle",
    "delay_late",
    "delay",
    "min_delay",
    "p25_delay",
    "p50_delay",
    "p75_delay",
    "p95_delay",
    "p99_delay",
    "max_delay",
    "completion_time",
    "min_completion_time",
    "p25_completion_time",
    "p50_completion_time",
    "p75_completion_time",
    "p95_completion_time",
    "p99_completion_time",
    "max_completion_time",
    "delay_short",
    "delay_medium",
    "delay_long",
    "completion_time_short",
    "completion_time_medium",
    "completion_time_long",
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

# Per-case settings copied from the first row of each case into its summary.
CASE_KEYS = (
    "case_index",
    "design",
    "placement",
    "membership",
    "sweep",
    "value",
    *SETTINGS,
)

# Columns of summary.csv, in order.
SUMMARY_FIELDS = (
    *CASE_KEYS,
    "seeds",
    *(column for m in SUMMARY_METRICS for column in (f"mean_{m}", f"{m}_ci95")),
)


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

    summaries = []
    for case_index in sorted(grouped):
        rows_for_case = grouped[case_index]
        summary = {key: rows_for_case[0][key] for key in CASE_KEYS}
        summary["seeds"] = len(rows_for_case)
        for metric in SUMMARY_METRICS:
            # A length group with no job in a seed has no value there.
            values = [row[metric] for row in rows_for_case if row[metric] is not None]
            center, half = confidence_interval(values) if values else (None, None)
            summary[f"mean_{metric}"] = center
            summary[f"{metric}_ci95"] = half
        types = sorted({kind for row in rows_for_case for kind in row["message_counts"]})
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


def sweeps_in(rows: Sequence[dict]) -> dict[str, list[float | int]]:
    """
    The swept parameters and their values, in the order the rows list them.
    """
    sweeps: dict[str, list[float | int]] = {}
    for row in rows:
        if row["sweep"] == "baseline":
            continue
        values = sweeps.setdefault(row["sweep"], [])
        if row["value"] not in values:
            values.append(row["value"])
    return sweeps


def applicable_designs(summaries: Sequence[dict], parameter: str) -> set[str]:
    """
    The designs a sweep of `parameter` varied (the rows say; none otherwise).
    """
    return {s["design"] for s in summaries if s["sweep"] == parameter}
