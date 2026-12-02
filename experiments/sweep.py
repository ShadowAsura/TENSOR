"""
Run every scheduling design on paired seeded workloads and sweep protocol parameters.

The default run compares every design with strict FIFO and backfill placement,
on static and dynamic membership (SWIM for peer-to-peer designs, the registry
for centralized), on the same seeds. `--sweep` varies one parameter at a time
while every other setting stays at its baseline; repeat it for several
parameters:

    python -m experiments.sweep --out results/baseline
    python -m experiments.sweep --out results/sweeps --seeds 100 \
        --sweep max-staleness=0.5,1,3 --sweep interval=0.25,0.5,1 \
        --sweep sample-size=2,3,4 --sweep radius=1,2,3

The output directory gets raw per-seed rows, per-case summary statistics, an
HTML report, and dependency-free SVG charts. Runs are deterministic: the same
arguments and code produce the same metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any

from torchsched.scenarios import load_scenario

from experiments.charts import (
    write_bar_chart,
    write_line_chart,
    write_stacked_percentage_chart,
)
from experiments.runner import (
    ALL_DESIGNS,
    DESIGNS,
    DEFAULT_PLACEMENTS,
    MEMBERSHIPS,
    PLACEMENTS,
    SWEEP_PARAMETERS,
    Setup,
    expand_cases,
    parameter_applies,
    run_cases,
    summarize,
)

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

ROW_FIELDS = (
    "case_index",
    "design",
    "placement",
    "membership",
    "sweep",
    "value",
    "seed",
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
    "forward_hold",
    "forward_jitter",
    "service_event",
    "service_status",
    "time_limit",
    "workload",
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

SUMMARY_FIELDS = (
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
    "seeds",
    "mean_completed",
    "completed_ci95",
    "mean_lost",
    "lost_ci95",
    "mean_interrupted",
    "interrupted_ci95",
    "mean_delay",
    "delay_ci95",
    "mean_p95_delay",
    "p95_delay_ci95",
    "mean_completion_time",
    "completion_time_ci95",
    "mean_p95_completion_time",
    "p95_completion_time_ci95",
    "mean_makespan",
    "makespan_ci95",
    "mean_throughput",
    "throughput_ci95",
    "mean_utilization",
    "utilization_ci95",
    "mean_rejected",
    "rejected_ci95",
    "mean_retries",
    "retries_ci95",
    "mean_messages",
    "messages_ci95",
    "mean_traffic_bytes",
    "traffic_bytes_ci95",
    "mean_max_node_busy",
    "max_node_busy_ci95",
    "mean_mean_node_busy",
    "mean_node_busy_ci95",
    "mean_mean_node_state",
    "mean_node_state_ci95",
    "mean_max_node_state",
    "max_node_state_ci95",
    "mean_mean_node_members",
    "mean_node_members_ci95",
    "mean_mean_node_links",
    "mean_node_links_ci95",
    "mean_mean_node_statuses",
    "mean_node_statuses_ci95",
    "mean_mean_node_directory",
    "mean_node_directory_ci95",
    "mean_max_node_directory",
    "max_node_directory_ci95",
)


def parse_sweep(text: str) -> tuple[str, list[float | int]]:
    """
    Parse `name=value,value`; integer-valued parameters stay integers.
    """
    if "=" not in text:
        raise argparse.ArgumentTypeError("sweeps use name=value,value")
    name, raw_values = text.split("=", 1)
    canonical = SWEEP_PARAMETERS.get(name.strip().lower())
    if canonical is None:
        choices = ", ".join(sorted(SWEEP_PARAMETERS))
        raise argparse.ArgumentTypeError(f"unknown sweep {name!r}; choices: {choices}")
    try:
        values = [float(part) for part in raw_values.split(",") if part]
    except ValueError as error:
        raise argparse.ArgumentTypeError("sweep values must be numeric") from error
    if not values:
        raise argparse.ArgumentTypeError("a sweep needs at least one value")
    if any(not math.isfinite(value) for value in values):
        raise argparse.ArgumentTypeError("sweep values must be finite")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("sweep values must be unique")
    if canonical in ("radius", "sample_size", "nodes", "jobs", "cell_size", "contacts", "cell_hops"):
        if any(value != int(value) for value in values):
            raise argparse.ArgumentTypeError(f"{name} values must be integers")
        values = [int(value) for value in values]
    return canonical, values


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--designs",
        nargs="+",
        choices=ALL_DESIGNS,
        default=list(DESIGNS),
        help=(
            "designs to compare (default: every design but the cell designs, which are"
            " cells-gossip, cells-periodic, cells-sampling and cells-beehive, and"
            " global-periodic, periodic on a full mesh)"
        ),
    )
    parser.add_argument(
        "--placement",
        choices=("strict", "backfill", "sia", "both", "all"),
        default="both",
        help="placement queue discipline (default: both)",
    )
    parser.add_argument(
        "--membership",
        choices=("static", "dynamic", "both"),
        default="both",
        help=(
            "static membership, dynamic (SWIM for peer-to-peer designs, the"
            " registry for centralized), or both (default: both)"
        ),
    )
    parser.add_argument("--seeds", type=int, default=30, help="number of seeds")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=100, help="jobs per seed")
    parser.add_argument("--workload", choices=("legacy", "heterogeneous"), default="legacy")
    parser.add_argument("--arrival-rate", type=float, default=5.0)
    parser.add_argument("--l40-nodes", type=int, default=6)
    parser.add_argument("--a100-nodes", type=int, default=6)
    parser.add_argument("--latency", type=float, default=0.02)
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--max-staleness", type=float, default=3.0)
    parser.add_argument("--retry-interval", type=float, default=0.25)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--sample-size", type=int, default=2)
    parser.add_argument(
        "--cell-size", type=int, default=8, help="nodes per cell, for the cells-* designs"
    )
    parser.add_argument(
        "--contacts", type=int, default=5, help="links per neighboring cell (cells-* designs)"
    )
    parser.add_argument(
        "--cell-hops",
        type=int,
        default=None,
        help=(
            "nodes of its cell a job is passed to before it leaves for another cell"
            " (cells-* designs; default: 0 for gossip and periodic, 2 for sampling and beehive)"
        ),
    )
    parser.add_argument(
        "--scale-load",
        action="store_true",
        help="when sweeping nodes, scale jobs and arrival rate with the cluster",
    )
    parser.add_argument(
        "--service-event",
        type=float,
        default=0.0,
        help="seconds a node is busy handling any event (default: instantaneous)",
    )
    parser.add_argument(
        "--service-status",
        type=float,
        default=0.0,
        help="extra seconds per status record an event carries or scans",
    )
    parser.add_argument(
        "--forward-hold",
        type=float,
        default=0.0,
        help="seconds a node keeps a job it cannot place before forwarding it",
    )
    parser.add_argument(
        "--forward-jitter",
        type=float,
        default=0.0,
        help="fraction (0-1) by which each hold varies, uniformly",
    )
    parser.add_argument("--time-limit", type=float, default=10_000.0)
    parser.add_argument(
        "--scenario",
        type=Path,
        default=None,
        metavar="FILE",
        help="inject this fault scenario (crashes, partitions, leaves; not joins) into "
        "every run. Jobs go only to nodes it leaves alone, and delay then covers the "
        "jobs that completed",
    )
    parser.add_argument(
        "--sweep",
        action="append",
        type=parse_sweep,
        default=[],
        metavar="NAME=VALUES",
        help="one-factor-at-a-time values, for example interval=0.25,0.5,1",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="parallel worker processes (default: up to 4)",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")


def arguments_to_setup(args: argparse.Namespace) -> Setup:
    return Setup(
        jobs=args.jobs,
        arrival_rate=args.arrival_rate,
        l40_nodes=args.l40_nodes,
        a100_nodes=args.a100_nodes,
        latency=args.latency,
        interval=args.interval,
        max_staleness=args.max_staleness,
        retry_interval=args.retry_interval,
        radius=args.radius,
        sample_size=args.sample_size,
        cell_size=args.cell_size,
        contacts=args.contacts,
        cell_hops=args.cell_hops,
        forward_hold=args.forward_hold,
        forward_jitter=args.forward_jitter,
        scale_load=args.scale_load,
        service_event=args.service_event,
        service_status=args.service_status,
        time_limit=args.time_limit,
        workload=args.workload,
    )


def combine_sweeps(
    parsed: list[tuple[str, list[float | int]]],
) -> dict[str, list[float | int]]:
    combined: dict[str, list[float | int]] = {}
    for parameter, values in parsed:
        if parameter in combined:
            raise ValueError(f"{parameter.replace('_', '-')} was swept more than once")
        combined[parameter] = values
    return combined


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def display_label(summary: dict) -> str:
    return f"{summary['design']} / {summary['placement']} / {summary['membership']}"


def series_label(summary: dict) -> str:
    return f"{summary['design']} / {summary['membership']}"


def metric_value(summary: dict, metric: str, scale: float) -> float:
    return summary[f"mean_{metric}"] * scale


def write_baseline_charts(chart_dir: Path, summaries: list[dict]) -> list[str]:
    baseline = [summary for summary in summaries if summary["sweep"] == "baseline"]
    written = []
    for metric, title, scale, unit in METRICS:
        filename = f"baseline_{metric}.svg"
        entries = [
            (display_label(summary), metric_value(summary, metric, scale))
            for summary in baseline
        ]
        write_bar_chart(
            chart_dir / filename, entries, title=f"{title} by design", unit=unit
        )
        written.append(filename)

    byte_totals: dict[str, float] = defaultdict(float)
    for summary in baseline:
        for kind, size in summary["mean_message_bytes"].items():
            byte_totals[kind] += size
    kinds = sorted(byte_totals, key=byte_totals.get, reverse=True)
    shown = kinds[:6]
    entries = []
    for summary in baseline:
        sizes = summary["mean_message_bytes"]
        total = sum(sizes.values())
        if total <= 0:
            continue
        segments = [(kind, 100.0 * sizes.get(kind, 0.0) / total) for kind in shown]
        other = total - sum(sizes.get(kind, 0.0) for kind in shown)
        if other > 0:
            segments.append(("other", 100.0 * other / total))
        entries.append((display_label(summary), segments))
    if entries:
        filename = "baseline_traffic_composition.svg"
        write_stacked_percentage_chart(
            chart_dir / filename,
            entries,
            title="Network traffic composition by design",
        )
        written.append(filename)
    return written


def baseline_value(summary: dict, parameter: str) -> float:
    if parameter == "nodes":
        return summary["l40_nodes"] + summary["a100_nodes"]
    return summary[parameter]


def write_sweep_charts(
    chart_dir: Path, summaries: list[dict], sweeps: dict[str, list[float | int]]
) -> list[str]:
    written = []
    placements = sorted({summary["placement"] for summary in summaries})
    for parameter in sweeps:
        for placement in placements:
            for metric, title, scale, unit in METRICS:
                grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for summary in summaries:
                    if summary["placement"] != placement:
                        continue
                    if summary["sweep"] not in ("baseline", parameter):
                        continue
                    if not parameter_applies(parameter, summary["design"]):
                        continue
                    x = (
                        baseline_value(summary, parameter)
                        if summary["sweep"] == "baseline"
                        else float(summary["value"])
                    )
                    grouped[series_label(summary)].append(
                        (x, metric_value(summary, metric, scale))
                    )
                series = [
                    (name, sorted(set(points)))
                    for name, points in sorted(grouped.items())
                    if len({x for x, _ in points}) > 1
                ]
                if not series:
                    continue
                filename = f"sweep_{parameter}_{placement}_{metric}.svg"
                write_line_chart(
                    chart_dir / filename,
                    series,
                    title=(
                        f"{title} vs {parameter.replace('_', '-')} "
                        f"({placement} placement)"
                    ),
                    x_label=parameter.replace("_", "-"),
                    y_label=f"{title} ({unit})" if unit else title,
                )
                written.append(filename)
    return written


def cell(value: Any, key: str = "") -> str:
    if key == "mean_utilization":
        return escape(f"{value:.1%}")
    if key == "mean_traffic_bytes":
        return escape(f"{value / 1000:,.0f}")
    if key == "mean_messages":
        return escape(f"{value:,.0f}")
    if key == "mean_rejected":
        return escape(f"{value:,.1f}")
    if isinstance(value, float):
        return escape(f"{value:.3f}")
    return escape(str(value))


def write_html_report(
    path: Path,
    summaries: list[dict],
    chart_names: list[str],
    config: dict,
) -> None:
    baseline = [summary for summary in summaries if summary["sweep"] == "baseline"]
    columns = (
        ("design", "Design"),
        ("placement", "Placement"),
        ("membership", "Membership"),
        ("mean_delay", "Delay (s)"),
        ("mean_completion_time", "Completion (s)"),
        ("mean_makespan", "Makespan (s)"),
        ("mean_throughput", "Throughput (jobs/s)"),
        ("mean_utilization", "Utilization (%)"),
        ("mean_rejected", "Rejected"),
        ("mean_retries", "Retries"),
        ("mean_messages", "Messages"),
        ("mean_traffic_bytes", "Traffic (KB)"),
        ("mean_max_node_busy", "Busiest node (load)"),
        ("mean_mean_node_members", "Members / node"),
        ("mean_mean_node_links", "Links / node"),
        ("mean_mean_node_statuses", "Statuses / node"),
        ("mean_mean_node_directory", "Directory / node"),
        ("mean_max_node_directory", "Largest directory"),
        ("mean_max_node_state", "Most records on a node"),
    )

    def table(rows: list[dict], *, include_sweep: bool = False) -> str:
        table_columns = columns
        if include_sweep:
            table_columns = (
                *columns[:3],
                ("sweep", "Parameter"),
                ("value", "Value"),
                *columns[3:],
            )
        header = "".join(f"<th>{escape(label)}</th>" for _, label in table_columns)
        body = "".join(
            "<tr>"
            + "".join(f"<td>{cell(row[key], key)}</td>" for key, _ in table_columns)
            + "</tr>"
            for row in rows
        )
        return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"

    sweep_rows = [summary for summary in summaries if summary["sweep"] != "baseline"]

    def figures(names: list[str]) -> str:
        return "".join(
            f'<figure><img src="charts/{escape(name)}" alt="{escape(name)}">'
            f"<figcaption>{escape(name)}</figcaption></figure>"
            for name in names
        )

    baseline_charts = [name for name in chart_names if name.startswith("baseline_")]
    sweep_charts = [name for name in chart_names if name.startswith("sweep_")]
    images = figures(baseline_charts)
    if sweep_charts:
        images += (
            "<details><summary>Parameter sweep charts "
            f"({len(sweep_charts)})</summary>{figures(sweep_charts)}</details>"
        )
    config_items = "".join(
        f"<li><code>{escape(str(key))}</code>: {cell(value)}</li>"
        for key, value in sorted(config.items())
        if key != "sweeps"
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>TORCH experiment sweep</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #111827; }}
table {{ border-collapse: collapse; margin: 1rem 0 2rem; font-size: 0.9rem; }}
th, td {{ border: 1px solid #d1d5db; padding: 0.35rem 0.55rem; text-align: right; }}
th:nth-child(-n+3), td:nth-child(-n+3) {{ text-align: left; }}
figure {{ margin: 1.5rem 0; }} img {{ max-width: 820px; width: 100%; border: 1px solid #e5e7eb; }}
figcaption {{ color: #6b7280; font-size: 0.85rem; margin-top: 0.25rem; }}
</style></head><body>
<h1>TORCH experiment sweep</h1>
<p>Means over seeds; raw rows and confidence intervals are in <code>results.json</code>.</p>
<h2>Configuration</h2><ul>{config_items}</ul>
<h2>Baseline comparison</h2>{table(baseline)}
<h2>Parameter sweep results</h2>{table(sweep_rows, include_sweep=True) if sweep_rows else "<p>No parameter sweeps requested.</p>"}
<h2>Charts</h2>{images}
</body></html>
"""
    path.write_text(html)


def write_outputs(
    out: Path,
    rows: list[dict],
    summaries: list[dict],
    sweeps: dict[str, list[float | int]],
    config: dict,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps({"config": config, "rows": rows, "summary": summaries}, indent=1)
        + "\n"
    )
    write_csv(out / "rows.csv", rows, ROW_FIELDS)
    write_csv(out / "summary.csv", summaries, SUMMARY_FIELDS)
    chart_dir = out / "charts"
    chart_names = write_baseline_charts(chart_dir, summaries)
    chart_names += write_sweep_charts(chart_dir, summaries, sweeps)
    write_html_report(out / "index.html", summaries, chart_names, config)


def print_baseline(summaries: list[dict]) -> None:
    print(
        f"{'case':44s}{'delay':>8s}{'completion':>12s}{'utilization':>13s}"
        f"{'rejected':>10s}{'messages':>10s}{'KB':>8s}{'lost':>6s}"
    )
    for summary in summaries:
        if summary["sweep"] != "baseline":
            continue
        print(
            f"{display_label(summary):44s}"
            f"{summary['mean_delay']:8.3f}{summary['mean_completion_time']:12.3f}"
            f"{summary['mean_utilization']:12.1%}{summary['mean_rejected']:10.1f}"
            f"{summary['mean_messages']:10.0f}{summary['mean_traffic_bytes'] / 1000:8.0f}"
            f"{summary['mean_lost']:6.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_arguments(parser)
    args = parser.parse_args()
    if args.seeds < 2:
        parser.error("--seeds must be at least 2")
    if args.seeds < 30:
        print("note: fewer than 30 seeds; confidence intervals are rough")
    try:
        setup = arguments_to_setup(args)
        setup.validate()
        sweeps = combine_sweeps(args.sweep)
        for parameter in sweeps:
            if not any(parameter_applies(parameter, design) for design in args.designs):
                parser.error(
                    f"{parameter.replace('_', '-')} does not apply to any selected design"
                )
        if args.placement == "both":
            placements = DEFAULT_PLACEMENTS
        elif args.placement == "all":
            placements = PLACEMENTS
        else:
            placements = (args.placement,)
        memberships = MEMBERSHIPS if args.membership == "both" else (args.membership,)
        cases = expand_cases(setup, args.designs, placements, sweeps, memberships)
    except ValueError as error:
        parser.error(str(error))

    scenario = None
    if args.scenario is not None:
        try:
            scenario = load_scenario(args.scenario)
        except (OSError, ValueError, TypeError) as error:
            parser.error(f"--scenario: {error}")
        if scenario.joins:
            parser.error("--scenario: joins are not supported in sweeps")
        if scenario.leaves and "dynamic" not in memberships:
            parser.error("--scenario: leaves need --membership dynamic")

    started = time.perf_counter()
    rows = run_cases(
        cases,
        first_seed=args.first_seed,
        seed_count=args.seeds,
        processes=args.processes,
        scenario=scenario,
    )
    summaries = summarize(rows)
    elapsed = time.perf_counter() - started
    config = {
        "designs": args.designs,
        "placements": list(placements),
        "memberships": list(memberships),
        "seeds": args.seeds,
        "first_seed": args.first_seed,
        "processes": args.processes,
        "jobs": args.jobs,
        "workload": args.workload,
        "arrival_rate": args.arrival_rate,
        "l40_nodes": args.l40_nodes,
        "a100_nodes": args.a100_nodes,
        "latency": args.latency,
        "interval": args.interval,
        "max_staleness": args.max_staleness,
        "retry_interval": args.retry_interval,
        "radius": args.radius,
        "sample_size": args.sample_size,
        "forward_hold": args.forward_hold,
        "forward_jitter": args.forward_jitter,
        "scale_load": args.scale_load,
        "service_event": args.service_event,
        "service_status": args.service_status,
        "time_limit": args.time_limit,
        "scenario": str(args.scenario) if args.scenario else None,
        "sweeps": sweeps,
    }
    write_outputs(args.out, rows, summaries, sweeps, config)
    print(
        f"{len(rows)} runs ({len(cases)} cases x {args.seeds} seeds) "
        f"in {elapsed:.1f} s; wrote {args.out}\n"
    )
    print_baseline(summaries)


if __name__ == "__main__":
    main()
