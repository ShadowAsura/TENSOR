"""
Run every scheduling design on paired seeded workloads and sweep protocol parameters.

This is the reporting front end for the Rust `tensor-sweep` binary, which runs
the simulations (build it with `cargo build --release --manifest-path
tensorsched/Cargo.toml`). The default run compares every design with "fastest"
placement, on static and dynamic membership (SWIM for peer-to-peer
designs, the registry for centralized), on the same seeds. `--sweep` varies one
parameter at a time while every other setting stays at its baseline; repeat it
for several parameters:

    python -m experiments.sweep --out results/baseline --trace trace.tsv --load 0.9
    python -m experiments.sweep --out results/sweeps --trace trace.tsv --load 0.9 --seeds 100 \\
        --sweep max-staleness=0.5,1,3 --sweep interval=0.25,0.5,1 \\
        --sweep sample-size=2,3,4 --sweep radius=1,2,3

The output directory gets raw per-seed rows, per-case summary statistics, an
HTML report, and dependency-free SVG charts. Runs are deterministic: the same
arguments and code produce the same metrics. Options not given here keep the
binary's defaults (see `tensor-sweep --help`).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any

from experiments.charts import (
    write_bar_chart,
    write_line_chart,
    write_stacked_percentage_chart,
)
from experiments.paired import format_table, paired_differences, write_paired_csv
from experiments.stats import (
    METRICS,
    ROW_FIELDS,
    SETTINGS,
    SUMMARY_FIELDS,
    applicable_designs,
    summarize,
    sweeps_in,
)

ROOT = Path(__file__).resolve().parent.parent
BUILD_HINT = "cargo build --release --manifest-path tensorsched/Cargo.toml"
BOTH_PLACEMENTS = ("strict", "backfill")
ALL_PLACEMENTS = ("strict", "backfill", "sia", "fastest", "random")
MEMBERSHIPS = ("static", "dynamic")


def find_binary(name: str = "tensor-sweep") -> Path | None:
    """
    The binary in $TENSOR_BIN_DIR, else tensorsched/target/release, else on PATH.
    """
    candidates = []
    if os.environ.get("TENSOR_BIN_DIR"):
        candidates.append(Path(os.environ["TENSOR_BIN_DIR"]) / name)
    candidates.append(ROOT / "tensorsched" / "target" / "release" / name)
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    found = shutil.which(name)
    return Path(found) if found else None


def require_binary(name: str = "tensor-sweep") -> Path:
    path = find_binary(name)
    if path is None:
        sys.exit(
            f"error: {name} not found (looked in $TENSOR_BIN_DIR, "
            f"tensorsched/target/release and PATH).\nBuild it with:\n  {BUILD_HINT}"
        )
    return path


def run_sweep(binary: Path, arguments: list[str], work: Path) -> list[dict]:
    """
    Run `tensor-sweep` into `work` and return the rows it wrote.
    """
    result = subprocess.run(
        [str(binary), "--out", str(work), *arguments],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        sys.exit(result.returncode)
    return json.loads((work / "rows.json").read_text())


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """
    The options of `tensor-sweep`; those given are passed on unchanged.
    """
    add = parser.add_argument
    add("--designs", nargs="+", help="designs to compare (default: every design but "
        "the cell designs cells-gossip, cells-periodic, cells-sampling and "
        "cells-beehive)")
    add("--placement", choices=("strict", "backfill", "sia", "fastest", "random", "both", "all"), default="fastest",
        help="placement policy; both runs strict and backfill (default: fastest)")
    add("--membership", choices=("static", "dynamic", "both"), default="both",
        help="static membership, dynamic (SWIM for peer-to-peer designs, the "
        "registry for centralized), or both (default: both)")
    add("--seeds", type=int, default=30, help="number of seeds")
    add("--first-seed", type=int, default=0)
    add("--nodes", type=int, help="cluster size: 8-GPU nodes of six GPU types (default 12)")
    add("--trace", help="the serving trace (see experiments/prepare_trace.py; required)")
    add("--trace-arrivals", choices=("poisson", "full"),
        help="poisson (default): requests drawn at random with Poisson arrivals; "
        "full: the whole trace sped up to offer --load")
    add("--parallel-speedup", type=float,
        help="speed gained per doubling of a model's GPUs (default 1.8)")
    add("--load", type=float, help="offered load as a share of GPU capacity (required); "
        "sets the arrival rate for each cluster size")
    add("--duration", type=float, help="seconds of Poisson arrivals (default 120)")
    add("--warmup", type=float, help="do not measure jobs arriving before this many seconds")
    add("--latency", type=float)
    add("--interval", type=float)
    add("--max-staleness", type=float)
    add("--retry-interval", type=float)
    add("--radius", type=int)
    add("--sample-size", type=int)
    add("--cell-size", type=int, help="nodes per cell, for the cells-* designs")
    add("--contacts", type=int, help="links per neighboring cell (cells-* designs)")
    add("--cell-hops", type=int, help="nodes of its cell a job is passed to before it "
        "leaves for another cell (cells-* designs)")
    add("--cell-topology", choices=("full", "ring"),
        help="neighbors inside a cell (cells-* designs; default full)")
    add("--inner-radius", type=int, help="ring radius inside a cell, with --cell-topology ring")
    add("--service-event", type=float,
        help="seconds a node is busy handling a message from another node or a "
        "submitted job (default 0.0003, measured on AWS; 0 for none)")
    add("--service-status", type=float,
        help="extra seconds per status record a received message carries "
        "(default 0.000005, measured on AWS; 0 for none)")
    add("--forward-hold", type=float,
        help="seconds a node keeps a job it cannot place before forwarding it "
        "(default 0.1; 0 for none)")
    add("--forward-jitter", type=float,
        help="fraction (0-1) by which each hold varies, uniformly")
    add("--time-limit", type=float)
    add("--sample-interval", type=float,
        help="also write timeline.csv: each run's state every so many simulated seconds")
    add("--allow-unfinished", action="store_true", default=None,
        help="report overloaded runs instead of failing (use with --time-limit)")
    add("--flat-topology", choices=("full", "ring"),
        help="whom flat gossip, periodic and sampling nodes send to (default full)")
    add("--fanout", type=int, help="gossip: peers each batch of news goes to (default 3)")
    add("--rumor-delay", type=float, help="gossip: seconds news is gathered (default 0.01)")
    add("--sync-interval", type=float,
        help="gossip: seconds between sends of the whole view (default 30)")
    add("--beehive-k", type=int, help="flat beehive: neighbors before rewiring (default 20)")
    add("--rewire", type=float, help="flat beehive: rewiring probability (default 0.1)")
    add("--probe-count", type=int,
        help="beehive: other nodes asked for a reservation (default 2)")
    add("--scenario", type=Path, metavar="FILE",
        help="inject this fault scenario (crashes, partitions, leaves; not joins) "
        "into every run")
    add("--sweep", action="append", default=[], metavar="NAME=VALUES",
        help="one-factor-at-a-time values, for example interval=0.25,0.5,1")
    add("--processes", type=int, help="parallel threads (default: all cores)")
    add("--compare-to", metavar="DESIGN", help="report paired differences of every "
        "design against this one (default: each cells-* design against its flat design)")
    add("--out", type=Path, required=True, help="output directory")


def binary_arguments(args: argparse.Namespace) -> list[str]:
    """
    The command line for `tensor-sweep` (everything but --out).
    """
    out: list[str] = []
    if args.designs:
        out += ["--designs", *args.designs]
    out += ["--placement", args.placement, "--membership", args.membership]
    out += ["--seeds", str(args.seeds), "--first-seed", str(args.first_seed)]
    # Every other option takes one value and is passed through under its own name.
    handled = {"designs", "placement", "membership", "seeds", "first_seed",
               "sweep", "compare_to", "out"}
    for name, value in vars(args).items():
        if name in handled or value is None:
            continue
        flag = "--" + name.replace("_", "-")
        out += [flag] if value is True else [flag, str(value)]
    for sweep in args.sweep:
        out += ["--sweep", sweep]
    return out


def build_config(args: argparse.Namespace, rows: list[dict]) -> dict:
    """
    The run's settings: the baseline case's setup (as the binary resolved it),
    plus what was asked for on the command line.
    """
    first = next(row for row in rows if row["sweep"] == "baseline")
    designs = list(dict.fromkeys(row["design"] for row in rows))
    return {
        "designs": designs,
        "placements": list(
            {"both": BOTH_PLACEMENTS, "all": ALL_PLACEMENTS}.get(
                args.placement, (args.placement,)
            )
        ),
        "memberships": list(MEMBERSHIPS if args.membership == "both" else (args.membership,)),
        "seeds": args.seeds,
        "first_seed": args.first_seed,
        "processes": args.processes,
        **{key: first[key] for key in SETTINGS},
        "scenario": str(args.scenario) if args.scenario else None,
        "sweeps": sweeps_in(rows),
    }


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
    return summary[parameter]


def write_sweep_charts(
    chart_dir: Path, summaries: list[dict], sweeps: dict[str, list[float | int]]
) -> list[str]:
    written = []
    placements = sorted({summary["placement"] for summary in summaries})
    for parameter in sweeps:
        applicable = applicable_designs(summaries, parameter)
        for placement in placements:
            for metric, title, scale, unit in METRICS:
                grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for summary in summaries:
                    if summary["placement"] != placement:
                        continue
                    if summary["sweep"] not in ("baseline", parameter):
                        continue
                    if summary["design"] not in applicable:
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
    paired: list[dict] = (),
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
    paired_section = ""
    if paired:
        paired_section = (
            "<h2>Paired differences</h2><p>Design minus reference, seed by seed on the "
            "same jobs, with 95% confidence intervals. Every metric is in "
            "<code>paired.csv</code>.</p>"
            f"<pre>{escape(format_table(paired))}</pre>"
        )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>TENSOR experiment sweep</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #111827; }}
table {{ border-collapse: collapse; margin: 1rem 0 2rem; font-size: 0.9rem; }}
th, td {{ border: 1px solid #d1d5db; padding: 0.35rem 0.55rem; text-align: right; }}
th:nth-child(-n+3), td:nth-child(-n+3) {{ text-align: left; }}
figure {{ margin: 1.5rem 0; }} img {{ max-width: 820px; width: 100%; border: 1px solid #e5e7eb; }}
figcaption {{ color: #6b7280; font-size: 0.85rem; margin-top: 0.25rem; }}
</style></head><body>
<h1>TENSOR experiment sweep</h1>
<p>Means over seeds; raw rows and confidence intervals are in <code>results.json</code>.</p>
<h2>Configuration</h2><ul>{config_items}</ul>
<h2>Baseline comparison</h2>{table(baseline)}
{paired_section}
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
    paired: list[dict] = (),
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
    if paired:
        write_paired_csv(out / "paired.csv", paired)
    write_html_report(out / "index.html", summaries, chart_names, config, paired)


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
    binary = require_binary()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as work:
        rows = run_sweep(binary, binary_arguments(args), Path(work))
        if args.sample_interval:
            args.out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(work) / "timeline.csv", args.out / "timeline.csv")
    summaries = summarize(rows)
    config = build_config(args, rows)
    if args.compare_to and args.compare_to not in config["designs"]:
        sys.exit(f"error: --compare-to {args.compare_to} is not one of the designs run")
    paired = paired_differences(rows, compare_to=args.compare_to)
    write_outputs(args.out, rows, summaries, config["sweeps"], config, paired)
    elapsed = time.perf_counter() - started
    print(
        f"{len(rows)} runs ({len(summaries)} cases x {args.seeds} seeds) "
        f"in {elapsed:.1f} s; wrote {args.out}\n"
    )
    print_baseline(summaries)
    baseline_pairs = [record for record in paired if record["sweep"] == "baseline"]
    if baseline_pairs:
        print()
        print(format_table(baseline_pairs))


if __name__ == "__main__":
    main()
