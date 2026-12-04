"""
Compare cluster runs with simulated runs of the same settings.

`deploy.demo --results` writes one JSON file per run (design and seed in the
file). This reruns each in the simulator with the same seed and cluster, and
prints per-design means over seeds side by side.

    python -m experiments.compare_cloud results/aws --trace trace.tsv --latency 0.0002

For runs under faults, pass the same `--scenario` file the runs used.

Use the round-trip time you measured between the VMs for `--latency` (the
simulator's latency is one way, so half the round trip), the trace the demo
used for `--trace`, and the cluster's `--forward-hold` (default 0.1 s). The
simulated cluster is `tensor-sweep`'s for the result files' node count, which
is what `deploy/aws` runs; the Docker demo's one-of-each cluster has no
simulated match.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.sweep import require_binary

METRICS = (
    ("delay", "delay (s)", "{:.2f}"),
    ("p95_delay", "p95 delay (s)", "{:.2f}"),
    ("completion_time", "completion (s)", "{:.2f}"),
    ("makespan", "makespan (s)", "{:.1f}"),
    ("utilization", "utilization", "{:.3f}"),
    ("rejected", "rejected", "{:.0f}"),
    ("retries", "retries", "{:.0f}"),
    ("lost", "jobs lost", "{:.1f}"),
    ("interrupted", "interrupted runs", "{:.1f}"),
    ("messages", "messages", "{:.0f}"),
    ("traffic_bytes", "traffic (KB)", "{:.0f}"),
)


def cell_arguments(design: str, nodes: int, cells: int, contacts: int) -> list[str]:
    """
    `tensor-sweep` arguments for a run in cells. The sweep takes a cell size
    and splits the cluster into `round(nodes / size)` cells.
    """
    for size in range(1, 2 * nodes + 1):
        if max(1, round(nodes / size)) == cells:
            return ["--designs", f"cells-{design}", "--cell-size", str(size), "--contacts", str(contacts)]
    sys.exit(f"tensor-sweep cannot split {nodes} nodes into {cells} cells")


def simulate_runs(runs: list[dict], args: argparse.Namespace) -> dict[int, dict]:
    """
    Simulated rows for `runs`, by index, from `tensor-sweep` (same seed and cluster).
    """
    binary = require_binary()
    groups: dict[tuple, list[int]] = defaultdict(list)
    for index, run in enumerate(runs):
        membership = "static" if run.get("membership", "static") == "static" else "dynamic"
        case = (run["design"], membership, run["nodes"], run["load"], run["duration"], run["parallel_speedup"])
        groups[(*case, run.get("cells"), run.get("contacts"))].append(index)
    simulated: dict[int, dict] = {}
    for (design, membership, nodes, load, duration, speedup, cells, contacts), indexes in groups.items():
        seeds = [runs[i]["seed"] for i in indexes]
        first, last = min(seeds), max(seeds)
        command = [
            str(binary), "--placement", "backfill",
            "--membership", membership, "--trace", str(args.trace),
            "--nodes", str(nodes), "--load", str(load), "--duration", str(duration),
            "--parallel-speedup", str(speedup),
            "--first-seed", str(first), "--seeds", str(max(2, last - first + 1)),
            "--latency", str(args.latency), "--forward-hold", str(args.forward_hold),
        ]
        if cells is None:
            command += ["--designs", design]
        else:
            command += cell_arguments(design, nodes, cells, contacts)
        if args.scenario is not None:
            command += ["--scenario", str(args.scenario)]
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                [*command, "--out", work], capture_output=True, text=True
            )
            if result.returncode != 0:
                sys.exit(result.stderr)
            rows = json.loads((Path(work) / "rows.json").read_text())
        by_seed = {row["seed"]: row for row in rows}
        for index in indexes:
            simulated[index] = by_seed[runs[index]["seed"]]
    return simulated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="directory of `deploy.demo --results` files")
    parser.add_argument("--latency", type=float, default=0.0002, help="one-way seconds")
    parser.add_argument("--trace", type=Path, required=True, help="the trace the runs used")
    parser.add_argument("--forward-hold", type=float, default=0.1)
    parser.add_argument(
        "--scenario",
        type=Path,
        metavar="FILE",
        help="the fault scenario the runs used (JSON); jobs lost with crashed nodes are kept",
    )
    parser.add_argument("--format", choices=("text", "markdown"), default="text")
    args = parser.parse_args()

    runs = [json.loads(path.read_text()) for path in sorted(args.results.glob("*.json"))]
    runs = [run for run in runs if "design" in run]
    if args.scenario is None:
        runs = [run for run in runs if run.get("lost", 0) == 0]
    if not runs:
        parser.error(f"no result files in {args.results}")

    if any(run.get("backend") == "compose" for run in runs):
        parser.error("Docker runs have one node per GPU type, which tensor-sweep does not simulate")
    simulated = simulate_runs(runs, args)
    cloud: dict[str, list[dict]] = defaultdict(list)
    sim: dict[str, list[dict]] = defaultdict(list)
    for index, run in enumerate(runs):
        cloud[run["design"]].append(run)
        sim[run["design"]].append(simulated[index])

    markdown = args.format == "markdown"
    for design in sorted(cloud):
        seeds = sorted(run["seed"] for run in cloud[design])
        heading = f"{design} ({len(seeds)} seeds: {', '.join(map(str, seeds))})"
        print(f"\n### {heading}" if markdown else f"\n{heading}")
        rows = []
        for key, label, fmt in METRICS:
            scale = 0.001 if key == "traffic_bytes" else 1.0
            real = mean(r.get(key, 0) for r in cloud[design]) * scale
            model = mean(r[key] for r in sim[design]) * scale
            gap = 100 * (real - model) / model if model else float("nan")
            rows.append((label, fmt.format(real), fmt.format(model), f"{gap:+.0f}%"))
        header = ("metric", "cluster", "simulator", "gap")
        if markdown:
            print("| " + " | ".join(header) + " |\n|---|---:|---:|---:|")
            for row in rows:
                print("| " + " | ".join(row) + " |")
        else:
            print(f"  {header[0]:16s} {header[1]:>10s} {header[2]:>10s} {header[3]:>7s}")
            for row in rows:
                print(f"  {row[0]:16s} {row[1]:>10s} {row[2]:>10s} {row[3]:>7s}")


if __name__ == "__main__":
    main()
