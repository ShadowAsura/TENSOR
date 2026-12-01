"""
Compare cluster runs with simulated runs of the same settings.

`deploy.demo --results` writes one JSON file per run (design and seed in the
file). This reruns each in the simulator with the same seed and cluster, and
prints per-design means over seeds side by side.

    python -m experiments.compare_cloud results/aws --latency 0.0002

For runs under faults, pass the same `--scenario` file the runs used.

Use the round-trip time you measured between the VMs for `--latency` (the
simulator's latency is one way, so half the round trip). The cluster must
match: `--l40-nodes` and `--a100-nodes` default to the AWS deployment's 6
and 6, and `--forward-hold` to its 0.1 s.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from experiments.runner import Case, Setup, simulate
from torchsched.scenarios import scenario_argument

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


def simulated(run: dict, setup: Setup, scenario=None) -> dict:
    design = run["design"]
    placement = "beehive" if design == "beehive" else "backfill"
    membership = {"static": "static", "swim": "swim", "registry": "registry"}[
        run.get("membership", "static")
    ]
    case = Case(design, placement, membership, "baseline", None, setup)
    return simulate(case, run["seed"], scenario)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="directory of `deploy.demo --results` files")
    parser.add_argument("--latency", type=float, default=0.0002, help="one-way seconds")
    parser.add_argument("--l40-nodes", type=int, default=6)
    parser.add_argument("--a100-nodes", type=int, default=6)
    parser.add_argument("--arrival-rate", type=float, default=5.0)
    parser.add_argument("--forward-hold", type=float, default=0.1)
    parser.add_argument(
        "--scenario",
        type=scenario_argument,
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

    cloud: dict[str, list[dict]] = defaultdict(list)
    sim: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        setup = Setup(
            jobs=run["jobs"],
            arrival_rate=args.arrival_rate,
            l40_nodes=args.l40_nodes,
            a100_nodes=args.a100_nodes,
            latency=args.latency,
            forward_hold=args.forward_hold,
        )
        key = f"{run['design']}"
        cloud[key].append(run)
        sim[key].append(simulated(run, setup, args.scenario))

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
