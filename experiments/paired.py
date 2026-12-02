"""
Paired differences between designs, or between two runs.

A seed gives every case the same jobs, so subtracting two cases seed by seed
removes the noise from some seeds being harder than others. Each difference is
`design - reference`, averaged over seeds with a 95% confidence interval.

`sweep.py` compares every cells-* design with its flat design this way. To
compare two runs of the same designs, for example ring and full cells:

    python -m experiments.paired results/ring results/full
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

from experiments.stats import confidence_interval

METRICS = (
    "delay", "p95_delay", "completion_time", "utilization", "traffic_bytes",
    "messages", "rejected", "lost",
)

# Two rows are comparable only if the workload and environment match.
SAME = (
    "jobs", "arrival_rate", "warmup", "workload", "trace_arrivals", "parallel_speedup", "nodes", "l40_nodes", "a100_nodes",
    "latency", "service_event", "service_status",
)

FIELDS = (
    "design", "reference", "placement", "membership", "sweep", "value", "seeds",
    *(f"{metric}{part}" for metric in METRICS
      for part in ("_reference", "_design", "_diff", "_diff_ci95")),
)


def flat_design(design: str) -> str | None:
    """
    The flat design a cell design runs inside its cells.
    """
    return design.removeprefix("cells-") if design.startswith("cells-") else None


def _cases(rows: Sequence[dict]) -> dict[tuple, dict[int, dict]]:
    """
    Rows by (design, placement, membership, sweep, value), then by seed.
    SWIM and the registry both count as dynamic membership.
    """
    cases: dict[tuple, dict[int, dict]] = {}
    for row in rows:
        membership = "static" if row["membership"] == "static" else "dynamic"
        key = (row["design"], row["placement"], membership, row["sweep"], row["value"])
        cases.setdefault(key, {})[row["seed"]] = row
    return cases


def paired_differences(
    rows: Sequence[dict],
    reference_rows: Sequence[dict] | None = None,
    compare_to: str | None = None,
) -> list[dict]:
    """
    One record per case that has a comparable reference case.

    Within one run (`reference_rows` is None) the reference is `compare_to`
    for every other design, or by default each cell design's flat design.
    Across runs it is the same design in `reference_rows`. A case the
    reference has no row for (a parameter that does not apply to it) is
    compared with the reference's baseline, if the workloads match.
    """
    across = reference_rows is not None
    cases = _cases(rows)
    references = _cases(reference_rows) if across else cases
    records = []
    for (design, placement, membership, sweep, value), by_seed in cases.items():
        reference = design if across else compare_to or flat_design(design)
        if reference is None or (not across and reference == design):
            continue
        match = references.get((reference, placement, membership, sweep, value))
        if match is None:
            match = references.get((reference, placement, membership, "baseline", None))
        if match is None:
            continue
        seeds = sorted(set(by_seed) & set(match))
        if len(seeds) < 2 or any(
            by_seed[s].get(key) != match[s].get(key) for s in seeds for key in SAME
        ):
            continue
        record = {
            "design": design, "reference": reference, "placement": placement,
            "membership": membership, "sweep": sweep, "value": value, "seeds": len(seeds),
        }
        for metric in METRICS:
            center, half = confidence_interval(
                [by_seed[s][metric] - match[s][metric] for s in seeds]
            )
            record[f"{metric}_reference"] = sum(match[s][metric] for s in seeds) / len(seeds)
            record[f"{metric}_design"] = sum(by_seed[s][metric] for s in seeds) / len(seeds)
            record[f"{metric}_diff"] = center
            record[f"{metric}_diff_ci95"] = half
        records.append(record)
    return records


def format_table(records: Sequence[dict]) -> str:
    """
    Delay and traffic differences, one line per record.
    """
    lines = [f"{'design - reference':44s}{'sweep':>20s}{'delay diff (s)':>24s}{'traffic diff (KB)':>26s}"]
    for r in records:
        name = f"{r['design']} - {r['reference']} / {r['placement']} / {r['membership']}"
        sweep = "" if r["sweep"] == "baseline" else f"{r['sweep']}={r['value']}"
        delay = f"{r['delay_diff']:+.3f} +/- {r['delay_diff_ci95']:.3f}"
        traffic = f"{r['traffic_bytes_diff'] / 1000:+,.0f} +/- {r['traffic_bytes_diff_ci95'] / 1000:,.0f}"
        lines.append(f"{name:44s}{sweep:>20s}{delay:>24s}{traffic:>26s}")
    return "\n".join(lines)


def write_paired_csv(path: Path, records: Sequence[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired differences between two sweep runs (run - reference).")
    parser.add_argument("run", type=Path, help="output directory of a sweep")
    parser.add_argument("reference", type=Path, help="output directory to subtract")
    parser.add_argument("--out", type=Path, help="also write the records to this CSV file")
    args = parser.parse_args()
    run, reference = (
        json.loads((path / "results.json").read_text()) for path in (args.run, args.reference)
    )
    if run["config"].get("scenario") != reference["config"].get("scenario"):
        parser.error("the runs used different fault scenarios")
    records = paired_differences(run["rows"], reference["rows"])
    if not records:
        parser.error("no case of the two runs has the same workload on at least two shared seeds")
    if args.out:
        write_paired_csv(args.out, records)
    print(format_table(records))


if __name__ == "__main__":
    main()
