"""
The data for the report, in one resumable run:

    python -m experiments.report_data results/report_data --trace trace.tsv
    python -m experiments.report_data results/report_data --collect

All runs use SWIM (dynamic membership). The stages, in order:

1. tune: every configuration at 400 and 1600 nodes, 5 seeds.
2. pick: for each size, load and family (a design, flat or in cells), the
   configuration with the lowest mean completion time (`picks.csv`).
3. score: the picks on 30 new seeds. These are the numbers to report.
4. churn: the peer designs' picks again on the score's seeds, with 1%, 5% and
   10% of the nodes crashing once and returning 60 s later. Centralized is left
   out: its coordinator would never be among them. The first stage 4 pass
   gives the smallest size all its seeds and the others 10.
5. large: the 1600-node picks at 3200 nodes on 30 seeds, without tuning there.
6. The remaining churn seeds.

Each configuration is one `torch-sweep` run on one thread, in groups of 5
seeds, and a queue keeps every core busy. A finished one is saved at once, so
running the command again continues where it stopped. `--collect` joins what
has finished into `tune.csv`, `score.csv` and `churn.csv`, and lists the runs
that did not finish in `failed.txt`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

TUNE_NODES = (400, 1600)  # multiples of 20 give the GPU mix exactly
LARGE_NODES = (3200,)
LOADS = (0.9, 1.2, 1.4, 1.6)
PLACEMENTS = ("fastest", "random")
DESIGNS = ("gossip", "periodic", "sampling", "beehive")  # beehive places its own way
RADII = (1, 2, 3, 4, 8, 16)
CELL_SIZES = (8, 16, 32)
INNER = (None, 1, 2, 3)  # None: everyone in a cell is a neighbor; else a ring
CHURN_PERCENT = (1, 5, 10)
DOWNTIME = 60
SEEDS_PER_RUN = 5
SCORE_FIRST_SEED = 100  # apart from the tuning seeds, 0-4
EARLY_CHURN_SEEDS = 10  # above the smallest size, before the large sizes
DURATION, WARMUP = 480, 120

ROOT = Path(__file__).resolve().parent.parent
BUILT = ROOT / "torchsched" / "target" / "release" / "torch-sweep"


def configurations():
    """
    (name, family, torch-sweep arguments, rough relative cost) of every case of
    one cluster. A family is what one pick is made among.
    """
    for placement in PLACEMENTS:
        yield f"centralized-{placement}", "centralized", ["--designs", "centralized", "--placement", placement], 3.0
    for design in DESIGNS:
        # Beehive ignores the placement, so it runs once.
        for placement in PLACEMENTS[:1] if design == "beehive" else PLACEMENTS:
            chosen = ["--placement", placement]
            for radius in RADII:
                yield (
                    f"{design}-{placement}-r{radius}",
                    design,
                    ["--designs", design, *chosen, "--radius", str(radius)],
                    1.0 + radius / 4,
                )
            for size in CELL_SIZES:
                for inner in INNER:
                    shape = (
                        ["--cell-topology", "full"]
                        if inner is None
                        else ["--cell-topology", "ring", "--inner-radius", str(inner)]
                    )
                    yield (
                        f"cells-{design}-{placement}-c{size}-{'full' if inner is None else f'ring{inner}'}",
                        f"cells-{design}",
                        ["--designs", f"cells-{design}", *chosen, "--cell-size", str(size), *shape],
                        1.0 + (size / 4 if inner is None else inner / 2),
                    )


def job(directory: str, nodes: int, load: float, args: list[str], first_seed: int, extra=()):
    return directory + f"/seeds{first_seed}", [
        *args, "--membership", "dynamic", "--nodes", str(nodes), "--load", str(load),
        "--duration", str(DURATION), "--warmup", str(WARMUP),
        "--seeds", str(SEEDS_PER_RUN), "--first-seed", str(first_seed), *extra,
    ]


def tune_jobs(sizes):
    for nodes in sizes:
        group = [
            (cost, job(f"tune/n{nodes}/load{load}/{name}", nodes, load, args, 0))
            for load in LOADS
            for name, _, args, cost in configurations()
        ]
        group.sort(key=lambda entry: -entry[0])  # the slowest first
        yield from (entry for _, entry in group)


def seed_groups(first: int, last: int):
    return range(SCORE_FIRST_SEED + first, SCORE_FIRST_SEED + last, SEEDS_PER_RUN)


def score_jobs(sizes, picks, source, seeds):
    """
    The picks made at `source(nodes)` nodes, run at `nodes`.
    """
    arguments = {name: args for name, _, args, _ in configurations()}
    for first_seed in seed_groups(0, seeds):
        for nodes in sizes:
            for (picked_at, load, _), name in picks.items():
                if picked_at == source(nodes):
                    yield job(f"score/n{nodes}/load{load}/{name}", nodes, load, arguments[name], first_seed)


def churn_jobs(out: Path, sizes, picks, spans):
    """
    `spans(nodes)` is the (first, last) seed offsets to run at a size.
    """
    arguments = {name: args for name, _, args, _ in configurations()}
    for nodes in sizes:
        first, last = spans(nodes)
        for first_seed in seed_groups(first, last):
            for percent in CHURN_PERCENT:
                scenario = out / "scenarios" / f"n{nodes}-f{percent}.json"
                scenario.parent.mkdir(parents=True, exist_ok=True)
                crashes = {
                    "count": round(nodes * percent / 100),
                    "downtime": DOWNTIME,
                    # Inside the measured window, and all back before it ends.
                    "window": [WARMUP, DURATION - DOWNTIME],
                }
                scenario.write_text(json.dumps({"random_crashes": crashes}) + "\n")
                for (picked_at, load, family), name in picks.items():
                    if picked_at == nodes and family != "centralized":
                        yield job(
                            f"churn/f{percent}/n{nodes}/load{load}/{name}", nodes, load,
                            arguments[name], first_seed, ["--scenario", str(scenario)],
                        )


def finished_rows(directory: Path) -> list[dict]:
    if (directory / "FAILED").exists() or not (directory / "rows.csv").exists():
        return []
    with (directory / "rows.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


def pick(out: Path, sizes) -> dict:
    """
    {(nodes, load, family): configuration} by lowest mean completion time, also
    written to picks.csv with what each pick costs.
    """
    picks, table = {}, []
    for nodes in sizes:
        for load in LOADS:
            families: dict[str, list] = {}
            for name, family, _, _ in configurations():
                rows = finished_rows(out / f"tune/n{nodes}/load{load}/{name}/seeds0")
                families.setdefault(family, []).append((name, rows))
            for family, candidates in families.items():
                done = [
                    (mean(float(r["completion_time"]) for r in rows), name, rows)
                    for name, rows in candidates if rows
                ]
                if not done:
                    print(f"no finished configuration of {family} at {nodes} nodes, load {load}")
                    continue
                completion, name, rows = min(done, key=lambda entry: entry[:2])
                picks[nodes, load, family] = name
                table.append({
                    "nodes": nodes, "load": load, "family": family, "configuration": name,
                    **{k: mean(float(r[k]) for r in rows) for k in ("completion_time", "delay", "traffic_bytes")},
                    "candidates": len(candidates), "unfinished": len(candidates) - len(done),
                })
    if table:
        with (out / "picks.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return picks


def wait_for_memory(gigabytes: float = 15.0) -> None:
    """
    Hold a new run back while memory is short: the largest clusters take a few
    gigabytes each, and running out would kill runs (or the terminal).
    """
    meminfo = Path("/proc/meminfo")
    while meminfo.exists():
        free = next(line for line in meminfo.read_text().splitlines() if line.startswith("MemAvailable:"))
        if int(free.split()[1]) >= gigabytes * 1e6:
            return
        time.sleep(10)


def run(binary: Path, out: Path, directory: str, args: list[str], trace: Path, limit: float) -> str:
    done = out / directory
    partial = done.with_name(done.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    command = [str(binary), "--out", str(partial), "--trace", str(trace), "--processes", "1", *args]
    wait_for_memory()
    started = time.time()
    with (partial / "log.txt").open("w") as log:
        log.write(" ".join(command) + "\n")
        log.flush()
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=limit).returncode
            if code < 0:
                # Stopped from outside (Ctrl-C, a closed terminal, the kernel
                # out of memory): left unfinished, so the next start redoes it.
                return f"stopped by signal {-code}, will run again next time: {directory}"
            problem = None if code == 0 else f"failed with exit code {code}"
        except subprocess.TimeoutExpired:
            problem = f"did not finish within {limit:.0f} s"
    took = time.time() - started
    # A run that did not finish is a result too: it is kept, marked, and not
    # tried again (delete the directory to retry).
    (partial / ("FAILED" if problem else "seconds")).write_text(f"{problem or ''} {took:.1f}\n".lstrip())
    partial.rename(done)
    return f"{problem or 'ok'} in {took:.0f} s: {directory}"


def collect(out: Path) -> None:
    failed = [
        f"{marker.parent.relative_to(out)}: {marker.read_text().strip()}"
        for marker in sorted(out.glob("*/**/FAILED"))
        if not marker.parent.name.endswith(".partial")
    ]
    for stage in ("tune", "score", "churn"):
        header, rows = None, []
        for path in sorted((out / stage).glob("**/rows.csv")):
            if path.parent.name.endswith(".partial") or (path.parent / "FAILED").exists():
                continue
            lines = path.read_text().splitlines()
            if header is None:
                header = lines[0]
            elif lines[0] != header:
                raise SystemExit(f"{path} has other columns: two builds wrote these results")
            # Rows do not record the scenario; the directory does.
            prefix = path.relative_to(out / stage).parts[0].lstrip("f") + "," if stage == "churn" else ""
            rows.extend(prefix + line for line in lines[1:])
        if header:
            column = "churn_percent," if stage == "churn" else ""
            (out / f"{stage}.csv").write_text("\n".join([column + header, *rows]) + "\n")
            print(f"{len(rows)} rows in {out / f'{stage}.csv'}")
    (out / "failed.txt").write_text("".join(line + "\n" for line in failed))
    print(f"{len(failed)} configurations did not finish")


def run_stage(title: str, planned, binary: Path, out: Path, options) -> None:
    planned = list(planned)
    left = [(d, a) for d, a in planned if not (out / d).exists()]
    print(f"== {title}: {len(left)} of {len(planned)} to run", flush=True)
    pool = ThreadPoolExecutor(options.parallel)
    futures = [pool.submit(run, binary, out, d, a, options.trace.resolve(), options.limit) for d, a in left]
    try:
        for finished, future in enumerate(as_completed(futures), 1):
            print(f"[{finished}/{len(left)}] {time.strftime('%H:%M')} {future.result()}", flush=True)
    except KeyboardInterrupt:
        print("stopping; run the same command again to continue", flush=True)
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    collect(out)
    if missing := [d for d, _ in planned if not (out / d).exists()]:
        raise SystemExit(f"{len(missing)} runs were stopped; run the same command again")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--tune-nodes", type=int, nargs="+", default=list(TUNE_NODES))
    parser.add_argument("--large-nodes", type=int, nargs="*", default=list(LARGE_NODES))
    parser.add_argument("--score-seeds", type=int, default=30, help="a multiple of 5 (default 30)")
    parser.add_argument("--parallel", type=int, default=os.cpu_count(), help="configurations at once")
    parser.add_argument("--limit", type=float, default=14400, help="seconds per configuration")
    parser.add_argument("--collect", action="store_true", help="only join the finished rows")
    options = parser.parse_args()
    out = options.out.resolve()
    if options.collect:
        return collect(out)
    if options.trace is None:
        parser.error("--trace is required")
    if options.score_seeds < SEEDS_PER_RUN or options.score_seeds % SEEDS_PER_RUN:
        parser.error(f"--score-seeds must be a multiple of {SEEDS_PER_RUN}")
    # A private copy, kept for the whole run: rebuilding the crate meanwhile
    # (or before resuming) must not mix two builds in the results.
    binary = out / "torch-sweep"
    if not binary.exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUILT, binary)
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
        (out / "build.txt").write_text(git("rev-parse", "HEAD") + git("status", "--short") + git("diff"))

    sizes, large = sorted(options.tune_nodes), sorted(options.large_nodes)
    seeds = options.score_seeds
    early = lambda nodes: seeds if nodes == sizes[0] else min(seeds, EARLY_CHURN_SEEDS)
    stage = lambda title, planned: run_stage(title, planned, binary, out, options)
    stage("tune", tune_jobs(sizes))
    picks = pick(out, sizes)
    stage("score", score_jobs(sizes, picks, lambda nodes: nodes, seeds))
    stage("churn", churn_jobs(out, sizes, picks, lambda nodes: (0, early(nodes))))
    if large:
        stage("large", score_jobs(large, picks, lambda nodes: sizes[-1], seeds))
    stage("remaining churn", churn_jobs(out, sizes, picks, lambda nodes: (early(nodes), seeds)))
    print("== done")


if __name__ == "__main__":
    main()
