"""
The data for the report, in one resumable run:

    python -m experiments.report_data results/report --trace trace.tsv
    python -m experiments.report_data results/report --collect

All runs use SWIM (dynamic membership). Flat designs see the whole cluster,
cells the whole cell. Above 400 nodes some settings are not tuned (random
placement for gossip and cells-periodic, and cells-periodic intervals of 2 and
5 s), unless they were a pick at a smaller size. The stages, in order of
priority:

1. tune and score, at 200, 400 and then 800 nodes. Tune: every configuration on
   5 seeds. Pick: for each size, load and family (a design, flat or in cells),
   the configuration with the lowest mean completion time (`picks.csv`). Score:
   the picks on 30 new seeds. These are the numbers to report. Each cell
   design's best 32-node configuration (`cells-X-32` in `picks.csv`) is scored
   too, for curves across cluster sizes with the cell size fixed.
2. overload: centralized and flat periodic (at every interval) at 1600 and
   3200 nodes, where they cannot keep up. Runs are cut off soon after the last
   arrival, so read `max_node_busy`, `never_started` and the growth from
   `delay_early` to `delay_late`; completion times cover only finished jobs.
   Flat gossip (not expected to saturate) and 32-node cells run over the same
   short window and seeds, and the cells also over centralized's (`-long`).
3. churn: the peer designs' picks again on the score's seeds, with 1%, 5% and
   10% of the nodes crashing once and returning 60 s later. Centralized is left
   out: its coordinator would never be among them. All seeds at 200 and 400
   nodes and, in this pass, 10 at 800.
4. large: the other families' 800-node picks, the 32-node ones included, at
   1600 and 3200 nodes on 10 seeds, without tuning there.
5. rings: gossip and cells with ring neighbors at 400 nodes, next to the picks
   on the score's seeds.
6. The remaining churn seeds.
7. Flat periodic at 800 nodes: its tuning, score and churn. It takes far longer
   to simulate than everything else, so it goes after all of the above.

The stages share one queue. A run starts as soon as what it depends on is done
(a score needs only its own family's tuning at that size and load), and when
several could start, the earlier stage goes first, so a slow run never leaves
the other cores waiting.

Every run also writes its state over simulated time (`timeline.csv`: waiting
jobs, delay, traffic, busiest node), joined at the end into
`{stage}_timeline.csv`. A run
cut off by `--limit` has no rows but keeps its timeline.

Each configuration is one `tensor-sweep` run on one thread, in groups of seeds,
and a queue keeps every core busy. A finished one is saved at once, so running
the command again continues where it stopped. The rows so far are joined into
one CSV per stage every 10 minutes; `--collect` does it at any time, timelines
included, and lists the runs that did not finish in `failed.txt`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from statistics import mean

NODES = (200, 400, 800)  # multiples of 20 give the GPU mix exactly
LARGE_NODES = (1600, 3200)
LOADS = (0.9, 1.2, 1.4, 1.6)
PLACEMENTS = ("fastest", "random")
CELL_SIZES = (8, 16, 32, 64, 128)
SAMPLE_SIZES = (2, 4, 8)  # sampling: the node itself and one fewer others
PROBE_COUNTS = (2, 4, 8)  # beehive: other nodes asked
INTERVALS = (0.5, 1, 2, 5)  # periodic
STALENESS = 6  # periodic records expire after this many intervals
RUMOR_DELAYS = (0.01, 0.1)  # gossip
SMALL_WORLDS = tuple((k, p) for k in (10, 20, 32) for p in (0.1, 0.3))  # flat beehive
CHURN_PERCENT = (1, 5, 10)
DOWNTIME = 60
SEEDS_PER_RUN = 5
TUNE_GROUPS = ((0, 2), (2, 3))  # (first seed, seeds): two runs at once per case
SCORE_FIRST_SEED = 100  # apart from the tuning seeds, 0-4
EARLY_CHURN_SEEDS = 10  # at the largest tuned size, before the large sizes
DURATION, WARMUP = 120, 40
# Simulated seconds between timeline lines (`timeline.csv` in every run).
SAMPLE, OVERLOAD_SAMPLE = 2, 1
# (duration, warmup, time limit, seeds) where a design cannot keep up: centralized
# is cheap to simulate; flat periodic sends n * (n - 1) messages every interval.
OVERLOAD = {"centralized": (120, 40, 240, 5), "periodic": (30, 10, 40, 2)}
OVERLOAD_REFERENCES = ("cells-periodic-fastest-i0.5-c32", "cells-gossip-fastest-d0.01-c32")
OVERLOAD_AT_ONCE = 4  # a 3200-node flat run takes several gigabytes
RING_NODES = 400
# Cells of this size are also scored at every size (family `cells-X-32`: the
# best tuned configuration among those), for curves with the cell size fixed.
FIXED_CELL = 32
# (size, family) that waits for everything else: by far the slowest to simulate.
LAST = (800, "periodic")
COLLECT_EVERY = 600  # wall-clock seconds between joins of the rows so far
# Configurations that did poorly at every smaller size are tried up to here, and
# above it only if one of them was picked.
WEAK_UP_TO = 400
STAGES = ("tune", "score", "overload", "churn", "large", "rings")

ROOT = Path(__file__).resolve().parent.parent
BUILT = ROOT / "tensorsched" / "target" / "release" / "tensor-sweep"


def configurations():
    """
    (name, family, tensor-sweep arguments, rough relative cost) of every case of
    one cluster. A family is what one pick is made among.
    """

    def both(design: str, name: str, args: list[str], cost: float):
        """The flat design, then one case per cell size."""
        yield f"{design}-{name}", design, ["--designs", design, *args], cost
        for size in CELL_SIZES:
            yield (
                f"cells-{design}-{name}-c{size}",
                f"cells-{design}",
                ["--designs", f"cells-{design}", *args, "--cell-size", str(size)],
                cost / 10,
            )

    yield "centralized", "centralized", ["--designs", "centralized"], 1.0
    for placement in PLACEMENTS:
        for delay in RUMOR_DELAYS:
            args = ["--placement", placement, "--rumor-delay", str(delay)]
            yield from both("gossip", f"{placement}-d{delay}", args, 100.0)
        for interval in INTERVALS:
            args = [
                "--placement", placement, "--interval", str(interval),
                "--max-staleness", str(STALENESS * interval),
            ]
            yield from both("periodic", f"{placement}-i{interval}", args, 300.0 / interval)
    for size in SAMPLE_SIZES:
        yield from both("sampling", f"fastest-s{size}", ["--sample-size", str(size)], 20.0)
    # Beehive places its own way. Only the flat design has a small world to tune.
    for probes in PROBE_COUNTS:
        count = ["--probe-count", str(probes)]
        for k, p in SMALL_WORLDS:
            args = ["--designs", "beehive", "--beehive-k", str(k), "--rewire", str(p), *count]
            yield f"beehive-k{k}-p{p}-q{probes}", "beehive", args, 20.0
        for size in CELL_SIZES:
            args = ["--designs", "cells-beehive", "--cell-size", str(size), *count]
            yield f"cells-beehive-q{probes}-c{size}", "cells-beehive", args, 2.0


def weak(args: list[str]) -> bool:
    """
    Whether a configuration is one that smaller sizes showed to do poorly. Flat
    periodic keeps every placement and interval.
    """
    value = {flag: args[i + 1] for i, flag in enumerate(args[:-1]) if flag.startswith("--")}
    design = value["--designs"]
    random = value.get("--placement") == "random"
    if design in ("gossip", "cells-gossip"):
        return random
    return design == "cells-periodic" and (random or float(value["--interval"]) >= 2)


def configurations_at(nodes: int, picked=()):
    """
    The configurations tuned at a size; `picked` names those picked at smaller
    ones, which stay in.
    """
    return [
        case for case in configurations()
        if nodes <= WEAK_UP_TO or case[0] in picked or not weak(case[2])
    ]


def arguments() -> dict[str, list[str]]:
    return {name: args for name, _, args, _ in configurations()}


def job(
    directory, nodes, load, args, first_seed, extra=(), *,
    seeds=SEEDS_PER_RUN, duration=DURATION, warmup=WARMUP, sample=SAMPLE,
):
    return f"{directory}/seeds{first_seed}", [
        *args, "--membership", "dynamic", "--nodes", str(nodes), "--load", str(load),
        "--duration", str(duration), "--warmup", str(warmup),
        "--seeds", str(seeds), "--first-seed", str(first_seed),
        "--sample-interval", str(sample), "--allow-unfinished", *extra,
    ]


def tune_jobs(nodes: int, load: float, case):
    name, _, args, _ = case
    for first_seed, seeds in TUNE_GROUPS:
        yield job(f"tune/n{nodes}/load{load}/{name}", nodes, load, args, first_seed, seeds=seeds)


def seed_groups(first: int, last: int):
    return range(SCORE_FIRST_SEED + first, SCORE_FIRST_SEED + last, SEEDS_PER_RUN)


def score_jobs(stage: str, nodes: int, load: float, name: str, seeds: int):
    args = arguments()[name]
    for first_seed in seed_groups(0, seeds):
        yield job(f"{stage}/n{nodes}/load{load}/{name}", nodes, load, args, first_seed)


def overload_jobs(sizes, loads):
    args = arguments()

    def periodic(name: str, interval) -> tuple[str, list[str]]:
        # Placement does not matter to whether it keeps up.
        return f"{name}-i{interval}", [
            "--designs", "periodic", "--interval", str(interval), "--max-staleness", str(STALENESS * interval),
        ]

    cases = {
        "centralized": [("centralized", args["centralized"])]
        # Cells over the same window and seeds, under names of their own.
        + [(f"{name}-long", args[name]) for name in OVERLOAD_REFERENCES],
        "periodic": [periodic("periodic-fastest", i) for i in INTERVALS]
        + [(f"gossip-fastest-d{d}", args[f"gossip-fastest-d{d}"]) for d in RUMOR_DELAYS]
        # The same short window in cells, which keep up: the cluster is still
        # filling then, so delay grows from early to late in any design.
        + [(name, args[name]) for name in OVERLOAD_REFERENCES],
    }
    for nodes in sizes:
        for load in loads:
            for family, (duration, warmup, limit, seeds) in OVERLOAD.items():
                for name, case in cases[family]:
                    yield job(
                        f"overload/n{nodes}/load{load}/{name}", nodes, load, case, 0,
                        ["--time-limit", str(limit)], seeds=seeds, duration=duration, warmup=warmup,
                        sample=OVERLOAD_SAMPLE,
                    )


def churn_jobs(out: Path, nodes: int, load: float, name: str, first: int, last: int):
    """
    The seed offsets `first` to `last`, at every churn percentage.
    """
    args = arguments()[name]
    for first_seed in seed_groups(first, last):
        for percent in CHURN_PERCENT:
            scenario = out / "scenarios" / f"n{nodes}-f{percent}.json"
            if not scenario.exists():
                scenario.parent.mkdir(parents=True, exist_ok=True)
                crashes = {
                    "count": round(nodes * percent / 100),
                    "downtime": DOWNTIME,
                    # Inside the measured window, and all back before it ends.
                    "window": [WARMUP, DURATION - DOWNTIME],
                }
                scenario.write_text(json.dumps({"random_crashes": crashes}) + "\n")
            yield job(
                f"churn/f{percent}/n{nodes}/load{load}/{name}", nodes, load,
                args, first_seed, ["--scenario", str(scenario)],
            )


def ring_jobs(load: float, family: str, name: str, nodes: int, seeds: int):
    """
    A pick again with ring neighbors. A ring changes whom gossip sends to, not
    what it sees; with periodic it also limits the view.
    """
    if family == "gossip":
        variants = [(f"ring{r}", ["--flat-topology", "ring", "--radius", str(r)]) for r in (1, 4)]
    elif family == "cells-gossip":
        # Each node still sees its whole cell, so no extra hop in it.
        variants = [("ring1", ["--cell-topology", "ring", "--inner-radius", "1", "--cell-hops", "0"])]
    elif family == "cells-periodic":
        variants = [("ring1", ["--cell-topology", "ring", "--inner-radius", "1"])]
    else:
        return
    args = arguments()[name]
    for first_seed in seed_groups(0, seeds):
        for shape, extra in variants:
            yield job(f"rings/n{nodes}/load{load}/{name}-{shape}", nodes, load, args, first_seed, extra)


def finished_rows(directory: Path) -> list[dict]:
    if (directory / "FAILED").exists() or not (directory / "rows.csv").exists():
        return []
    with (directory / "rows.csv").open(newline="") as handle:
        return list(csv.DictReader(handle))


class Picks:
    """
    {(nodes, load, family): configuration} by lowest mean completion time, made
    as soon as a family's tuning is done and also written to picks.csv with what
    each pick costs. A configuration that left jobs unfinished (not just lost)
    comes after every one that did not, since its completion time leaves them
    out.
    """

    def __init__(self, out: Path, sizes, loads):
        self.out, self.sizes, self.loads = out, sizes, loads
        self.chosen: dict[tuple, str] = {}
        self.table: dict[tuple, dict] = {}
        self.decided: set[tuple] = set()  # also those with nothing to pick
        families = list(dict.fromkeys(family for _, family, _, _ in configurations()))
        self.families = families + [f"{f}-{FIXED_CELL}" for f in families if f.startswith("cells-")]

    def smaller(self, nodes: int) -> set[str]:
        return {
            name for (picked_at, _, family), name in self.chosen.items()
            if picked_at < nodes and not family.endswith(f"-{FIXED_CELL}")
        }

    def waits_for_smaller(self, nodes: int, family: str) -> bool:
        """
        Whether which configurations are tuned still depends on a smaller size.
        """
        family = family.removesuffix(f"-{FIXED_CELL}")
        if nodes <= WEAK_UP_TO or not any(f == family and weak(a) for _, f, a, _ in configurations()):
            return False
        return any(
            (size, load, family) not in self.decided
            for size in self.sizes if size < nodes
            for load in self.loads
        )

    def update(self) -> None:
        changed = False
        for nodes in self.sizes:  # smallest first, which larger ones depend on
            for load in self.loads:
                for family in self.families:
                    if (nodes, load, family) not in self.decided and not self.waits_for_smaller(nodes, family):
                        changed |= self.decide(nodes, load, family)
        if changed:
            self.write()

    def decide(self, nodes: int, load: float, family: str) -> bool:
        of = family.removesuffix(f"-{FIXED_CELL}")
        cases = [c for c in configurations_at(nodes, self.smaller(nodes)) if c[1] == of]
        if of != family:
            cases = [c for c in cases if c[2][c[2].index("--cell-size") + 1] == str(FIXED_CELL)]
        jobs = [(case[0], [d for d, _ in tune_jobs(nodes, load, case)]) for case in cases]
        if not all((self.out / d).exists() for _, groups in jobs for d in groups):
            return False
        self.decided.add((nodes, load, family))
        done = []
        for name, groups in jobs:
            parts = [finished_rows(self.out / d) for d in groups]
            rows = [r for part in parts for r in part]
            if not all(parts) or not all(r["completion_time"] for r in rows):
                continue
            left = sum(int(r["jobs"]) - int(r["completed"]) - int(r["lost"]) for r in rows)
            done.append((left > 0, mean(float(r["completion_time"]) for r in rows), name, rows, left))
        if not done:
            print(f"no finished configuration of {family} at {nodes} nodes, load {load}")
            return False
        _, _, name, rows, left = min(done, key=lambda entry: entry[:3])
        self.chosen[nodes, load, family] = name
        self.table[nodes, load, family] = {
            "nodes": nodes, "load": load, "family": family, "configuration": name,
            **{k: mean(float(r[k]) for r in rows) for k in ("completion_time", "delay", "traffic_bytes")},
            "unfinished_jobs": left,
            "candidates": len(cases), "failed_candidates": len(cases) - len(done),
        }
        return True

    def write(self) -> None:
        rows = [self.table[key] for key in sorted(self.table)]
        with (self.out / "picks.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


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


def collect_timelines(out: Path, stage: str) -> None:
    """
    `{stage}_timeline.csv`: every run's timeline, the cut-off ones too, with the
    run's directory (its configuration, and churn's percentage) in front.
    """
    paths = [
        path for path in sorted((out / stage).glob("**/timeline.csv"))
        if not path.parent.name.endswith(".partial")
    ]
    if not paths:
        return
    header = None
    with (out / f"{stage}_timeline.csv").open("w") as joined:
        for path in paths:
            run_name = path.parent.relative_to(out / stage)
            # A run killed mid-write leaves a last line without its newline.
            lines = [line for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]
            if not lines:
                continue
            if header is None:
                header = lines[0]
                joined.write("run," + header)
            elif lines[0] != header:
                raise SystemExit(f"{path} has other columns: two builds wrote these results")
            joined.writelines(f"{run_name},{line}" for line in lines[1:])


def collect(out: Path, timelines: bool = True) -> None:
    failed = [
        f"{marker.parent.relative_to(out)}: {marker.read_text().strip()}"
        for marker in sorted(out.glob("*/**/FAILED"))
        if not marker.parent.name.endswith(".partial")
    ]
    for stage in STAGES:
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
    # Timelines are large: not joined while runs are being handed out.
    for stage in STAGES if timelines else ():
        collect_timelines(out, stage)
    (out / "failed.txt").write_text("".join(line + "\n" for line in failed))
    print(f"{len(failed)} configurations did not finish")


def plan(out: Path, picks: Picks, options) -> list[tuple]:
    """
    Every run whose dependencies are done, as (priority, title, directory,
    arguments). Smaller priorities go first.
    """
    sizes, large = picks.sizes, sorted(options.large_nodes)
    loads, large_loads = picks.loads, options.large_loads or picks.loads
    seeds = options.score_seeds
    early = lambda nodes: seeds if nodes < sizes[-1] else min(seeds, EARLY_CHURN_SEEDS)
    planned = []

    def add(priority, title, jobs, of=None):
        """`of` is the (size, family) the jobs belong to."""
        if of == LAST:
            priority = (9, *priority)  # in the same order among themselves
        planned.extend((priority, title, directory, args) for directory, args in jobs)

    for rank, nodes in enumerate(sizes):
        # The slowest configurations first.
        for case in sorted(configurations_at(nodes, picks.smaller(nodes)), key=lambda c: -c[3]):
            for load in loads:
                add((0, rank, 0), f"tune {nodes}", tune_jobs(nodes, load, case), of=(nodes, case[1]))
    for (nodes, load, family), name in picks.chosen.items():
        rank = sizes.index(nodes)
        of = (nodes, family)
        add((0, rank, 1), f"score {nodes}", score_jobs("score", nodes, load, name, seeds), of=of)
        if family != "centralized" and not family.endswith(f"-{FIXED_CELL}"):
            add((2,), "churn", churn_jobs(out, nodes, load, name, 0, early(nodes)), of=of)
            add((5,), "remaining churn", churn_jobs(out, nodes, load, name, early(nodes), seeds), of=of)
        if nodes == sizes[-1] and load in large_loads and family not in OVERLOAD:
            for size in large:
                add((3,), "large", score_jobs("large", size, load, name, options.large_seeds))
        if nodes == RING_NODES:
            add((4,), "rings", ring_jobs(load, family, name, nodes, seeds))
    if large:
        add((1,), "overload", overload_jobs(large, large_loads))
    # A fixed-size pick is often the pick too: the same runs, listed once.
    once: dict[str, tuple] = {}
    for task in sorted(planned, key=lambda task: task[0]):
        once.setdefault(task[2], task)
    return list(once.values())


def run_all(binary: Path, out: Path, picks: Picks, options) -> None:
    pool = ThreadPoolExecutor(options.parallel)
    running: dict = {}  # future -> (title, directory)
    started: set[str] = set()  # a run stopped from outside waits for the next start
    finished = 0
    collected = time.time()
    try:
        while True:
            picks.update()
            planned = plan(out, picks, options)
            overloaded = sum(title == "overload" for title, _ in running.values())
            for _, title, directory, args in planned:
                if len(running) >= options.parallel:
                    break
                if directory in started or (out / directory).exists():
                    continue
                if title == "overload":
                    if overloaded >= OVERLOAD_AT_ONCE:
                        continue
                    overloaded += 1
                started.add(directory)
                future = pool.submit(run, binary, out, directory, args, options.trace.resolve(), options.limit)
                running[future] = (title, directory)
            if not running:
                break
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                title, _ = running.pop(future)
                finished += 1
                left = sum(not (out / d).exists() for _, _, d, _ in planned)
                print(f"[{finished} done, {left} ready or running] {time.strftime('%H:%M')} {future.result()}", flush=True)
            # Now and then, so that finished results can be read meanwhile.
            if time.time() - collected > COLLECT_EVERY:
                collect(out, timelines=False)
                collected = time.time()
    except KeyboardInterrupt:
        print("stopping; run the same command again to continue", flush=True)
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    picks.update()
    collect(out)
    if missing := [d for _, _, d, _ in plan(out, picks, options) if not (out / d).exists()]:
        raise SystemExit(f"{len(missing)} runs were stopped; run the same command again")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--nodes", type=int, nargs="+", default=list(NODES), help="sizes to tune and score")
    parser.add_argument("--large-nodes", type=int, nargs="*", default=list(LARGE_NODES))
    parser.add_argument("--loads", type=float, nargs="+", default=list(LOADS))
    parser.add_argument("--large-loads", type=float, nargs="+", help="loads at the large sizes (default: --loads)")
    parser.add_argument("--score-seeds", type=int, default=30, help="a multiple of 5 (default 30)")
    parser.add_argument("--large-seeds", type=int, default=10, help="a multiple of 5 (default 10)")
    parser.add_argument("--parallel", type=int, default=os.cpu_count(), help="configurations at once")
    parser.add_argument("--limit", type=float, default=14400, help="wall-clock seconds per configuration")
    parser.add_argument("--collect", action="store_true", help="only join the finished rows")
    options = parser.parse_args()
    out = options.out.resolve()
    if options.collect:
        return collect(out)
    if options.trace is None:
        parser.error("--trace is required")
    for seeds in (options.score_seeds, options.large_seeds):
        if seeds < SEEDS_PER_RUN or seeds % SEEDS_PER_RUN:
            parser.error(f"seed counts must be multiples of {SEEDS_PER_RUN}")
    # A private copy, kept for the whole run: rebuilding the crate meanwhile
    # (or before resuming) must not mix two builds in the results.
    binary = out / "tensor-sweep"
    # A run started before the project was renamed keeps its own build.
    if (out / "torch-sweep").exists():
        binary = out / "torch-sweep"
    if not binary.exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BUILT, binary)
        git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
        (out / "build.txt").write_text(git("rev-parse", "HEAD") + git("status", "--short") + git("diff"))

    picks = Picks(out, sorted(options.nodes), options.loads)
    run_all(binary, out, picks, options)
    print("== done")


if __name__ == "__main__":
    main()
