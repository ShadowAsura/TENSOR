"""
Turn a serving trace into the file `torch-sweep --workload trace` reads.

The input is `trace.jsonl` of https://huggingface.co/datasets/eth-easl/swissai-serving-trace
(not part of this repository; check its terms before sharing anything made
from it). From the repository root:

    python -m experiments.prepare_trace trace.jsonl trace.tsv

Each output line is `seconds<TAB>billions of parameters<TAB>input tokens<TAB>
output tokens`, in time order, with seconds counted from the first request.
Requests without token counts are dropped, as are those of models whose name
gives no size or one above `--max-billions`.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

# "Llama-3.3-70B-Instruct" is 70; "apertus3-8b-6.3T-sft" is 8.
SIZE = re.compile(r"(\d+(?:\.\d+)?)[bB](?![a-zA-Z0-9])")


def model_billions(name: str) -> float | None:
    found = SIZE.search(name)
    return float(found.group(1)) if found else None


def convert(lines, max_billions: float) -> tuple[list[tuple], Counter]:
    """
    The usable requests in time order, and why the others were dropped.
    """
    rows = []
    dropped: Counter = Counter()
    sizes: dict[str, float | None] = {}
    for line in lines:
        record = json.loads(line)
        tokens_in = record.get("reported_token_input")
        tokens_out = record.get("reported_token_output")
        if not tokens_in or not tokens_out or tokens_in <= 0 or tokens_out <= 0:
            dropped["no token counts"] += 1
            continue
        try:
            at = datetime.fromisoformat(record["created_at"].replace("Z", "+00:00")).timestamp()
        except (KeyError, AttributeError, ValueError):
            dropped["no timestamp"] += 1
            continue
        name = record["model"]
        if name not in sizes:
            sizes[name] = model_billions(name)
        billions = sizes[name]
        if billions is None or billions > max_billions:
            dropped["no usable model size"] += 1
            continue
        rows.append((at, billions, tokens_in, tokens_out))
    rows.sort()
    return rows, dropped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("trace", type=Path, help="the trace's trace.jsonl")
    parser.add_argument("out", type=Path)
    parser.add_argument("--max-billions", type=float, default=200.0,
                        help="drop models larger than this (default 200)")
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8") as lines:
        rows, dropped = convert(lines, args.max_billions)
    if not rows:
        raise SystemExit("error: no usable request in the trace")
    first = rows[0][0]
    with args.out.open("w") as out:
        for at, billions, tokens_in, tokens_out in rows:
            out.write(f"{at - first:.3f}\t{billions:g}\t{tokens_in}\t{tokens_out}\n")
    print(f"wrote {len(rows)} requests to {args.out}; dropped {dict(dropped)}")


if __name__ == "__main__":
    main()
