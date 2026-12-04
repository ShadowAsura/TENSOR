"""
Tests for the experiment report: statistics, summaries, output files, and the
driver around the Rust `tensor-sweep` binary (skipped when it is not built).
"""

import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from experiments.charts import (
    write_bar_chart,
    write_line_chart,
    write_stacked_percentage_chart,
)
from experiments.stats import (
    CASE_KEYS,
    ROW_FIELDS,
    SUMMARY_FIELDS,
    SUMMARY_METRICS,
    applicable_designs,
    confidence_interval,
    percentile,
    summarize,
    sweeps_in,
)
from experiments import prepare_trace
from experiments.paired import paired_differences
from experiments.sweep import find_binary, write_outputs

ROOT = Path(__file__).resolve().parent.parent


def make_row(case_index, design, seed, *, sweep="baseline", value=None, membership="static",
             delay=1.0):
    row = {key: 1 for key in ROW_FIELDS}
    row.update(
        case_index=case_index, design=design, placement="backfill", membership=membership,
        sweep=sweep, value=value, seed=seed, delay=delay,
        completion_time=delay + 1, utilization=0.5, interval=0.5, cell_size=8, contacts=5, cell_hops=None,
        message_counts={"Ping": 3, "StatusPush": 2}, message_bytes={"Ping": 30, "StatusPush": 40},
    )
    return row


def sample_rows():
    rows = []
    for seed in range(3):
        rows.append(make_row(0, "centralized", seed, membership="registry", delay=1.0 + seed))
        rows.append(make_row(1, "gossip", seed, delay=2.0 + seed))
        rows.append(make_row(2, "gossip", seed, sweep="interval", value=1.0, delay=3.0 + seed))
    return rows


def test_confidence_interval_is_the_mean_and_normal_half_width():
    center, half = confidence_interval([1.0, 2.0, 3.0, 4.0])
    assert center == 2.5
    assert half == pytest.approx(1.959964 * 1.2909944 / 2, rel=1e-5)
    assert confidence_interval([5.0]) == (5.0, 0.0)
    with pytest.raises(ValueError):
        confidence_interval([])


def test_percentile_interpolates_without_mutating():
    values = [4.0, 1.0, 3.0, 2.0]
    assert percentile(values, 50) == 2.5
    assert percentile(values, 0) == 1.0 and percentile(values, 100) == 4.0
    assert values == [4.0, 1.0, 3.0, 2.0]
    with pytest.raises(ValueError):
        percentile([], 50)


def test_summarize_averages_seeds_within_each_case():
    summaries = summarize(sample_rows())
    assert [s["case_index"] for s in summaries] == [0, 1, 2]
    gossip = summaries[1]
    assert gossip["seeds"] == 3
    assert gossip["mean_delay"] == pytest.approx(3.0)
    assert gossip["delay_ci95"] > 0
    assert gossip["mean_message_counts"] == {"Ping": 3, "StatusPush": 2}
    assert summaries[2]["sweep"] == "interval" and summaries[2]["value"] == 1.0
    for key in CASE_KEYS:
        assert key in gossip


def test_summary_columns_are_all_produced_by_summarize():
    summary = summarize(sample_rows())[0]
    for metric in SUMMARY_METRICS:
        assert f"mean_{metric}" in summary and f"{metric}_ci95" in summary
    assert set(SUMMARY_FIELDS) <= set(summary)
    assert {"mean_node_state", "max_node_state"} <= set(ROW_FIELDS)


def test_sweeps_and_applicability_come_from_the_rows():
    rows = sample_rows()
    assert sweeps_in(rows) == {"interval": [1.0]}
    assert applicable_designs(summarize(rows), "interval") == {"gossip"}


def test_charts_are_valid_svg(tmp_path):
    bar = tmp_path / "bar.svg"
    write_bar_chart(bar, [("a", 1.0), ("b", 2.5)], title="bar", unit="s")
    ET.parse(bar)
    line = tmp_path / "line.svg"
    write_line_chart(
        line,
        [("a", [(1.0, 2.0), (2.0, 3.0)]), ("b", [(1.0, 1.0), (2.0, 1.5)])],
        title="line", x_label="x", y_label="y",
    )
    ET.parse(line)
    stacked = tmp_path / "stacked.svg"
    write_stacked_percentage_chart(
        stacked,
        [("a", [("x", 75.0), ("y", 25.0)]), ("b", [("x", 50.0), ("y", 50.0)])],
        title="stacked",
    )
    ET.parse(stacked)


def test_write_outputs_creates_machine_readable_results_and_report(tmp_path):
    rows = sample_rows()
    summaries = summarize(rows)
    sweeps = sweeps_in(rows)
    write_outputs(tmp_path, rows, summaries, sweeps, {"jobs": 8, "sweeps": sweeps})

    result = json.loads((tmp_path / "results.json").read_text())
    assert set(result) == {"config", "rows", "summary"}
    assert len(result["rows"]) == len(rows) and len(result["summary"]) == 3
    with (tmp_path / "rows.csv").open() as handle:
        assert next(csv.reader(handle)) == list(ROW_FIELDS)
    with (tmp_path / "summary.csv").open() as handle:
        assert next(csv.reader(handle)) == list(SUMMARY_FIELDS)
    html = (tmp_path / "index.html").read_text()
    assert "Baseline comparison" in html
    assert "<th>Parameter</th><th>Value</th>" in html
    assert "<td>interval</td><td>1.000</td>" in html
    assert "<td>registry</td>" in html
    charts = tmp_path / "charts"
    assert (charts / "baseline_delay.svg").exists()
    assert (charts / "baseline_traffic_composition.svg").exists()
    ET.parse(charts / "sweep_interval_backfill_delay.svg")
    # centralized has no interval sweep rows, so it is not charted
    assert "centralized" not in (charts / "sweep_interval_backfill_delay.svg").read_text()


@pytest.mark.skipif(find_binary() is None, reason="tensor-sweep is not built")
def test_driver_runs_the_real_binary_on_a_tiny_sweep(tmp_path):
    out = tmp_path / "out"
    trace = tmp_path / "trace.tsv"  # made up: 8B, 32B and 70B requests a second apart
    trace.write_text("".join(f"{i}\t{(8, 32, 70)[i % 3]}\t400\t100\n" for i in range(3000)))
    result = subprocess.run(
        [
            sys.executable, "-m", "experiments.sweep", "--out", str(out),
            "--designs", "centralized", "periodic", "--placement", "backfill",
            "--membership", "dynamic", "--seeds", "2", "--trace", str(trace),
            "--load", "0.5", "--duration", "5", "--nodes", "6", "--sweep", "interval=1",
        ],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "periodic / backfill / swim" in result.stdout
    data = json.loads((out / "results.json").read_text())
    assert data["config"]["sweeps"] == {"interval": [1.0]}
    assert data["config"]["memberships"] == ["dynamic"]
    assert len(data["rows"]) == 2 * len(data["summary"])
    with (out / "summary.csv").open() as handle:
        assert next(csv.reader(handle)) == list(SUMMARY_FIELDS)
    assert (out / "index.html").exists()
    assert (out / "charts" / "baseline_delay.svg").exists()
    assert not (out / "rows.json").exists()


def paired_rows(design, delays, membership="static", **extra):
    rows = []
    for seed, delay in enumerate(delays):
        row = make_row(0, design, seed, membership=membership, delay=delay)
        row.update(lost=0, **extra)
        rows.append(row)
    return rows


def test_paired_differences_subtract_seed_by_seed():
    # Seeds differ a lot from each other, but the gap between designs does not.
    rows = paired_rows("gossip", [1.0, 5.0, 9.0]) + paired_rows("cells-gossip", [0.5, 4.5, 8.5])
    (record,) = paired_differences(rows)
    assert (record["design"], record["reference"], record["seeds"]) == ("cells-gossip", "gossip", 3)
    assert record["delay_diff"] == -0.5 and record["delay_diff_ci95"] == 0.0
    assert (record["delay_reference"], record["delay_design"]) == (5.0, 4.5)


def test_paired_differences_need_the_same_workload():
    rows = paired_rows("gossip", [1.0, 2.0]) + paired_rows("cells-gossip", [1.0, 2.0], jobs=2)
    assert paired_differences(rows) == []


def test_paired_differences_against_a_chosen_design_and_across_runs():
    rows = paired_rows("centralized", [1.0, 2.0], membership="registry")
    rows += paired_rows("gossip", [3.0, 4.0], membership="swim")
    (record,) = paired_differences(rows, compare_to="centralized")
    assert (record["design"], record["membership"], record["delay_diff"]) == ("gossip", "dynamic", 2.0)
    ring, full = paired_rows("cells-gossip", [3.0, 4.0]), paired_rows("cells-gossip", [2.0, 2.0])
    (record,) = paired_differences(ring, full)
    assert (record["reference"], record["delay_diff"]) == ("cells-gossip", 1.5)


def test_prepare_trace_keeps_sized_requests_in_time_order():
    def record(at, model, tokens_in=10, tokens_out=5):
        return json.dumps({"created_at": at, "model": model, "reported_token_input": tokens_in,
                           "reported_token_output": tokens_out})

    rows, dropped = prepare_trace.convert([
        record("2025-01-01T00:00:02.000Z", "meta-llama/Llama-3.3-70B-Instruct"),
        record("2025-01-01T00:00:01.000Z", "swissai/apertus3-8b-6.3T-sft"),
        record("2025-01-01T00:00:03.000Z", "some-model"),
        record("2025-01-01T00:00:04.000Z", "Llama-405B"),
        record("2025-01-01T00:00:05.000Z", "Qwen3-32B", tokens_out=-1),
        record("\\N", "Qwen3-32B"),
    ], max_billions=200)
    assert [row[1] for row in rows] == [8.0, 70.0]
    assert dropped == {"no usable model size": 2, "no token counts": 1, "no timestamp": 1}
