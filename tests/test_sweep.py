"""
Tests for the experiment sweep runner, aggregation, and report files.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import replace
from types import SimpleNamespace

import pytest

from experiments.charts import (
    write_bar_chart,
    write_line_chart,
    write_stacked_percentage_chart,
)
from experiments.compare_with_legacy import run_new
from experiments.runner import (
    ALL_DESIGNS,
    CELL_DESIGNS,
    DESIGNS,
    Setup,
    expand_cases,
    run_cases,
    simulate,
    summarize,
    vary,
)
from experiments.sweep import combine_sweeps, parse_sweep, write_outputs


def tiny_setup():
    return Setup(jobs=8, l40_nodes=1, a100_nodes=1)


def test_sweep_expansion_is_one_factor_at_a_time_and_design_specific():
    cases = expand_cases(
        tiny_setup(),
        placements=["backfill"],
        sweeps={
            "interval": [1.0],
            "max_staleness": [1.0],
            "sample_size": [3],
            "radius": [2],
        },
    )
    assert len(cases) == len(DESIGNS) + 3 + 3 + 1 + 4
    varied = {
        (case.design, case.sweep, case.value)
        for case in cases
        if case.sweep != "baseline"
    }
    assert ("centralized", "interval", 1.0) not in varied
    assert ("global-gossip", "sample_size", 3) not in varied
    assert ("sampling", "sample_size", 3) in varied
    assert ("sampling", "radius", 2) in varied


def test_dynamic_membership_is_swim_for_peers_and_the_registry_for_centralized():
    cases = expand_cases(
        tiny_setup(),
        designs=["centralized", "gossip"],
        placements=["backfill"],
        sweeps={"radius": [2]},
        memberships=["static", "dynamic"],
    )
    assert [(c.design, c.membership, c.sweep) for c in cases] == [
        ("centralized", "static", "baseline"),
        ("centralized", "registry", "baseline"),
        ("gossip", "static", "baseline"),
        ("gossip", "static", "radius"),
        ("gossip", "swim", "baseline"),
        ("gossip", "swim", "radius"),
    ]
    with pytest.raises(ValueError, match="unknown membership"):
        expand_cases(tiny_setup(), memberships=["raft"])


@pytest.mark.parametrize("design", DESIGNS)
def test_dynamic_membership_runs_complete_without_job_heartbeats(design):
    [case] = expand_cases(
        tiny_setup(), designs=[design], placements=["backfill"], memberships=["dynamic"]
    )
    row = simulate(case, 1)
    assert row["completed"] == tiny_setup().jobs
    assert row["membership"] == ("registry" if design == "centralized" else "swim")
    assert row["message_counts"].get("Heartbeat", 0) == 0
    assert row["message_counts"].get("Alive" if design == "centralized" else "Ping", 0) > 0


def test_sweep_parser_normalizes_names_and_integer_parameters():
    assert parse_sweep("max-staleness=1,3.5") == ("max_staleness", [1.0, 3.5])
    assert parse_sweep("sample-size=2,3") == ("sample_size", [2, 3])
    with pytest.raises(argparse.ArgumentTypeError):
        parse_sweep("radius=1.5,2")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_sweep("interval=0.5,0.5")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_sweep("interval=nan,0.5")
    with pytest.raises(ValueError, match="more than once"):
        combine_sweeps([("radius", [1]), ("radius", [2])])


def test_setup_rejects_non_finite_numeric_settings():
    with pytest.raises(ValueError, match="finite"):
        Setup(arrival_rate=float("inf")).validate()


def test_setup_rejects_clusters_that_cannot_run_every_workload_profile():
    with pytest.raises(ValueError, match="cannot run every workload profile"):
        Setup(a100_nodes=0).validate()
    Setup(l40_nodes=0).validate()


def test_zero_staleness_is_a_valid_isolated_gossip_baseline():
    setup = Setup(jobs=8, l40_nodes=1, a100_nodes=1, max_staleness=0.0)
    case = expand_cases(setup, designs=["global-gossip"], placements=["backfill"])[0]
    row = simulate(case, 2)
    assert row["completed"] == setup.jobs


def test_simulation_metrics_are_deterministic_and_internally_consistent():
    case = expand_cases(tiny_setup(), designs=["sampling"], placements=["backfill"])[0]
    first = simulate(case, 3)
    second = simulate(case, 3)
    assert first == second
    assert first["completed"] == tiny_setup().jobs
    assert 0 <= first["delay"] <= first["completion_time"]
    assert 0 <= first["p95_delay"] <= first["p95_completion_time"]
    assert 0 < first["utilization"] <= 1
    assert first["throughput"] == pytest.approx(first["completed"] / first["makespan"])
    assert first["messages"] == sum(first["message_counts"].values())
    assert first["traffic_bytes"] == sum(first["message_bytes"].values())


def test_peer_design_matches_legacy_comparison_runner_for_same_settings():
    args = SimpleNamespace(
        design="global-gossip",
        jobs=8,
        arrival_rate=5.0,
        l40_nodes=1,
        a100_nodes=1,
        latency=0.02,
        interval=0.5,
        max_staleness=3.0,
        retry_interval=0.25,
        radius=1,
        sample_size=2,
        time_limit=10_000.0,
    )
    expected = run_new(2, args, backfill=True)
    case = expand_cases(
        tiny_setup(), designs=["global-gossip"], placements=["backfill"]
    )[0]
    row = simulate(case, 2)
    assert (
        row["delay"],
        row["rejected"],
        row["messages"],
        row["traffic_bytes"],
    ) == expected


def test_run_cases_preserves_case_order_and_summarizes_seed_means():
    cases = expand_cases(
        tiny_setup(), designs=["centralized"], placements=["strict", "backfill"]
    )
    rows = run_cases(cases, first_seed=0, seed_count=2, processes=1)
    assert [row["case_index"] for row in rows] == [0, 0, 1, 1]
    summaries = summarize(rows)
    assert len(summaries) == 2
    for index, summary in enumerate(summaries):
        case_rows = [row for row in rows if row["case_index"] == index]
        assert summary["seeds"] == 2
        assert summary["mean_delay"] == pytest.approx(
            sum(row["delay"] for row in case_rows) / 2
        )
        assert summary["mean_messages"] == pytest.approx(
            sum(row["messages"] for row in case_rows) / 2
        )


def test_charts_are_valid_svg(tmp_path):
    bar = tmp_path / "bar.svg"
    write_bar_chart(bar, [("a", 1.0), ("b", 2.5)], title="bar", unit="s")
    ET.parse(bar)
    line = tmp_path / "line.svg"
    write_line_chart(
        line,
        [("a", [(1.0, 2.0), (2.0, 3.0)]), ("b", [(1.0, 1.0), (2.0, 1.5)])],
        title="line",
        x_label="x",
        y_label="y",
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
    cases = expand_cases(
        tiny_setup(),
        designs=["centralized", "periodic"],
        placements=["backfill"],
        sweeps={"interval": [1.0]},
        memberships=["static", "dynamic"],
    )
    rows = run_cases(cases, first_seed=0, seed_count=2, processes=1)
    summaries = summarize(rows)
    sweeps = {"interval": [1.0]}
    config = {"jobs": tiny_setup().jobs, "sweeps": sweeps}
    write_outputs(tmp_path, rows, summaries, sweeps, config)

    result = json.loads((tmp_path / "results.json").read_text())
    assert len(result["rows"]) == 2 * len(cases)
    assert len(result["summary"]) == len(cases)
    assert (tmp_path / "rows.csv").read_text().startswith("case_index,")
    html = (tmp_path / "index.html").read_text()
    assert "Baseline comparison" in html
    assert "<th>Parameter</th><th>Value</th>" in html
    assert "<td>interval</td><td>1.000</td>" in html
    assert "<th>Membership</th>" in html and "<td>swim</td>" in html
    assert "<td>registry</td>" in html
    assert "membership" in (tmp_path / "summary.csv").read_text().splitlines()[0]
    assert (tmp_path / "charts" / "baseline_delay.svg").exists()
    assert (tmp_path / "charts" / "baseline_traffic_composition.svg").exists()
    assert (tmp_path / "charts" / "sweep_interval_backfill_delay.svg").exists()
    ET.parse(tmp_path / "charts" / "sweep_interval_backfill_delay.svg")


def test_beehive_has_one_distinct_placement_case():
    cases = expand_cases(tiny_setup(), designs=["beehive"], placements=["strict", "backfill"])
    assert len(cases) == 1
    assert cases[0].placement == "beehive"


def test_node_sweep_resizes_the_cluster_and_can_scale_the_load():
    setup = Setup(jobs=100, arrival_rate=5.0, l40_nodes=6, a100_nodes=6)
    bigger = vary(setup, "nodes", 48)
    assert (bigger.l40_nodes, bigger.a100_nodes) == (24, 24)
    assert (bigger.jobs, bigger.arrival_rate) == (100, 5.0)  # load unchanged

    scaled = vary(replace(setup, scale_load=True), "nodes", 48)
    assert (scaled.jobs, scaled.arrival_rate) == (400, 20.0)
    assert vary(setup, "latency", 0.1).latency == 0.1


def test_node_sweep_applies_to_every_design_and_skips_the_baseline_size():
    setup = Setup(jobs=8, l40_nodes=2, a100_nodes=2)
    cases = expand_cases(setup, placements=["backfill"], sweeps={"nodes": [4, 8]})
    swept = [c for c in cases if c.sweep == "nodes"]
    assert {c.design for c in swept} == set(DESIGNS)
    assert {c.value for c in swept} == {8}  # 4 is the baseline
    assert all(c.setup.l40_nodes + c.setup.a100_nodes == 8 for c in swept)


def test_sweep_parser_accepts_scaling_parameters():
    assert parse_sweep("nodes=24,96") == ("nodes", [24, 96])
    assert parse_sweep("arrival-rate=2.5,5") == ("arrival_rate", [2.5, 5.0])
    assert parse_sweep("jobs=100,200") == ("jobs", [100, 200])
    with pytest.raises(argparse.ArgumentTypeError):
        parse_sweep("nodes=24.5")


def test_runs_report_how_many_records_each_node_holds():
    setup = Setup(jobs=8, l40_nodes=3, a100_nodes=3)
    rows = {
        design: simulate(expand_cases(setup, [design], ["backfill"])[0], 0)
        for design in ("centralized", "gossip", "sampling")
    }
    for row in rows.values():
        assert 0 < row["mean_node_state"] <= row["max_node_state"]
    # The coordinator keeps every worker's status, so it holds the most.
    assert rows["centralized"]["max_node_state"] > rows["centralized"]["mean_node_state"]
    # Sampling keeps no standing view, so it holds only its member list.
    assert rows["sampling"]["max_node_state"] == 6
    # Static ring gossip holds the member list plus its neighbors' statuses.
    assert rows["gossip"]["max_node_state"] > rows["sampling"]["max_node_state"]


def test_state_columns_reach_the_summaries_and_csv_fields():
    from experiments.sweep import ROW_FIELDS, SUMMARY_FIELDS

    cases = expand_cases(tiny_setup(), ["gossip"], ["backfill"])
    summary = summarize(run_cases(cases, first_seed=0, seed_count=2))[0]
    for name in ("mean_mean_node_state", "mean_node_state_ci95", "mean_max_node_state", "max_node_state_ci95"):
        assert name in summary and name in SUMMARY_FIELDS
    assert {"mean_node_state", "max_node_state"} <= set(ROW_FIELDS)


# ==================================================
# Cell designs
# ==================================================


def cell_setup(nodes, **changes):
    return Setup(
        jobs=40, arrival_rate=5.0 * nodes / 12, l40_nodes=nodes // 2, a100_nodes=nodes // 2,
        forward_hold=0.1, **changes,
    )


def test_cell_designs_are_opt_in_and_sized_by_cell_size():
    assert not set(CELL_DESIGNS) & set(DESIGNS)
    assert set(CELL_DESIGNS) <= set(ALL_DESIGNS)
    assert cell_setup(96).cells == 12
    assert cell_setup(96, cell_size=96).cells == 1
    assert cell_setup(4).cells == 1  # never fewer than one
    with pytest.raises(ValueError, match="cell_size"):
        replace(tiny_setup(), cell_size=0).validate()
    with pytest.raises(ValueError, match="contacts"):
        replace(tiny_setup(), contacts=0).validate()


def test_cell_sweeps_apply_only_to_cell_designs_and_beehive_has_one_placement():
    cases = expand_cases(
        tiny_setup(),
        designs=["gossip", "cells-gossip", "cells-beehive"],
        placements=["strict", "backfill"],
        sweeps={"cell_size": [2], "contacts": [3], "radius": [2]},
    )
    varied = {(c.design, c.sweep) for c in cases if c.sweep != "baseline"}
    assert ("gossip", "cell_size") not in varied and ("gossip", "contacts") not in varied
    assert {("cells-gossip", "cell_size"), ("cells-beehive", "contacts")} <= varied
    assert ("cells-gossip", "radius") in varied
    assert {c.placement for c in cases if c.design == "cells-beehive"} == {"beehive"}
    assert parse_sweep("cell-size=4,8") == ("cell_size", [4, 8])
    assert parse_sweep("contacts=3,5") == ("contacts", [3, 5])
    with pytest.raises(ValueError, match="unknown design"):
        expand_cases(tiny_setup(), designs=["cells-centralized"])


@pytest.mark.parametrize("membership", ["static", "dynamic"])
@pytest.mark.parametrize("design", CELL_DESIGNS)
def test_cell_designs_complete_every_job(design, membership):
    setup = Setup(jobs=20, l40_nodes=4, a100_nodes=4, cell_size=2)
    case = expand_cases(setup, [design], ["backfill"], memberships=[membership])[0]
    row = simulate(case, 0)
    assert row["completed"] == 20 and row["lost"] == 0


def test_cell_designs_keep_state_flat_as_the_cluster_grows():
    def state(design, nodes):
        case = expand_cases(cell_setup(nodes), [design], ["backfill"])[0]
        return simulate(case, 0)["mean_node_state"]

    small_ring, big_ring = state("gossip", 24), state("gossip", 96)
    small_cells, big_cells = state("cells-gossip", 24), state("cells-gossip", 96)
    assert big_ring > 3 * small_ring  # every node keeps the whole member list
    assert big_cells < 1.5 * small_cells  # a fixed-size cell and a few contacts
    assert big_cells < 0.5 * big_ring


def test_cell_hops_defaults_per_design_and_is_validated():
    setup = tiny_setup()
    assert [setup.hops_in_cell(d) for d in CELL_DESIGNS] == [0, 0, 2, 2]
    assert replace(setup, cell_hops=5).hops_in_cell("cells-gossip") == 5
    with pytest.raises(ValueError, match="cell_hops"):
        replace(setup, cell_hops=-1).validate()
    assert parse_sweep("cell-hops=0,2") == ("cell_hops", [0, 2])


def test_cell_hops_sweep_skips_each_designs_own_default_and_skips_other_designs():
    cases = expand_cases(
        tiny_setup(),
        designs=["gossip", "cells-gossip", "cells-sampling"],
        placements=["backfill"],
        sweeps={"cell_hops": [0, 2, 4]},
    )
    varied = {(c.design, c.value) for c in cases if c.sweep != "baseline"}
    assert varied == {("cells-gossip", 2), ("cells-gossip", 4),
                      ("cells-sampling", 0), ("cells-sampling", 4)}


def test_rows_record_the_hops_a_design_used_and_the_split_state():
    setup = Setup(jobs=8, l40_nodes=3, a100_nodes=3, cell_size=3)
    rows = {
        design: simulate(expand_cases(setup, [design], ["backfill"])[0], 0)
        for design in ("gossip", "cells-gossip", "cells-sampling")
    }
    assert rows["gossip"]["cell_hops"] is None
    assert rows["cells-gossip"]["cell_hops"] == 0 and rows["cells-sampling"]["cell_hops"] == 2
    for row in rows.values():
        parts = (row["mean_node_members"] + row["mean_node_links"] + row["mean_node_statuses"]
                 + row["mean_node_directory"])
        assert parts == pytest.approx(row["mean_node_state"])
    # Sampling keeps no worker status: its records are the node list it samples from.
    assert rows["cells-sampling"]["mean_node_statuses"] == 0
    assert rows["cells-sampling"]["mean_node_members"] > 0
    assert rows["cells-gossip"]["mean_node_statuses"] > 0


def test_global_periodic_pushes_to_everyone_and_costs_more_than_the_ring():
    setup = Setup(jobs=8, l40_nodes=3, a100_nodes=3)
    rows = {
        design: simulate(expand_cases(setup, [design], ["backfill"])[0], 0)
        for design in ("periodic", "global-periodic")
    }
    assert rows["global-periodic"]["mean_node_statuses"] == 5  # every other node
    assert rows["periodic"]["mean_node_statuses"] < 5
    assert rows["global-periodic"]["messages"] > rows["periodic"]["messages"]
