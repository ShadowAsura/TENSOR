//! Experiment runner: case expansion, setup validation, rows and metrics.

mod common;

use common::trace_file;
use tensor::experiments::runner::*;
use tensor::experiments::timeline::{Timeline, TIMELINE_FIELDS};
use tensor::runtime::sim::Simulator;
use tensor::scenarios::from_json;

/// The fixture trace at half load on the default cluster.
fn base() -> Setup {
    Setup { trace: trace_file(), load: 0.5, duration: 10.0, ..Setup::default() }
}

fn tiny() -> Setup {
    Setup { nodes: 6, ..base() }
}

fn sweeps(items: &[(&str, &[f64])]) -> Vec<(String, Vec<f64>)> {
    items.iter().map(|(n, v)| (n.to_string(), v.to_vec())).collect()
}

fn one(setup: &Setup, design: &str, membership: &str) -> Case {
    expand_cases(setup, &[design], &["backfill"], &[], &[membership]).unwrap().remove(0)
}

#[test]
fn sweep_expansion_is_one_factor_at_a_time_and_design_specific() {
    let cases = expand_cases(
        &tiny(),
        &DESIGNS,
        &["backfill"],
        &sweeps(&[("interval", &[1.0]), ("max_staleness", &[1.0]), ("sample_size", &[3.0]), ("radius", &[2.0])]),
        &["static"],
    )
    .unwrap();
    // interval and staleness: periodic; sample size: sampling; radius: three.
    assert_eq!(cases.len(), DESIGNS.len() + 1 + 1 + 1 + 3);
    let varied: Vec<(String, String, f64)> = cases
        .iter()
        .filter(|c| c.sweep != "baseline")
        .map(|c| (c.design.clone(), c.sweep.clone(), c.value.unwrap().as_f64()))
        .collect();
    let has = |d: &str, s: &str, v: f64| varied.iter().any(|(a, b, c)| a == d && b == s && *c == v);
    assert!(!has("centralized", "interval", 1.0));
    assert!(!has("gossip", "sample_size", 3.0));
    assert!(!has("gossip", "interval", 1.0));
    assert!(has("sampling", "sample_size", 3.0));
    assert!(has("sampling", "radius", 2.0));
}

#[test]
fn dynamic_membership_is_swim_for_peers_and_the_registry_for_centralized() {
    let cases = expand_cases(
        &tiny(),
        &["centralized", "gossip"],
        &["backfill"],
        &sweeps(&[("radius", &[2.0])]),
        &["static", "dynamic"],
    )
    .unwrap();
    let got: Vec<(&str, &str, &str)> =
        cases.iter().map(|c| (c.design.as_str(), c.membership.as_str(), c.sweep.as_str())).collect();
    assert_eq!(
        got,
        vec![
            ("centralized", "static", "baseline"),
            ("centralized", "registry", "baseline"),
            ("gossip", "static", "baseline"),
            ("gossip", "static", "radius"),
            ("gossip", "swim", "baseline"),
            ("gossip", "swim", "radius"),
        ]
    );
    assert!(expand_cases(&tiny(), &DESIGNS, &["strict"], &[], &["raft"]).unwrap_err().contains("unknown membership"));
}

#[test]
fn dynamic_membership_runs_complete_without_job_heartbeats() {
    for design in DESIGNS {
        let row = simulate(&one(&tiny(), design, "dynamic"), 1, None).unwrap();
        assert_eq!(row.completed, row.jobs, "{design}");
        assert_eq!(row.membership, if design == "centralized" { "registry" } else { "swim" });
        assert_eq!(row.message_counts.get("Heartbeat").copied().unwrap_or(0), 0, "{design}");
        let probe = if design == "centralized" { "Alive" } else { "Ping" };
        assert!(row.message_counts.get(probe).copied().unwrap_or(0) > 0, "{design}");
    }
}

#[test]
fn delay_runs_to_the_first_start_whether_or_not_the_scheduler_hears_of_it() {
    let lost = from_json(r#"{"losses": [{"probability": 1.0, "kinds": ["StartReply"]}]}"#).unwrap();
    for design in ["centralized", "gossip"] {
        let case = one(&tiny(), design, "static");
        let plain = simulate(&case, 1, None).unwrap();
        let row = simulate(&case, 1, Some(&lost)).unwrap();
        assert_eq!(row.completed, row.jobs, "{design}");
        assert!((row.delay - plain.delay).abs() < 1e-9, "{design}: {} against {}", row.delay, plain.delay);
    }
}

#[test]
fn sweep_parameter_names() {
    assert_eq!(sweep_parameter("max-staleness"), Some("max_staleness"));
    assert_eq!(sweep_parameter("staleness"), Some("max_staleness"));
    assert!(is_integer_parameter("sample_size") && !is_integer_parameter("interval"));
    assert_eq!(sweep_parameter("cell-hops"), Some("cell_hops"));
    assert_eq!(sweep_parameter("bogus"), None);
}

#[test]
fn setup_validation() {
    tiny().validate().unwrap();
    let bad = Setup { latency: f64::INFINITY, ..tiny() };
    assert!(bad.validate().unwrap_err().contains("finite"));
    for missing in [Setup { trace: String::new(), ..tiny() }, Setup { load: 0.0, ..tiny() }] {
        assert!(missing.validate().unwrap_err().contains("needs a trace file"));
    }
    assert!(Setup { cell_size: 0, ..tiny() }.validate().unwrap_err().contains("cell_size"));
    assert!(Setup { contacts: 0, ..tiny() }.validate().unwrap_err().contains("contacts"));
}

#[test]
fn zero_staleness_is_a_valid_isolated_periodic_baseline() {
    let setup = Setup { max_staleness: 0.0, ..tiny() };
    let row = simulate(&one(&setup, "periodic", "static"), 2, None).unwrap();
    assert_eq!(row.completed, row.jobs);
}

#[test]
fn simulation_metrics_are_deterministic_and_internally_consistent() {
    let case = one(&tiny(), "sampling", "static");
    let first = simulate(&case, 3, None).unwrap();
    let second = simulate(&case, 3, None).unwrap();
    assert_eq!(first.to_json(), second.to_json());
    assert_eq!(first.completed, first.jobs);
    assert!(0.0 <= first.delay && first.delay <= first.completion_time);
    assert!(0.0 <= first.p95_delay && first.p95_delay <= first.p95_completion_time);
    assert!(0.0 < first.utilization && first.utilization <= 1.0);
    assert!((first.throughput - first.completed as f64 / first.makespan).abs() < 1e-9);
    assert_eq!(first.messages, first.message_counts.values().sum::<u64>());
    assert_eq!(first.traffic_bytes, first.message_bytes.values().sum::<u64>());
}

#[test]
fn run_cases_preserves_case_order_and_summarizes_seed_means() {
    let cases = expand_cases(&tiny(), &["centralized"], &["strict", "backfill"], &[], &["static"]).unwrap();
    let rows = run_cases(&cases, 0, 2, 1, None).unwrap();
    assert_eq!(rows.iter().map(|r| r.case_index).collect::<Vec<_>>(), vec![0, 0, 1, 1]);
    let parallel = run_cases(&cases, 0, 2, 4, None).unwrap();
    assert_eq!(
        rows.iter().map(|r| r.to_json()).collect::<Vec<_>>(),
        parallel.iter().map(|r| r.to_json()).collect::<Vec<_>>()
    );
    let summaries = summarize(&rows);
    assert_eq!(summaries.len(), 2);
    for (index, s) in summaries.iter().enumerate() {
        let case_rows: Vec<_> = rows.iter().filter(|r| r.case_index == index).collect();
        assert_eq!(s.seeds, 2);
        let mean = case_rows.iter().map(|r| r.delay).sum::<f64>() / 2.0;
        assert!((s.means["delay"] - mean).abs() < 1e-9);
    }
}

#[test]
fn beehive_has_one_distinct_placement_case() {
    let cases = expand_cases(&tiny(), &["beehive"], &["strict", "backfill"], &[], &["static"]).unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].placement, "beehive");
}

#[test]
fn a_sweep_changes_only_its_own_setting() {
    let setup = base();
    assert_eq!(vary(&setup, "nodes", 48.0), Setup { nodes: 48, ..setup.clone() });
    assert_eq!(vary(&setup, "load", 0.9), Setup { load: 0.9, ..setup.clone() });
    assert_eq!(vary(&setup, "latency", 0.1).latency, 0.1);
}

#[test]
fn node_sweep_applies_to_every_design_and_skips_the_baseline_size() {
    let setup = Setup { nodes: 4, ..base() };
    let cases = expand_cases(&setup, &DESIGNS, &["backfill"], &sweeps(&[("nodes", &[4.0, 8.0])]), &["static"]).unwrap();
    let swept: Vec<_> = cases.iter().filter(|c| c.sweep == "nodes").collect();
    let mut designs: Vec<&str> = swept.iter().map(|c| c.design.as_str()).collect();
    designs.sort();
    let mut all = DESIGNS.to_vec();
    all.sort();
    assert_eq!(designs, all);
    assert!(swept.iter().all(|c| c.value.unwrap().as_f64() == 8.0 && c.setup.nodes == 8));
}

#[test]
fn runs_report_how_many_records_each_node_holds() {
    let setup = Setup { nodes: 6, ..base() };
    let row = |d: &str| simulate(&one(&setup, d, "static"), 0, None).unwrap();
    let (central, gossip, sampling) = (row("centralized"), row("gossip"), row("sampling"));
    for r in [&central, &gossip, &sampling] {
        assert!(0.0 < r.mean_node_state && r.mean_node_state <= r.max_node_state as f64);
    }
    assert!(central.max_node_state as f64 > central.mean_node_state);
    assert_eq!(sampling.max_node_state, 6);
    assert!(gossip.max_node_state > sampling.max_node_state);
}

fn cell_setup(nodes: usize) -> Setup {
    Setup { nodes, forward_hold: 0.1, ..base() }
}

#[test]
fn cell_designs_are_opt_in_and_sized_by_cell_size() {
    assert!(CELL_DESIGNS.iter().all(|d| !DESIGNS.contains(d) && ALL_DESIGNS.contains(d)));
    assert_eq!(cell_setup(96).cells(), 12);
    assert_eq!(Setup { cell_size: 96, ..cell_setup(96) }.cells(), 1);
    assert_eq!(cell_setup(4).cells(), 1);
}

#[test]
fn cell_sweeps_apply_only_to_cell_designs_and_beehive_has_one_placement() {
    let cases = expand_cases(
        &tiny(),
        &["gossip", "cells-gossip", "cells-beehive"],
        &["strict", "backfill"],
        &sweeps(&[("cell_size", &[2.0]), ("contacts", &[3.0]), ("radius", &[2.0])]),
        &["static"],
    )
    .unwrap();
    let varied: Vec<(&str, &str)> =
        cases.iter().filter(|c| c.sweep != "baseline").map(|c| (c.design.as_str(), c.sweep.as_str())).collect();
    assert!(!varied.contains(&("gossip", "cell_size")) && !varied.contains(&("gossip", "contacts")));
    assert!(varied.contains(&("cells-gossip", "cell_size")) && varied.contains(&("cells-beehive", "contacts")));
    assert!(varied.contains(&("cells-gossip", "radius")));
    assert!(cases.iter().filter(|c| c.design == "cells-beehive").all(|c| c.placement == "beehive"));
    assert!(expand_cases(&tiny(), &["cells-centralized"], &["strict"], &[], &["static"])
        .unwrap_err()
        .contains("unknown design"));
}

#[test]
fn cell_designs_complete_every_job() {
    for membership in ["static", "dynamic"] {
        for design in CELL_DESIGNS {
            let setup = Setup { nodes: 8, cell_size: 2, ..base() };
            let row = simulate(&one(&setup, design, membership), 0, None).unwrap();
            assert_eq!((row.completed, row.lost), (row.jobs, 0), "{design} {membership}");
        }
    }
}

#[test]
fn cell_designs_keep_state_flat_as_the_cluster_grows() {
    let state = |d: &str, n: usize| simulate(&one(&cell_setup(n), d, "static"), 0, None).unwrap().mean_node_state;
    let (small_ring, big_ring) = (state("gossip", 24), state("gossip", 96));
    let (small_cells, big_cells) = (state("cells-gossip", 24), state("cells-gossip", 96));
    assert!(big_ring > 3.0 * small_ring);
    assert!(big_cells < 1.5 * small_cells);
    assert!(big_cells < 0.5 * big_ring);
}

#[test]
fn cell_hops_defaults_per_design_and_sweep_skips_own_default() {
    let setup = tiny();
    let hops: Vec<usize> = CELL_DESIGNS.iter().map(|d| setup.hops_in_cell(d)).collect();
    assert_eq!(hops, vec![0, 0, 2, 2]);
    assert_eq!(Setup { cell_hops: Some(5), ..setup.clone() }.hops_in_cell("cells-gossip"), 5);
    let cases = expand_cases(
        &setup,
        &["gossip", "cells-gossip", "cells-sampling"],
        &["backfill"],
        &sweeps(&[("cell_hops", &[0.0, 2.0, 4.0])]),
        &["static"],
    )
    .unwrap();
    let mut varied: Vec<(String, i64)> = cases
        .iter()
        .filter(|c| c.sweep != "baseline")
        .map(|c| (c.design.clone(), c.value.unwrap().as_f64() as i64))
        .collect();
    varied.sort();
    assert_eq!(
        varied,
        vec![
            ("cells-gossip".to_string(), 2),
            ("cells-gossip".to_string(), 4),
            ("cells-sampling".to_string(), 0),
            ("cells-sampling".to_string(), 4)
        ]
    );
}

#[test]
fn rows_record_the_hops_a_design_used_and_the_split_state() {
    let setup = Setup { nodes: 6, cell_size: 3, ..base() };
    let row = |d: &str| simulate(&one(&setup, d, "static"), 0, None).unwrap();
    let (gossip, cg, cs) = (row("gossip"), row("cells-gossip"), row("cells-sampling"));
    assert_eq!(gossip.cell_hops, None);
    assert_eq!((cg.cell_hops, cs.cell_hops), (Some(0), Some(2)));
    for r in [&gossip, &cg, &cs] {
        let parts = r.mean_node_members + r.mean_node_links + r.mean_node_statuses + r.mean_node_directory;
        assert!((parts - r.mean_node_state).abs() < 1e-9);
    }
    assert_eq!(cs.mean_node_statuses, 0.0);
    assert!(cs.mean_node_members > 0.0);
    assert!(cg.mean_node_statuses > 0.0);
}

#[test]
fn csv_has_the_report_columns_and_json_the_row_names() {
    let row = simulate(&one(&tiny(), "centralized", "static"), 0, None).unwrap();
    let csv = rows_to_csv(&[row.clone()]);
    let header = csv.lines().next().unwrap();
    assert!(header.starts_with("case_index,design,placement,membership,sweep,value,seed,jobs,"));
    assert!(header.ends_with("mean_node_statuses,mean_node_directory,max_node_directory"));
    assert_eq!(csv.lines().nth(1).unwrap().split(',').count(), ROW_FIELDS.len());
    let json = row.to_json();
    let ordered = |values: [f64; 7]| values.windows(2).all(|pair| pair[0] <= pair[1]);
    assert!(ordered([row.min_delay, row.p25_delay, row.p50_delay, row.p75_delay, row.p95_delay, row.p99_delay, row.max_delay]));
    assert!(ordered([
        row.min_completion_time,
        row.p25_completion_time,
        row.p50_completion_time,
        row.p75_completion_time,
        row.p95_completion_time,
        row.p99_completion_time,
        row.max_completion_time,
    ]));
    for key in ["message_counts", "message_bytes", "lost", "interrupted", "p95_completion_time", "completion_time_long", "parallel_speedup"] {
        assert!(json.get(key).is_some(), "{key}");
    }
}

#[test]
fn flat_designs_see_everyone_unless_given_a_ring() {
    let setup = Setup { nodes: 12, ..base() };
    let row = |setup: &Setup, d: &str| simulate(&one(setup, d, "static"), 0, None).unwrap();
    let ring = Setup { flat_topology: "ring".into(), ..setup.clone() };
    // Periodic only hears from its neighbors; gossip's news is passed on.
    assert_eq!(row(&setup, "periodic").mean_node_statuses, 11.0);
    assert!(row(&ring, "periodic").mean_node_statuses < 11.0);
    assert_eq!(row(&setup, "gossip").mean_node_statuses, 11.0);
    assert_eq!(row(&ring, "gossip").mean_node_statuses, 11.0);
}

#[test]
fn overloaded_runs_are_reported_when_asked_for() {
    // Each message takes a second, so nothing keeps up.
    let slow = Setup { service_event: 1.0, time_limit: 20.0, ..tiny() };
    assert!(simulate(&one(&slow, "centralized", "static"), 0, None).is_err());
    let row = simulate(&one(&Setup { allow_unfinished: true, ..slow }, "centralized", "static"), 0, None).unwrap();
    assert!(row.lost > 0 && row.never_started > 0);
    let (early, late) = (row.delay_early.unwrap(), row.delay_late.unwrap());
    assert!(early > 1.0 && late > 0.0);
}

/// The timeline's lines as column-to-text maps.
fn timeline_lines(path: &std::path::Path) -> Vec<std::collections::BTreeMap<&'static str, String>> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    assert_eq!(lines.next().unwrap(), TIMELINE_FIELDS.join(","));
    lines
        .map(|line| {
            let values: Vec<&str> = line.split(',').collect();
            assert_eq!(values.len(), TIMELINE_FIELDS.len(), "{line}");
            TIMELINE_FIELDS.iter().copied().zip(values.iter().map(|v| v.to_string())).collect()
        })
        .collect()
}

#[test]
fn a_timeline_changes_no_result_and_adds_up_to_it() {
    let path = std::env::temp_dir().join(format!("tensor-timeline-{}.csv", std::process::id()));
    for (design, membership) in [("centralized", "dynamic"), ("gossip", "dynamic"), ("periodic", "static")] {
        let case = one(&tiny(), design, membership);
        let plain = simulate(&case, 3, None).unwrap();
        let timeline = Timeline::create(&path, 2.0).unwrap();
        let sampled = simulate_sampled(&case, 3, None, Some(&timeline)).unwrap();
        assert_eq!(plain.to_json(), sampled.to_json(), "{design}");
        let lines = timeline_lines(&path);
        let number = |line: usize, name: &str| lines[line][name].parse::<f64>().unwrap();
        let sum = |name: &str| (0..lines.len()).map(|i| number(i, name)).sum::<f64>();
        let last = lines.len() - 1;
        assert_eq!(sum("started") as usize, plain.jobs);
        assert_eq!(sum("completed") as usize, plain.completed);
        assert_eq!(sum("rejected") as usize, plain.rejected);
        assert_eq!(sum("messages") as u64, plain.messages);
        assert_eq!(sum("traffic_bytes") as u64, plain.traffic_bytes);
        assert_eq!(number(last, "arrived_total") as usize, plain.jobs);
        assert_eq!(number(last, "waiting"), 0.0);
        assert!((sum("seconds") - number(last, "time")).abs() < 1e-6);
    }
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn a_timeline_shows_a_run_falling_behind() {
    let path = std::env::temp_dir().join(format!("tensor-behind-{}.csv", std::process::id()));
    let slow = Setup { service_event: 1.0, time_limit: 20.0, allow_unfinished: true, ..tiny() };
    let timeline = Timeline::create(&path, 4.0).unwrap();
    let row = simulate_sampled(&one(&slow, "centralized", "static"), 0, None, Some(&timeline)).unwrap();
    let lines = timeline_lines(&path);
    assert_eq!(lines.len(), 5);
    let last = lines.last().unwrap();
    assert!(last["waiting"].parse::<usize>().unwrap() > 0);
    assert!(last["arrived_total"].parse::<usize>().unwrap() == row.jobs);
    assert!(lines.iter().any(|l| l["max_node_busy"].parse::<f64>().unwrap() > 0.9));
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn beehive_asks_as_many_nodes_as_its_probe_count() {
    let setup = Setup { nodes: 24, load: 3.0, duration: 20.0, ..base() };
    let probes = |count| {
        let case = one(&Setup { probe_count: count, ..setup.clone() }, "beehive", "dynamic");
        let row = simulate(&case, 1, None).unwrap();
        assert_eq!(row.probe_count, count);
        row.message_counts.get("ReserveRequest").copied().unwrap_or(0)
    };
    let (few, many) = (probes(1), probes(8));
    assert!(few > 0 && many > few, "{few} {many}");
    assert!(Setup { probe_count: 0, ..setup }.validate().is_err());
}

#[test]
fn static_ring_is_hashed_not_grouped_by_gpu_type() {
    let setup = Setup { nodes: 24, ..base() };
    let case = one(&setup, "gossip", "static");
    let nodes = build_nodes(&case, 3).unwrap().nodes;
    let order = tensor::topology::ring_order(nodes.iter().map(|n| n.node_id()), 3);
    for node in &nodes {
        let at = order.iter().position(|&id| id == node.node_id()).unwrap();
        for next in [order[(at + 1) % order.len()], order[(at + order.len() - 1) % order.len()]] {
            assert!(node.membership.neighbors().contains(&next), "{} lacks {next}", node.node_id());
        }
    }
}

/// 48 nodes in cells of about 12, each cell a ring inside.
fn ringed_cells() -> Setup {
    Setup { nodes: 48, cell_size: 12, cell_topology: "ring".into(), duration: 3.0, ..base() }
}

#[test]
fn a_ring_inside_cells_narrows_neighborhoods_but_not_membership() {
    let setup = ringed_cells();
    for membership in ["static", "dynamic"] {
        let built = build_nodes(&one(&setup, "cells-gossip", membership), 3).unwrap();
        let mut sim = Simulator::new(built.nodes, setup.latency, 3, None);
        sim.run(Some(3.0), false);
        let cell = |id| tensor::topology::cell_of(id, setup.cells(), 3).unwrap();
        for node in sim.nodes.values() {
            let me = node.node_id();
            let mates: Vec<_> = sim.nodes.keys().copied().filter(|&n| cell(n) == cell(me)).collect();
            let near = node.membership.neighbors();
            let order = tensor::topology::ring_order(mates.iter().copied(), 3);
            let at = order.iter().position(|&n| n == me).unwrap();
            assert!(near.contains(&order[(at + 1) % order.len()]), "{membership} {me}");
            assert!(near.iter().all(|&n| cell(n) == cell(me) && n != me), "{membership} {me}");
            assert!(mates.iter().all(|n| node.membership.live().contains(n)), "{membership} {me}");
        }
        let degrees: usize = sim.nodes.values().map(|n| n.membership.neighbors().len()).sum();
        let full: usize = sim.nodes.values().map(|n| n.membership.live().len() - 1).sum();
        assert!(degrees < full / 2, "{membership}: {degrees} of {full}");
    }
}

#[test]
fn cell_designs_complete_every_job_with_a_ring_inside() {
    for design in CELL_DESIGNS {
        for membership in ["static", "dynamic"] {
            let row = simulate(&one(&ringed_cells(), design, membership), 1, None).unwrap();
            assert_eq!(row.completed, row.jobs, "{design} {membership}");
            assert_eq!((row.cell_topology.as_deref(), row.inner_radius), (Some("ring"), Some(1)));
        }
    }
}

#[test]
fn a_single_ringed_cell_still_reaches_its_only_fitting_node() {
    // One cell, so there is nowhere to cross to. A 500B model fits only the
    // one B200 node of twenty, which most nodes do not neighbor.
    let path = std::env::temp_dir().join(format!("tensor-huge-{}.tsv", std::process::id()));
    let lines: String = (0..100).map(|i| format!("{i}\t500\t100\t100\n")).collect();
    std::fs::write(&path, lines).unwrap();
    let setup = Setup {
        trace: path.to_str().unwrap().into(),
        nodes: 20,
        load: 0.3,
        duration: 90.0,
        cell_size: 100,
        cell_topology: "ring".into(),
        ..Setup::default()
    };
    assert_eq!((setup.cells(), fleet_counts(20)[5]), (1, 1));
    for design in CELL_DESIGNS {
        for seed in 0..3 {
            let row = simulate(&one(&setup, design, "static"), seed, None).unwrap();
            assert!(row.jobs >= 5);
            assert_eq!(row.completed, row.jobs, "{design} {seed}");
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_ring_inside_changes_the_default_hops_and_can_be_swept() {
    let full = Setup { cell_topology: "full".into(), ..ringed_cells() };
    for (design, flat, ringed) in
        [("cells-gossip", 0, 1), ("cells-periodic", 0, 1), ("cells-sampling", 2, 2), ("cells-beehive", 2, 2)]
    {
        assert_eq!((full.hops_in_cell(design), ringed_cells().hops_in_cell(design)), (flat, ringed), "{design}");
    }
    assert_eq!(Setup { cell_hops: Some(0), ..ringed_cells() }.hops_in_cell("cells-gossip"), 0);
    let row = simulate(&one(&full, "cells-gossip", "static"), 0, None).unwrap();
    assert_eq!((row.cell_topology.as_deref(), row.inner_radius), (Some("full"), None));
    let flat = simulate(&one(&full, "gossip", "static"), 0, None).unwrap();
    assert_eq!((flat.cell_topology, flat.inner_radius), (None, None));
    let swept = expand_cases(
        &ringed_cells(),
        &["gossip", "cells-gossip"],
        &["backfill"],
        &sweeps(&[("inner_radius", &[2.0])]),
        &["static"],
    )
    .unwrap();
    assert_eq!(swept.len(), 3);
    assert_eq!(swept[2].setup.inner_radius, 2);
    assert!(Setup { cell_topology: "star".into(), ..full.clone() }.validate().is_err());
    assert!(Setup { inner_radius: 0, ..full }.validate().is_err());
}

#[test]
fn the_load_sets_arrivals_for_every_cluster_size() {
    let setup = Setup { duration: 60.0, ..base() };
    let cases = expand_cases(&setup, &["gossip"], &["backfill"], &sweeps(&[("nodes", &[48.0]), ("load", &[0.25])]), &["static"])
        .unwrap();
    let jobs: Vec<f64> = cases.iter().map(|c| simulate(c, 0, None).unwrap().jobs as f64).collect();
    // Four times the nodes, four times the jobs; half the load, half of them.
    assert!((jobs[1] / jobs[0] - 4.0).abs() < 0.2, "{jobs:?}");
    assert!((jobs[2] / jobs[0] - 0.5).abs() < 0.05, "{jobs:?}");
    for gone in ["arrival_rate", "jobs"] {
        assert!(expand_cases(&setup, &["gossip"], &["backfill"], &sweeps(&[(gone, &[2.0])]), &["static"]).is_err());
    }
    assert!(Setup { warmup: 60.0, ..setup }.validate().is_err());
}

#[test]
fn warmup_leaves_early_jobs_out_and_measures_the_steady_window() {
    let setup = Setup { load: 0.7, duration: 60.0, nodes: 24, ..base() };
    let run = |warmup: f64| {
        let setup = Setup { warmup, ..setup.clone() };
        let case = expand_cases(&setup, &["gossip"], &["backfill"], &[], &["static"]).unwrap().remove(0);
        simulate(&case, 0, None).unwrap()
    };
    let (whole, trimmed) = (run(0.0), run(30.0));
    assert_eq!((whole.completed, whole.measured), (whole.jobs, whole.jobs));
    assert_eq!(trimmed.completed, whole.completed);
    assert!(trimmed.measured > 0 && trimmed.measured < whole.measured * 2 / 3);
    // Without the empty start and the drain, the GPUs are busier.
    assert!(trimmed.utilization > whole.utilization);
}

#[test]
fn fleet_cluster_splits_nodes_by_share() {
    assert_eq!(fleet_counts(100), [25, 25, 20, 15, 10, 5]);
    assert_eq!(fleet_counts(384), [96, 96, 77, 58, 38, 19]);
    assert_eq!(fleet_counts(12).iter().sum::<usize>(), 12);
    let specs = fleet_cluster(100);
    assert_eq!(specs.len(), 100);
    assert!(specs.iter().all(|s| s.gpu_count() == 8));
}

#[test]
fn a_trace_runs_on_every_placement_and_records_its_replay() {
    let path = std::env::temp_dir().join(format!("tensor-trace-{}.tsv", std::process::id()));
    let lines: String = (0..20_000).map(|i| format!("{i}\t{}\t400\t100\n", [8, 32, 70][i % 3])).collect();
    std::fs::write(&path, lines).unwrap();
    let setup = Setup {
        trace: path.to_str().unwrap().into(),
        nodes: 24,
        load: 0.5,
        duration: 20.0,
        warmup: 5.0,
        ..Setup::default()
    };
    let cases = expand_cases(&setup, &["centralized", "gossip", "beehive"], &["backfill", "fastest"], &[], &["static"])
        .unwrap();
    for case in &cases {
        let row = simulate(case, 1, None).unwrap();
        assert_eq!((row.nodes, row.completed), (24, row.jobs), "{}", case.design);
        assert_eq!(row.trace_arrivals, "poisson");
        assert!(row.completion_time > row.delay && row.utilization > 0.0 && row.utilization <= 1.0);
    }
    let full = Setup { trace_arrivals: "full".into(), warmup: 0.0, time_limit: 1000.0, ..setup };
    let row = simulate(&expand_cases(&full, &["centralized"], &["backfill"], &[], &["static"]).unwrap()[0], 1, None)
        .unwrap();
    assert_eq!((row.jobs, row.completed), (20_000, 20_000));
    assert!((row.arrival_rate * row.duration - 20_000.0).abs() < 1e-6);
    std::fs::remove_file(path).unwrap();
}
