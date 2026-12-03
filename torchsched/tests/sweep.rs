//! Sweeps end to end (including Sia and fault scenarios), plus checks that the
//! CSV columns equal `ROW_FIELDS` in experiments/stats.py.

mod common;

use common::trace_file;
use torch::experiments::runner::*;
use torch::scenarios::from_json;

fn tiny() -> Setup {
    Setup { nodes: 6, trace: trace_file(), load: 0.5, duration: 5.0, ..Setup::default() }
}

fn case(setup: &Setup, design: &str, placement: &str, membership: &str) -> Case {
    expand_cases(setup, &[design], &[placement], &[], &[membership]).unwrap().remove(0)
}

/// The names in a top-level tuple `NAME = ( ... )` of experiments/stats.py,
/// with each `*OTHER,` line expanded.
fn report_tuple(name: &str) -> Vec<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../experiments/stats.py");
    let text = std::fs::read_to_string(path).unwrap();
    let start = text.find(&format!("\n{name} = (")).unwrap_or_else(|| panic!("{name} not found"));
    let body = &text[start..];
    let body = &body[..body.find("\n)").unwrap()];
    let mut names = Vec::new();
    for line in body.lines().filter_map(|l| l.trim().strip_suffix(',')) {
        if let Some(other) = line.strip_prefix('*') {
            names.extend(report_tuple(other));
        } else if let Some(quoted) = line.strip_prefix('"').and_then(|l| l.strip_suffix('"')) {
            names.push(quoted.to_string());
        }
    }
    names
}

#[test]
fn row_fields_equal_the_report_row_fields_in_order() {
    let fields = report_tuple("ROW_FIELDS");
    assert!(fields.len() > 40);
    assert_eq!(ROW_FIELDS.iter().map(|s| s.to_string()).collect::<Vec<_>>(), fields);
}

#[test]
fn csv_header_and_json_cover_every_report_row_field() {
    let fields = report_tuple("ROW_FIELDS");
    let row = simulate(&case(&tiny(), "centralized", "backfill", "static"), 0, None).unwrap();
    let csv = rows_to_csv(&[row.clone()]);
    assert_eq!(csv.lines().next().unwrap(), fields.join(","));
    let json = row.to_json();
    for field in &fields {
        assert!(json.get(field.as_str()).is_some(), "row json lacks {field}");
    }
    assert_eq!(csv.lines().nth(1).unwrap().split(',').count(), fields.len());
}

#[test]
fn summary_metrics_equal_the_report_summary_metrics() {
    assert_eq!(report_tuple("SUMMARY_METRICS"), SUMMARY_METRICS);
    let rows = run_cases(&expand_cases(&tiny(), &["gossip"], &["backfill"], &[], &["static"]).unwrap(), 0, 2, 1, None)
        .unwrap();
    let s = &summarize(&rows)[0];
    for name in ["mean_node_state", "max_node_state", "lost", "interrupted", "mean_node_directory"] {
        assert!(s.means.contains_key(name), "{name}");
    }
}

#[test]
fn sia_runs_complete_every_job_for_every_peer_design_and_are_deterministic() {
    let setup = tiny();
    for design in ["centralized", "gossip", "periodic", "sampling"] {
        let cases = expand_cases(&setup, &[design], &["sia"], &[], &["static"]).unwrap();
        assert_eq!(cases.len(), 1, "{design}");
        assert_eq!(cases[0].placement, "sia");
        let first = simulate(&cases[0], 7, None).unwrap();
        assert_eq!(first.completed, first.jobs, "{design}");
        assert_eq!(first.to_json(), simulate(&cases[0], 7, None).unwrap().to_json(), "{design}");
        assert!(0.0 < first.utilization && first.utilization <= 1.0);
    }
}

#[test]
fn sia_is_selectable_by_the_both_and_all_placement_sets() {
    assert!(PLACEMENTS.contains(&"sia") && !BOTH_PLACEMENTS.contains(&"sia"));
    let cases = expand_cases(&tiny(), &["centralized"], &PLACEMENTS, &[], &["static"]).unwrap();
    assert_eq!(cases.iter().map(|c| c.placement.as_str()).collect::<Vec<_>>(), vec!["strict", "backfill", "sia", "fastest", "random"]);
    assert!(expand_cases(&tiny(), &["centralized"], &["nonsense"], &[], &["static"]).is_err());
}

#[test]
fn global_periodic_pushes_to_everyone_and_costs_more_than_the_ring() {
    let setup = tiny();
    let run = |d: &str| simulate(&case(&setup, d, "backfill", "static"), 0, None).unwrap();
    let (ring, all) = (run("periodic"), run("global-periodic"));
    assert_eq!(all.mean_node_statuses, 5.0);
    assert!(ring.mean_node_statuses < 5.0);
    assert!(all.messages > ring.messages);
}

#[test]
fn every_job_is_completed_or_lost_under_each_fault_scenario() {
    let scenarios = [
        ("crash", r#"{"random_crashes": {"count": 2}}"#),
        ("crash-restart", r#"{"random_crashes": {"count": 2, "downtime": 5}}"#),
        ("loss", r#"{"losses": [{"probability": 0.1}]}"#),
        ("partition", r#"{"partitions": [{"nodes": ["t4-1", "a100-1"], "at": 3, "heal_at": 10}]}"#),
        ("named-crash", r#"{"crashes": [{"node": "a100-1", "at": 2, "restart_at": 7}]}"#),
    ];
    let setup = Setup { nodes: 12, duration: 12.0, time_limit: 2000.0, ..tiny() };
    let c = case(&setup, "gossip", "backfill", "static");
    for (name, text) in scenarios {
        let scenario = from_json(text).unwrap();
        let clean = simulate(&c, 3, None).unwrap();
        assert_eq!((clean.completed, clean.lost, clean.interrupted), (clean.jobs, 0, 0), "{name}");
        let faulty = simulate(&c, 3, Some(&scenario)).unwrap();
        assert_eq!(faulty.completed + faulty.lost, clean.jobs, "{name}");
        assert_eq!(faulty.to_json(), simulate(&c, 3, Some(&scenario)).unwrap().to_json(), "{name} determinism");
    }
}

#[test]
fn setup_validation_error_cases() {
    let bad = |s: Setup| s.validate().unwrap_err();
    for (setup, text) in [
        (Setup { latency: f64::NAN, ..tiny() }, "finite"),
        (Setup { interval: f64::INFINITY, ..tiny() }, "finite"),
        (Setup { trace: String::new(), ..tiny() }, "needs a trace file"),
    ] {
        assert!(bad(setup).contains(text), "{text}");
    }
}

#[test]
fn unknown_design_and_membership_are_rejected() {
    assert!(expand_cases(&tiny(), &["nope"], &["backfill"], &[], &["static"]).unwrap_err().contains("unknown design"));
    assert!(expand_cases(&tiny(), &["gossip"], &["backfill"], &[], &["raft"]).unwrap_err().contains("unknown membership"));
}

#[test]
fn every_design_and_placement_and_membership_completes_every_job() {
    for design in ALL_DESIGNS {
        for membership in ["static", "dynamic"] {
            let row = simulate(&case(&tiny(), design, "backfill", membership), 5, None).unwrap();
            assert_eq!((row.completed, row.lost), (row.jobs, 0), "{design} {membership}");
        }
    }
}
