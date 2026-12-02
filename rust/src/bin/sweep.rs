//! `torch-sweep`: run scheduling designs on paired seeded workloads and sweep
//! protocol parameters (mirrors `python -m experiments.sweep`, minus charts
//! and the HTML report). Writes `rows.json` and `rows.csv` into `--out`.

use std::path::PathBuf;
use std::time::Instant;

use torch::runner::*;
use torch::scenarios::load_scenario;

const USAGE: &str = "usage: torch-sweep --out DIR [options]
  --designs D...        designs (default: centralized global-gossip gossip periodic sampling beehive;
                        also cells-gossip cells-periodic cells-sampling cells-beehive
                        and global-periodic, periodic on a full mesh)
  --placement P         strict | backfill | sia | both (default) | all
  --membership M        static | dynamic | both (default)
  --seeds N             number of seeds (default 30, at least 2)
  --first-seed N
  --sweep NAME=V,V,...  one-factor-at-a-time values (repeatable)
  --scenario FILE       fault scenario JSON
  --scale-load          scale jobs and arrival rate when sweeping nodes
  --processes N         parallel threads (default: all cores)
  --out DIR             output directory (required)
  setup: --jobs --workload --arrival-rate --l40-nodes --a100-nodes --latency --interval
         --max-staleness --retry-interval --radius --sample-size --cell-size --contacts
         --cell-hops --forward-hold --forward-jitter --service-event --service-status --time-limit";

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("torch-sweep: error: {msg}\n\n{USAGE}");
    std::process::exit(2);
}

fn parse<T: std::str::FromStr>(flag: &str, v: &str) -> T {
    v.parse().unwrap_or_else(|_| fail(format!("bad value {v:?} for {flag}")))
}

fn parse_sweep(text: &str) -> (String, Vec<f64>) {
    let Some((name, raw)) = text.split_once('=') else { fail("sweeps use name=value,value") };
    let Some(canonical) = sweep_parameter(&name.trim().to_lowercase()) else {
        fail(format!("unknown sweep {name:?}"))
    };
    let values: Vec<f64> = raw.split(',').filter(|p| !p.is_empty()).map(|p| parse(name, p)).collect();
    if values.is_empty() {
        fail("a sweep needs at least one value");
    }
    if values.iter().any(|v| !v.is_finite()) {
        fail("sweep values must be finite");
    }
    for (i, v) in values.iter().enumerate() {
        if values[..i].contains(v) {
            fail("sweep values must be unique");
        }
    }
    if is_integer_parameter(canonical) && values.iter().any(|v| *v != v.trunc()) {
        fail(format!("{name} values must be integers"));
    }
    (canonical.to_string(), values)
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let mut setup = Setup::default();
    let mut designs: Vec<String> = DESIGNS.iter().map(|s| s.to_string()).collect();
    let (mut placement, mut membership) = ("both".to_string(), "both".to_string());
    let (mut seeds, mut first_seed) = (30usize, 0u64);
    let mut sweeps: Vec<(String, Vec<f64>)> = Vec::new();
    let mut scenario_path: Option<PathBuf> = None;
    let mut processes = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut out: Option<PathBuf> = None;
    while let Some(flag) = args.next() {
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            return;
        }
        if flag == "--scale-load" {
            setup.scale_load = true;
            continue;
        }
        if flag == "--designs" {
            designs.clear();
            while let Some(next) = args.peek() {
                if next.starts_with("--") {
                    break;
                }
                designs.push(args.next().unwrap());
            }
            continue;
        }
        let Some(value) = args.next() else { fail(format!("{flag} needs a value")) };
        let v = value.as_str();
        match flag.as_str() {
            "--placement" => placement = value.clone(),
            "--membership" => membership = value.clone(),
            "--seeds" => seeds = parse(&flag, v),
            "--first-seed" => first_seed = parse(&flag, v),
            "--jobs" => setup.jobs = parse(&flag, v),
            "--workload" => setup.workload = value.clone(),
            "--arrival-rate" => setup.arrival_rate = parse(&flag, v),
            "--l40-nodes" => setup.l40_nodes = parse(&flag, v),
            "--a100-nodes" => setup.a100_nodes = parse(&flag, v),
            "--latency" => setup.latency = parse(&flag, v),
            "--interval" => setup.interval = parse(&flag, v),
            "--max-staleness" => setup.max_staleness = parse(&flag, v),
            "--retry-interval" => setup.retry_interval = parse(&flag, v),
            "--radius" => setup.radius = parse(&flag, v),
            "--sample-size" => setup.sample_size = parse(&flag, v),
            "--cell-size" => setup.cell_size = parse(&flag, v),
            "--contacts" => setup.contacts = parse(&flag, v),
            "--cell-hops" => setup.cell_hops = Some(parse(&flag, v)),
            "--forward-hold" => setup.forward_hold = parse(&flag, v),
            "--forward-jitter" => setup.forward_jitter = parse(&flag, v),
            "--service-event" => setup.service_event = parse(&flag, v),
            "--service-status" => setup.service_status = parse(&flag, v),
            "--time-limit" => setup.time_limit = parse(&flag, v),
            "--sweep" => {
                let (name, values) = parse_sweep(v);
                if sweeps.iter().any(|(n, _)| *n == name) {
                    fail(format!("{name} was swept more than once"));
                }
                sweeps.push((name, values));
            }
            "--scenario" => scenario_path = Some(PathBuf::from(v)),
            "--processes" => processes = parse(&flag, v),
            "--out" => out = Some(PathBuf::from(v)),
            _ => fail(format!("unknown argument {flag}")),
        }
    }
    let Some(out) = out else { fail("--out is required") };
    if seeds < 2 {
        fail("--seeds must be at least 2");
    }
    if seeds < 30 {
        println!("note: fewer than 30 seeds; confidence intervals are rough");
    }
    if let Err(e) = setup.validate() {
        fail(e);
    }
    for d in &designs {
        if !ALL_DESIGNS.contains(&d.as_str()) {
            fail(format!("unknown design {d:?}"));
        }
    }
    for (parameter, _) in &sweeps {
        if !designs.iter().any(|d| parameter_applies(parameter, d)) {
            fail(format!("{} does not apply to any selected design", parameter.replace('_', "-")));
        }
    }
    let placements: Vec<&str> = match placement.as_str() {
        "both" => DEFAULT_PLACEMENTS.to_vec(),
        "all" => PLACEMENTS.to_vec(),
        p => vec![p],
    };
    let memberships: Vec<&str> = if membership == "both" { MEMBERSHIPS.to_vec() } else { vec![membership.as_str()] };
    let design_refs: Vec<&str> = designs.iter().map(|s| s.as_str()).collect();
    let cases = expand_cases(&setup, &design_refs, &placements, &sweeps, &memberships).unwrap_or_else(|e| fail(e));
    let scenario = scenario_path.as_ref().map(|p| load_scenario(p).unwrap_or_else(|e| fail(e)));

    let started = Instant::now();
    let rows = run_cases(&cases, first_seed, seeds, processes, scenario.as_ref()).unwrap_or_else(|e| fail(e));
    let elapsed = started.elapsed().as_secs_f64();
    let summaries = summarize(&rows);

    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(e));
    let json: Vec<_> = rows.iter().map(|r| r.to_json()).collect();
    std::fs::write(out.join("rows.json"), serde_json::to_string_pretty(&json).unwrap()).unwrap_or_else(|e| fail(e));
    std::fs::write(out.join("rows.csv"), rows_to_csv(&rows)).unwrap_or_else(|e| fail(e));
    println!(
        "{} runs ({} cases x {} seeds) in {:.1} s ({:.3} s per run per thread-share); wrote {}\n",
        rows.len(),
        cases.len(),
        seeds,
        elapsed,
        elapsed * processes as f64 / rows.len() as f64,
        out.display()
    );
    println!(
        "{:44}{:>8}{:>12}{:>13}{:>10}{:>10}{:>8}{:>6}",
        "case", "delay", "completion", "utilization", "rejected", "messages", "KB", "lost"
    );
    for s in summaries.iter().filter(|s| s.sweep == "baseline") {
        println!(
            "{:44}{:8.3}{:12.3}{:12.1}%{:10.1}{:10.0}{:8.0}{:6.1}",
            format!("{} / {} / {}", s.design, s.placement, s.membership),
            s.means["delay"],
            s.means["completion_time"],
            s.means["utilization"] * 100.0,
            s.means["rejected"],
            s.means["messages"],
            s.means["traffic_bytes"] / 1000.0,
            s.means["lost"]
        );
    }
}
