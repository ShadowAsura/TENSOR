//! `tensor-sweep`: run scheduling designs on paired seeded workloads and sweep
//! protocol parameters. Writes `rows.json` and `rows.csv` into `--out`; charts
//! and the HTML report come from `python -m experiments.sweep`, which runs this binary.

use std::path::PathBuf;
use std::time::Instant;

use tensor::experiments::runner::*;
use tensor::scenarios::load_scenario;
use tensor::experiments::sweep_args::parse_sweep;
use tensor::experiments::timeline::Timeline;

const USAGE: &str = "usage: tensor-sweep --out DIR [options]
  --designs D...        designs (default: centralized gossip periodic sampling beehive;
                        also cells-gossip cells-periodic cells-sampling cells-beehive)
  --placement P         strict | backfill | sia | fastest (default) | random | both (strict, backfill) | all
  --membership M        static | dynamic | both (default)
  --seeds N             number of seeds (default 30, at least 2)
  --first-seed N
  --sweep NAME=V,V,...  one-factor-at-a-time values (repeatable)
  --scenario FILE       fault scenario JSON
  --processes N         parallel threads (default: all cores)
  --out DIR             output directory (required)
  --trace FILE          the serving trace (experiments/prepare_trace.py writes it; required)
  --load F              offered load as a share of GPU capacity, e.g. 0.9 (required);
                        it sets the arrival rate for each cluster size
  --nodes N             cluster size: 8-GPU nodes of six GPU types (default 12)
  --trace-arrivals A    poisson (default): requests drawn at random, Poisson arrivals
                        full: the whole trace, sped up to offer --load (one seed will do)
  --duration SECONDS    seconds of Poisson arrivals (default 120)
  --warmup SECONDS      do not measure jobs arriving before this (default 0);
                        utilization and throughput then cover warm-up to last arrival
  --parallel-speedup F  speed gained per doubling of a model's GPUs (default 1.8)
  setup: --latency --interval
         --max-staleness --retry-interval --radius --sample-size --cell-size --contacts
         --cell-hops --cell-topology full|ring --inner-radius
         --forward-hold --forward-jitter --service-event --service-status --time-limit
  --flat-topology full|ring (default full): whom flat gossip, periodic and sampling
  send to; ring uses --radius. --fanout --rumor-delay --sync-interval set gossip,
  --beehive-k --rewire set flat Beehive's small world
  --probe-count (default 2): other nodes Beehive asks for a reservation
  --allow-unfinished reports overloaded runs instead of failing (use with --time-limit)
  --sample-interval SECONDS also writes timeline.csv: each run's state every so many
  simulated seconds, as it goes (results are the same with or without it)
  --forward-hold defaults to 0.1 s; 0 forwards at once
  --service-event defaults to 0.0003 s and --service-status to 0.000005 s (measured on
  a t3.micro); 0 turns either off";

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("tensor-sweep: error: {msg}\n\n{USAGE}");
    std::process::exit(2);
}

fn parse<T: std::str::FromStr>(flag: &str, v: &str) -> T {
    v.parse().unwrap_or_else(|_| fail(format!("bad value {v:?} for {flag}")))
}


fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let mut setup = Setup::default();
    let mut designs: Vec<String> = DESIGNS.iter().map(|s| s.to_string()).collect();
    let (mut placement, mut membership) = (DEFAULT_PLACEMENT.to_string(), "both".to_string());
    let (mut seeds, mut first_seed) = (30usize, 0u64);
    let mut sweeps: Vec<(String, Vec<f64>)> = Vec::new();
    let mut scenario_path: Option<PathBuf> = None;
    let mut processes = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut out: Option<PathBuf> = None;
    let mut gave_duration = false;
    let mut sample_interval: Option<f64> = None;
    while let Some(flag) = args.next() {
        if flag == "-h" || flag == "--help" {
            println!("{USAGE}");
            return;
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
        if flag == "--allow-unfinished" {
            setup.allow_unfinished = true;
            continue;
        }
        let Some(value) = args.next() else { fail(format!("{flag} needs a value")) };
        let v = value.as_str();
        gave_duration |= flag == "--duration";
        match flag.as_str() {
            "--placement" => placement = value.clone(),
            "--membership" => membership = value.clone(),
            "--seeds" => seeds = parse(&flag, v),
            "--first-seed" => first_seed = parse(&flag, v),
            "--load" => setup.load = parse(&flag, v),
            "--duration" => setup.duration = parse(&flag, v),
            "--warmup" => setup.warmup = parse(&flag, v),
            "--nodes" => setup.nodes = parse(&flag, v),
            "--trace" => setup.trace = value.clone(),
            "--trace-arrivals" => setup.trace_arrivals = value.clone(),
            "--parallel-speedup" => setup.parallel_speedup = parse(&flag, v),
            "--latency" => setup.latency = parse(&flag, v),
            "--interval" => setup.interval = parse(&flag, v),
            "--max-staleness" => setup.max_staleness = parse(&flag, v),
            "--retry-interval" => setup.retry_interval = parse(&flag, v),
            "--radius" => setup.radius = parse(&flag, v),
            "--sample-size" => setup.sample_size = parse(&flag, v),
            "--cell-size" => setup.cell_size = parse(&flag, v),
            "--contacts" => setup.contacts = parse(&flag, v),
            "--cell-hops" => setup.cell_hops = Some(parse(&flag, v)),
            "--cell-topology" => setup.cell_topology = value.clone(),
            "--inner-radius" => setup.inner_radius = parse(&flag, v),
            "--forward-hold" => setup.forward_hold = parse(&flag, v),
            "--flat-topology" => setup.flat_topology = value.clone(),
            "--fanout" => setup.fanout = parse(&flag, v),
            "--rumor-delay" => setup.rumor_delay = parse(&flag, v),
            "--sync-interval" => setup.sync_interval = parse(&flag, v),
            "--beehive-k" => setup.beehive_k = parse(&flag, v),
            "--rewire" => setup.rewire = parse(&flag, v),
            "--probe-count" => setup.probe_count = parse(&flag, v),
            "--forward-jitter" => setup.forward_jitter = parse(&flag, v),
            "--service-event" => setup.service_event = parse(&flag, v),
            "--service-status" => setup.service_status = parse(&flag, v),
            "--time-limit" => setup.time_limit = parse(&flag, v),
            "--sample-interval" => sample_interval = Some(parse(&flag, v)),
            "--sweep" => {
                let (name, values) = parse_sweep(v).unwrap_or_else(|e| fail(e));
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
    // The whole trace is one fixed set of requests, so one run of it is allowed.
    let full = setup.trace_arrivals == "full";
    if seeds < 1 || (seeds < 2 && !full) {
        fail("--seeds must be at least 2");
    }
    if seeds < 30 && !full {
        println!("note: fewer than 30 seeds; confidence intervals are rough");
    }
    if full && gave_duration {
        fail("the full trace's length follows from --load; drop --duration");
    }
    if let Err(e) = setup.validate() {
        fail(e);
    }
    for d in &designs {
        if !ALL_DESIGNS.contains(&d.as_str()) {
            fail(format!("unknown design {d:?}"));
        }
    }
    if setup.cell_topology != "ring" && sweeps.iter().any(|(p, _)| p == "inner_radius") {
        fail("sweeping inner-radius needs --cell-topology ring");
    }
    for (parameter, _) in &sweeps {
        if !designs.iter().any(|d| parameter_applies(parameter, d)) {
            fail(format!("{} does not apply to any selected design", parameter.replace('_', "-")));
        }
    }
    let placements: Vec<&str> = match placement.as_str() {
        "both" => BOTH_PLACEMENTS.to_vec(),
        "all" => PLACEMENTS.to_vec(),
        p => vec![p],
    };
    let memberships: Vec<&str> = if membership == "both" { MEMBERSHIPS.to_vec() } else { vec![membership.as_str()] };
    let design_refs: Vec<&str> = designs.iter().map(|s| s.as_str()).collect();
    let cases = expand_cases(&setup, &design_refs, &placements, &sweeps, &memberships).unwrap_or_else(|e| fail(e));
    let scenario = scenario_path.as_ref().map(|p| load_scenario(p).unwrap_or_else(|e| fail(e)));

    std::fs::create_dir_all(&out).unwrap_or_else(|e| fail(e));
    let timeline =
        sample_interval.map(|every| Timeline::create(&out.join("timeline.csv"), every).unwrap_or_else(|e| fail(e)));
    let started = Instant::now();
    let rows = run_cases_sampled(&cases, first_seed, seeds, processes, scenario.as_ref(), timeline.as_ref())
        .unwrap_or_else(|e| fail(e));
    let elapsed = started.elapsed().as_secs_f64();
    let summaries = summarize(&rows);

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
