//! Synthetic, seeded job workloads.
//! Every stream is a pure function of its seed.

use std::sync::{Arc, Mutex};

use crate::types::ids::{GpuType, JobId, NodeId};
use crate::types::Job;
use crate::util::Rng;

/// (GPU count, minimum VRAM per GPU in GB, shortest and longest L40 runtime)
pub const PROFILES: [(u32, f64, f64, f64); 3] = [(1, 24.0, 2.0, 6.0), (1, 64.0, 4.0, 10.0), (2, 48.0, 6.0, 14.0)];
/// An A100 runs a job in this fraction of its L40 time.
pub const A100_SPEEDUP: f64 = 0.75;
/// The A100/L40 runtime ratios of the heterogeneous workload.
pub const HETEROGENEOUS_SPEEDUPS: [f64; 3] = [0.35, 0.6, 0.9];

/// Expected GPU-seconds one job needs, if the share of work that lands on
/// A100s equals `a100_share`, their share of the cluster's GPUs.
pub fn mean_gpu_seconds(heterogeneous: bool, a100_share: f64) -> f64 {
    let l40: f64 = PROFILES.iter().map(|&(count, _, lo, hi)| count as f64 * (lo + hi) / 2.0).sum::<f64>()
        / PROFILES.len() as f64;
    let speedup = if heterogeneous {
        HETEROGENEOUS_SPEEDUPS.iter().sum::<f64>() / HETEROGENEOUS_SPEEDUPS.len() as f64
    } else {
        A100_SPEEDUP
    };
    l40 * (1.0 - a100_share + a100_share * speedup)
}

/// One GPU model of the six-type cluster, with the peak datasheet figures
/// request runtimes are derived from.
#[derive(Clone, Copy, Debug)]
pub struct GpuModel {
    pub name: &'static str,
    pub vram_gb: f64,
    /// Share of the cluster's nodes.
    pub share: f64,
    /// Dense FP16/BF16 tensor throughput, TFLOPS.
    pub tflops: f64,
    /// Memory bandwidth, GB/s.
    pub bandwidth: f64,
}

const fn model(name: &'static str, vram_gb: f64, share: f64, tflops: f64, bandwidth: f64) -> GpuModel {
    GpuModel { name, vram_gb, share, tflops, bandwidth }
}

/// The six GPU models, slowest first. The shares are a
/// choice that makes large GPUs scarce. The A10G figures are from third-party
/// listings (NVIDIA publishes no A10G datasheet), as are the B200's.
pub const FLEET: [GpuModel; 6] = [
    model("T4", 16.0, 0.25, 65.0, 320.0),
    model("A10G", 24.0, 0.25, 70.0, 600.0),
    model("L40S", 48.0, 0.20, 362.0, 864.0),
    model("A100", 80.0, 0.15, 312.0, 2039.0),
    model("H100", 80.0, 0.10, 989.0, 3350.0),
    model("B200", 180.0, 0.05, 2250.0, 7700.0),
];

/// GPUs per node of the six-type cluster, and the most one job is split over.
pub const FLEET_NODE_GPUS: u32 = 8;
/// A served model's memory over the size of its 16-bit weights, for the KV
/// cache and the rest. An assumption.
const MEMORY_OVERHEAD: f64 = 1.2;

/// How many GPUs of `gpu` serve a model of `billions` parameters at 16 bits:
/// the fewest of 1, 2, 4 and 8 with enough memory, or none.
pub fn gpus_for(gpu: &GpuModel, billions: f64) -> Option<u32> {
    let need = MEMORY_OVERHEAD * 2.0 * billions;
    std::iter::successors(Some(1u32), |n| Some(n * 2))
        .take_while(|&n| n <= FLEET_NODE_GPUS)
        .find(|&n| n as f64 * gpu.vram_gb >= need)
}

/// Seconds per prompt token and per generated token on `gpus` of `gpu`, one
/// request at a time. Reading the prompt is taken to be limited by arithmetic
/// (two operations per parameter per token) and generation by memory (every
/// weight is read once per token). Each doubling of GPUs multiplies speed by
/// `speedup`.
pub fn token_seconds(gpu: &GpuModel, billions: f64, gpus: u32, speedup: f64) -> (f64, f64) {
    let scale = speedup.powi(gpus.ilog2() as i32);
    let prompt = 2.0 * billions * 1e9 / (gpu.tflops * 1e12);
    let output = 2.0 * billions / gpu.bandwidth; // GB over GB/s
    (prompt / scale, output / scale)
}

/// One request of a serving trace.
#[derive(Clone, Copy, Debug)]
pub struct Request {
    /// Seconds from any fixed origin.
    pub at: f64,
    /// Index into [`Trace::sizes`].
    pub model: u16,
    pub input: u32,
    pub output: u32,
}

/// A serving trace in time order.
#[derive(Debug, Default)]
pub struct Trace {
    /// The distinct model sizes, in billions of parameters.
    pub sizes: Vec<f64>,
    pub requests: Vec<Request>,
    /// Per size, over all requests: their number, prompt and output tokens.
    totals: Vec<(u64, u64, u64)>,
}

/// Where the arrivals of a trace workload come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrivals {
    /// Poisson arrivals, each a request drawn at random from the whole trace.
    Poisson,
    /// Every request in order, all timestamps divided by one factor.
    Full,
}

impl Arrivals {
    pub fn parse(name: &str) -> Result<Arrivals, String> {
        match name {
            "poisson" => Ok(Arrivals::Poisson),
            "full" => Ok(Arrivals::Full),
            _ => Err(format!("unknown trace arrivals {name:?} (poisson or full)")),
        }
    }
}

/// How a trace is replayed on a cluster.
#[derive(Clone, Copy, Debug)]
pub struct Replay {
    /// Nodes of each `FLEET` model, `FLEET_NODE_GPUS` GPUs apiece.
    pub nodes: [usize; 6],
    pub speedup: f64,
    /// Offered load as a share of the most constrained GPUs' time.
    pub load: f64,
    /// Seconds of arrivals. `Full` ignores it: the trace and the load set it.
    pub duration: f64,
    pub arrivals: Arrivals,
}

impl Trace {
    /// Parse lines of `seconds<TAB>billions<TAB>input tokens<TAB>output tokens`
    /// in time order (`experiments/prepare_trace.py` writes them).
    pub fn parse(text: &str) -> Result<Trace, String> {
        let mut trace = Trace::default();
        for (number, line) in text.lines().enumerate() {
            let bad = || format!("trace line {}: expected seconds, billions, input and output tokens", number + 1);
            let mut fields = line.split('\t');
            let mut next = || fields.next().ok_or_else(bad);
            let at: f64 = next()?.parse().map_err(|_| bad())?;
            let billions: f64 = next()?.parse().map_err(|_| bad())?;
            let input: u32 = next()?.parse().map_err(|_| bad())?;
            let output: u32 = next()?.parse().map_err(|_| bad())?;
            if !(billions > 0.0) || input == 0 || output == 0 {
                return Err(bad());
            }
            if trace.requests.last().is_some_and(|r| at < r.at) {
                return Err(format!("trace line {}: out of time order", number + 1));
            }
            let model = match trace.sizes.iter().position(|&s| s == billions) {
                Some(i) => i,
                None => {
                    trace.sizes.push(billions);
                    trace.totals.push((0, 0, 0));
                    trace.sizes.len() - 1
                }
            };
            let total = &mut trace.totals[model];
            *total = (total.0 + 1, total.1 + input as u64, total.2 + output as u64);
            trace.requests.push(Request { at, model: model as u16, input, output });
        }
        Ok(trace)
    }

    /// What requests cost a cluster: per model, the set of `FLEET` types that
    /// can serve it and the GPU-seconds per prompt and per output token; and
    /// for each such set, the GPUs in it.
    ///
    /// Work is the GPU-seconds a request costs when it lands on its eligible
    /// GPUs in proportion to their numbers, as in [`mean_gpu_seconds`].
    fn costs(&self, replay: &Replay) -> (Vec<(u8, f64, f64)>, Vec<(u8, f64)>) {
        let costs: Vec<(u8, f64, f64)> = self
            .sizes
            .iter()
            .map(|&billions| {
                let (mut mask, mut total, mut prompt, mut output) = (0u8, 0.0, 0.0, 0.0);
                for (i, gpu) in FLEET.iter().enumerate() {
                    let Some(n) = gpus_for(gpu, billions).filter(|_| replay.nodes[i] > 0) else { continue };
                    let (p, o) = token_seconds(gpu, billions, n, replay.speedup);
                    let weight = replay.nodes[i] as f64;
                    mask |= 1 << i;
                    total += weight;
                    prompt += weight * n as f64 * p;
                    output += weight * n as f64 * o;
                }
                (mask, prompt / total, output / total)
            })
            .collect();
        let mut masks: Vec<u8> = costs.iter().map(|c| c.0).filter(|&m| m != 0).collect();
        masks.sort_unstable();
        masks.dedup();
        let sets = masks
            .into_iter()
            .map(|mask| {
                let nodes: usize = (0..FLEET.len()).filter(|i| mask & (1 << i) != 0).map(|i| replay.nodes[i]).sum();
                (mask, (nodes as u32 * FLEET_NODE_GPUS) as f64)
            })
            .collect();
        (costs, sets)
    }

    /// Over every request the cluster can serve: how many there are, and the
    /// seconds the most constrained set of GPUs takes to do their work.
    fn whole(&self, replay: &Replay) -> (u64, f64) {
        let (costs, sets) = self.costs(replay);
        let served = || self.totals.iter().zip(&costs).filter(|(_, c)| c.0 != 0);
        let count = served().map(|(t, _)| t.0).sum();
        let seconds = sets
            .iter()
            .map(|&(set, gpus)| {
                let work: f64 = served()
                    .filter(|(_, c)| c.0 & set == c.0)
                    .map(|(t, c)| t.1 as f64 * c.1 + t.2 as f64 * c.2)
                    .sum();
                work / gpus
            })
            .fold(0.0, f64::max);
        (count, seconds)
    }

    /// The job request `r` becomes, if any GPU of the cluster can serve it.
    fn job(&self, r: &Request, number: usize, replay: &Replay) -> Option<Job> {
        let billions = self.sizes[r.model as usize];
        let mut runtimes = Vec::new();
        let mut counts = Vec::new();
        for (gpu, _) in FLEET.iter().zip(&replay.nodes).filter(|(_, &here)| here > 0) {
            let Some(n) = gpus_for(gpu, billions) else { continue };
            let (prompt, output) = token_seconds(gpu, billions, n, replay.speedup);
            let gpu_type = GpuType::new(gpu.name);
            runtimes.push((gpu_type, r.input as f64 * prompt + r.output as f64 * output));
            counts.push((gpu_type, n));
        }
        let least = counts.iter().map(|c| c.1).min()?;
        counts.retain(|c| c.1 != least);
        let mut job = Job::checked(JobId::new(&format!("job-{number}")), least, 0.0, runtimes).expect("valid job");
        job.gpus_by_type = counts;
        Some(job)
    }

    /// The jobs of one seed on `replay`'s cluster, offering `replay.load`.
    ///
    /// `Poisson`: seeds differ in both arrival times and requests, and the
    /// requests a seed draws do not depend on the load. `Full`: every seed gets
    /// the same jobs.
    pub fn workload(&self, seed: u64, replay: &Replay) -> Result<Vec<Submission>, String> {
        let (served, seconds) = self.whole(replay);
        if served == 0 {
            return Err("the cluster cannot serve any request of the trace".into());
        }
        match replay.arrivals {
            Arrivals::Poisson => {
                let rate = replay.load * served as f64 / seconds;
                let count = ((rate * replay.duration).round() as usize).max(1);
                let mut times = Rng::seeded(seed, &[], "trace-arrivals");
                let mut draws = Rng::seeded(seed, &[], "trace-requests");
                let mut at = 0.0;
                let mut jobs = Vec::with_capacity(count);
                while jobs.len() < count {
                    let i = (draws.uniform(0.0, 1.0) * self.requests.len() as f64) as usize;
                    let request = &self.requests[i.min(self.requests.len() - 1)];
                    let Some(job) = self.job(request, jobs.len() + 1, replay) else { continue };
                    at += times.expovariate(rate);
                    jobs.push(Submission { at, job: Arc::new(job) });
                }
                Ok(jobs)
            }
            Arrivals::Full => {
                let span = self.requests[self.requests.len() - 1].at - self.requests[0].at;
                if !(span > 0.0) {
                    return Err("the trace spans no time".into());
                }
                let scale = seconds / replay.load / span;
                let first = self.requests[0].at;
                let mut jobs = Vec::with_capacity(self.requests.len());
                for r in &self.requests {
                    if let Some(job) = self.job(r, jobs.len() + 1, replay) {
                        jobs.push(Submission { at: (r.at - first) * scale, job: Arc::new(job) });
                    }
                }
                Ok(jobs)
            }
        }
    }
}

/// The trace in `path`, read once per process.
pub fn load_trace(path: &str) -> Result<Arc<Trace>, String> {
    static LOADED: Mutex<Option<(String, Arc<Trace>)>> = Mutex::new(None);
    let mut loaded = LOADED.lock().expect("trace cache");
    if let Some((_, trace)) = loaded.as_ref().filter(|(p, _)| p == path) {
        return Ok(trace.clone());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read trace {path}: {e}"))?;
    let trace = Arc::new(Trace::parse(&text)?);
    *loaded = Some((path.to_string(), trace.clone()));
    Ok(trace)
}

#[derive(Clone, Debug)]
pub struct Submission {
    pub at: f64,
    pub job: Arc<Job>,
}

/// `count` jobs with exponential interarrival times (`arrival_rate` jobs
/// per second), each drawn from `PROFILES` with a uniform L40 runtime.
pub fn poisson_workload(seed: u64, count: usize, arrival_rate: f64) -> Vec<Submission> {
    assert!(arrival_rate > 0.0);
    let mut rng = Rng::seeded(seed, &[], "workload");
    let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
    let mut at = 0.0;
    (0..count)
        .map(|i| {
            at += rng.expovariate(arrival_rate);
            let (gpu_count, min_vram, lo, hi) = *rng.choice(&PROFILES);
            let runtime = rng.uniform(lo, hi);
            let job = Job::checked(
                JobId::new(&format!("job-{}", i + 1)),
                gpu_count,
                min_vram,
                vec![(l40, runtime), (a100, runtime * A100_SPEEDUP)],
            )
            .expect("valid job");
            Submission { at, job: Arc::new(job) }
        })
        .collect()
}

/// The order in which jobs enter the nodes: job `i` goes to entry
/// `i % len`. A seeded shuffle, so no stretch of arrivals lands on one kind of
/// node, as it would in the order a cluster is usually listed. It depends only
/// on the seed and the names, not on the order given.
pub fn ingress_order(seed: u64, nodes: &[NodeId]) -> Vec<NodeId> {
    let mut order = nodes.to_vec();
    order.sort_unstable_by_key(|n| n.name());
    Rng::seeded(seed, &[], "ingress").shuffle(&mut order);
    order
}

/// Legacy arrivals and profiles with seeded, job-specific A100 speedups.
pub fn heterogeneous_workload(seed: u64, count: usize, arrival_rate: f64) -> Vec<Submission> {
    let mut rng = Rng::seeded(seed, &[], "heterogeneous-speedups");
    let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
    poisson_workload(seed, count, arrival_rate)
        .into_iter()
        .map(|s| {
            let l40_runtime = s.job.runtime_on(l40).unwrap();
            let speedup = *rng.choice(&HETEROGENEOUS_SPEEDUPS);
            let mut job = (*s.job).clone();
            job.runtime_by_gpu = vec![(l40, l40_runtime), (a100, l40_runtime * speedup)];
            job.validate().expect("valid job");
            Submission { at: s.at, job: Arc::new(job) }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    // The streams are this crate's own, so the tests assert the distributions
    // (interarrival gaps, profile shares, runtime means) and determinism.

    use super::*;

    fn same(a: &[Submission], b: &[Submission]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.at == y.at && *x.job == *y.job)
    }

    #[test]
    fn ingress_order_is_a_seeded_shuffle_of_the_names() {
        let listed: Vec<NodeId> =
            (0..40).map(|i| NodeId::new(&format!("{}-{i:02}", if i < 20 { "l40" } else { "a100" }))).collect();
        let reversed: Vec<NodeId> = listed.iter().rev().copied().collect();
        let order = ingress_order(3, &listed);
        assert_eq!(order, ingress_order(3, &reversed));
        assert_ne!(order, ingress_order(4, &listed));
        let names = |v: &[NodeId]| {
            let mut v: Vec<&str> = v.iter().map(|n| n.name()).collect();
            v.sort_unstable();
            v
        };
        assert_eq!(names(&order), names(&listed));
        // Both GPU types turn up among the first arrivals.
        let early = order[..10].iter().filter(|n| n.name().starts_with("a100")).count();
        assert!((1..10).contains(&early), "{early}");
    }

    #[test]
    fn models_split_over_as_many_gpus_as_their_memory_needs() {
        let table = |billions: f64| FLEET.map(|g| gpus_for(&g, billions));
        assert_eq!(table(8.0), [Some(2), Some(1), Some(1), Some(1), Some(1), Some(1)]);
        assert_eq!(table(32.0), [Some(8), Some(4), Some(2), Some(1), Some(1), Some(1)]);
        assert_eq!(table(70.0), [None, Some(8), Some(4), Some(4), Some(4), Some(1)]);
        let one = token_seconds(&FLEET[3], 8.0, 1, 1.8);
        let four = token_seconds(&FLEET[3], 8.0, 4, 1.8);
        assert!((one.0 / four.0 - 3.24).abs() < 1e-9 && (one.1 / four.1 - 3.24).abs() < 1e-9);
    }

    fn replay(load: f64, arrivals: Arrivals) -> Replay {
        Replay { nodes: [3, 3, 2, 2, 1, 1], speedup: 1.8, load, duration: 10.0, arrivals }
    }

    /// GPU-seconds the jobs offer each constraining set of `replay`'s cluster
    /// (all 96 GPUs by every job, the 72 that are not T4s by the 70B ones),
    /// per second of those GPUs over `seconds`.
    fn offered(jobs: &[Submission], replay: &Replay, seconds: f64) -> f64 {
        let work = |s: &Submission| {
            let (mut sum, mut weight) = (0.0, 0.0);
            for (gpu, &n) in FLEET.iter().zip(&replay.nodes) {
                let gpu_type = GpuType::new(gpu.name);
                if let Some(runtime) = s.job.runtime_on(gpu_type) {
                    sum += n as f64 * s.job.gpus_on(gpu_type) as f64 * runtime;
                    weight += n as f64;
                }
            }
            sum / weight
        };
        let all: f64 = jobs.iter().map(work).sum();
        let large: f64 = jobs.iter().filter(|s| s.job.runtime_by_gpu.len() == 5).map(work).sum();
        (all / 96.0).max(large / 72.0) / seconds
    }

    /// Alternating 8B and 70B requests a second apart, with one long silence.
    fn trace() -> Trace {
        let mut text = String::new();
        for i in 0..20_000 {
            let billions = if i % 2 == 0 { 8 } else { 70 };
            let at = if i < 10_000 { i } else { i + 5000 };
            text += &format!("{at}\t{billions}\t{}\t100\n", 500 + i % 977);
        }
        Trace::parse(&text).unwrap()
    }

    #[test]
    fn poisson_arrivals_draw_requests_at_random_and_offer_the_load() {
        let t = trace();
        let settings = replay(5.0, Arrivals::Poisson);
        let jobs = t.workload(0, &settings).unwrap();
        assert!(same(&t.workload(0, &settings).unwrap(), &jobs));
        assert!(!same(&t.workload(1, &settings).unwrap(), &jobs));
        assert!(jobs.windows(2).all(|p| p[0].at <= p[1].at));
        let end = jobs.last().unwrap().at;
        assert!((end / 10.0 - 1.0).abs() < 0.2, "{end}");
        let load = offered(&jobs, &settings, 10.0);
        assert!((load / 5.0 - 1.0).abs() < 0.1, "{load}");
        // Twice the load draws the same requests first, twice as often.
        let double = t.workload(0, &replay(10.0, Arrivals::Poisson)).unwrap();
        assert!((double.len() as f64 / jobs.len() as f64 - 2.0).abs() < 0.01);
        assert!(jobs.iter().zip(&double).all(|(a, b)| a.job == b.job));
        let seventy = jobs.iter().find(|s| s.job.runtime_by_gpu.len() == 5).expect("a 70B job");
        let j = &seventy.job;
        assert_eq!((j.gpus_on(GpuType::new("A10G")), j.gpus_on(GpuType::new("H100")), j.gpus_on(GpuType::new("B200"))), (8, 4, 1));
        assert_eq!(j.runtime_on(GpuType::new("T4")), None);
        j.validate().unwrap();
    }

    #[test]
    fn the_full_trace_keeps_its_order_and_gaps_at_one_speed() {
        let t = trace();
        let settings = replay(0.5, Arrivals::Full);
        let jobs = t.workload(0, &settings).unwrap();
        assert!(same(&t.workload(7, &settings).unwrap(), &jobs));
        assert_eq!(jobs.len(), t.requests.len());
        let end = jobs.last().unwrap().at;
        let scale = end / (t.requests.last().unwrap().at - t.requests[0].at);
        for i in [1, 500, 15_000] {
            assert!((jobs[i].at - (t.requests[i].at - t.requests[0].at) * scale).abs() < 1e-6 * end);
        }
        let load = offered(&jobs, &settings, end);
        assert!((load - 0.5).abs() < 1e-9, "{load}");
        // Doubling the load plays it twice as fast.
        let faster = t.workload(0, &replay(1.0, Arrivals::Full)).unwrap();
        assert!((end / faster.last().unwrap().at - 2.0).abs() < 1e-9);
    }

    #[test]
    fn trace_lines_are_validated() {
        assert!(Trace::parse("1\t8\t5\t5\n0\t8\t5\t5\n").is_err());
        assert!(Trace::parse("1\t8\t0\t5\n").is_err());
        assert!(Trace::parse("1\t8\n").is_err());
    }

    #[test]
    fn arrivals_increase_and_seeds_are_reproducible() {
        let w = poisson_workload(1, 50, 2.0);
        assert_eq!(w.len(), 50);
        assert!(w[0].at > 0.0);
        assert!(w.windows(2).all(|p| p[0].at <= p[1].at));
        assert!(same(&poisson_workload(1, 50, 2.0), &w));
        assert!(!same(&poisson_workload(2, 50, 2.0), &w));
        assert!(poisson_workload(1, 0, 2.0).is_empty());
    }

    #[test]
    #[should_panic]
    fn rejects_zero_rate() {
        poisson_workload(1, 5, 0.0);
    }

    #[test]
    #[should_panic]
    fn rejects_negative_rate() {
        poisson_workload(1, 5, -1.0);
    }

    #[test]
    fn jobs_are_valid_and_follow_the_profiles() {
        let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
        for (i, s) in poisson_workload(3, 500, 5.0).iter().enumerate() {
            let j = &s.job;
            j.validate().unwrap();
            assert_eq!(j.job_id.name(), format!("job-{}", i + 1));
            let (_, _, lo, hi) = *PROFILES
                .iter()
                .find(|p| p.0 == j.gpu_count && p.1 == j.min_vram_gb)
                .expect("profile exists");
            let rt = j.runtime_on(l40).unwrap();
            assert!(lo <= rt && rt <= hi);
            assert_eq!(j.runtime_on(a100).unwrap(), rt * A100_SPEEDUP);
            assert_eq!(j.runtime_by_gpu.len(), 2);
        }
    }

    #[test]
    fn interarrival_mean_and_profile_frequencies_match_the_distribution() {
        let rate = 4.0;
        let n = 30_000;
        let w = poisson_workload(11, n, rate);
        let mean = w.last().unwrap().at / n as f64;
        assert!((mean - 1.0 / rate).abs() < 0.01, "mean interarrival {mean}");
        // exponential: P(gap > 1/rate) = 1/e
        let mut prev = 0.0;
        let long = w
            .iter()
            .filter(|s| {
                let gap = s.at - prev;
                prev = s.at;
                gap > 1.0 / rate
            })
            .count() as f64
            / n as f64;
        assert!((long - (-1.0f64).exp()).abs() < 0.015, "tail {long}");
        for (count, vram, lo, hi) in PROFILES {
            let sel: Vec<_> = w.iter().filter(|s| s.job.gpu_count == count && s.job.min_vram_gb == vram).collect();
            let freq = sel.len() as f64 / n as f64;
            let share = if (count, vram as u32) == (1, 24) || (count, vram as u32) == (1, 64) || (count, vram as u32) == (2, 48) {
                1.0 / 3.0
            } else {
                unreachable!()
            };
            assert!((freq - share).abs() < 0.015, "profile {count}/{vram}: {freq}");
            let m = sel.iter().map(|s| s.job.runtime_on(GpuType::new("L40")).unwrap()).sum::<f64>() / sel.len() as f64;
            assert!((m - (lo + hi) / 2.0).abs() < 0.1, "runtime mean {m}");
        }
    }

    #[test]
    fn heterogeneous_keeps_arrivals_and_draws_speedups_from_the_set() {
        let base = poisson_workload(5, 3000, 2.0);
        let het = heterogeneous_workload(5, 3000, 2.0);
        assert!(same(&heterogeneous_workload(5, 3000, 2.0), &het));
        let (l40, a100) = (GpuType::new("L40"), GpuType::new("A100"));
        let mut counts = [0usize; 3];
        for (b, h) in base.iter().zip(&het) {
            assert_eq!(b.at, h.at);
            assert_eq!((b.job.job_id, b.job.gpu_count, b.job.min_vram_gb), (h.job.job_id, h.job.gpu_count, h.job.min_vram_gb));
            h.job.validate().unwrap();
            let l = h.job.runtime_on(l40).unwrap();
            assert_eq!(l, b.job.runtime_on(l40).unwrap());
            let ratio = h.job.runtime_on(a100).unwrap() / l;
            let i = [0.35, 0.6, 0.9].iter().position(|s| (ratio - s).abs() < 1e-9).expect("speedup in set");
            counts[i] += 1;
        }
        for c in counts {
            assert!((c as f64 / 3000.0 - 1.0 / 3.0).abs() < 0.04, "{counts:?}");
        }
    }
}
