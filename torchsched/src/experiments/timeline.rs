//! A run's state at intervals of simulated time, for graphs over time and for
//! runs that are cut off before they can report a row.
//!
//! The simulator is only paused between intervals, so sampling changes no
//! result. Lines are written as the run goes: a killed run keeps all but the
//! last interval it was in.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;

use crate::runtime::sim::Simulator;
use crate::types::ids::{JobId, NodeId};
use crate::types::metrics::Metric;
use crate::util::{FxMap, FxSet};

/// One line per case, seed and interval. Counts named without "total" cover
/// the interval only.
pub const TIMELINE_FIELDS: [&str; 22] = [
    "design",
    "placement",
    "membership",
    "sweep",
    "value",
    "seed",
    "time",
    "seconds",
    "arrived_total",
    "completed_total",
    "lost_total",
    "waiting",
    "gpus_in_use",
    "started",
    "delay",
    "completed",
    "completion_time",
    "rejected",
    "messages",
    "traffic_bytes",
    "max_node_busy",
    "mean_node_busy",
];

/// Where and how often to sample. Shared by the threads of a sweep.
pub struct Timeline {
    pub interval: f64,
    file: Mutex<File>,
}

impl Timeline {
    pub fn create(path: &Path, interval: f64) -> Result<Timeline, String> {
        if !(interval > 0.0 && interval.is_finite()) {
            return Err("the sample interval must be positive and finite".into());
        }
        let mut file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        writeln!(file, "{}", TIMELINE_FIELDS.join(",")).map_err(|e| e.to_string())?;
        Ok(Timeline { interval, file: Mutex::new(file) })
    }

    fn line(&self, line: &str) -> Result<(), String> {
        // One write per line, unbuffered, so that lines never mix or get stuck.
        let mut file = self.file.lock().expect("no thread panics while writing");
        file.write_all(format!("{line}\n").as_bytes()).map_err(|e| format!("writing the timeline: {e}"))
    }
}

/// What one run has seen so far.
pub(crate) struct Sampler<'a> {
    timeline: &'a Timeline,
    /// The case and seed columns.
    prefix: String,
    /// Every job by arrival time.
    arrivals: Vec<(f64, JobId)>,
    arrived: usize,
    /// Arrived and not seen to have started.
    pending: Vec<(f64, JobId)>,
    submitted_at: FxMap<JobId, f64>,
    completed: FxSet<JobId>,
    observations: usize,
    messages: u64,
    bytes: u64,
    busy: FxMap<NodeId, f64>,
    time: f64,
}

fn mean_or_blank(sum: f64, count: usize) -> String {
    if count == 0 {
        String::new()
    } else {
        (sum / count as f64).to_string()
    }
}

impl<'a> Sampler<'a> {
    /// `arrivals` must be in time order.
    pub(crate) fn new(timeline: &'a Timeline, prefix: String, arrivals: Vec<(f64, JobId)>) -> Self {
        Sampler {
            timeline,
            prefix,
            submitted_at: arrivals.iter().map(|&(at, job)| (job, at)).collect(),
            arrivals,
            arrived: 0,
            pending: Vec::new(),
            completed: FxSet::default(),
            observations: 0,
            messages: 0,
            bytes: 0,
            busy: FxMap::default(),
            time: 0.0,
        }
    }

    /// Run to `limit`, or until every job is done, writing a line per interval.
    pub(crate) fn run(&mut self, sim: &mut Simulator, limit: f64) -> Result<(), String> {
        for step in 1u64.. {
            let until = (step as f64 * self.timeline.interval).min(limit);
            sim.run(Some(until), true);
            let done = sim.unfinished_jobs() == 0 || sim.idle();
            // The last interval ends with the run.
            let time = if done { sim.result.end_time.max(self.time) } else { until };
            self.sample(sim, time)?;
            if done || until >= limit {
                break;
            }
        }
        Ok(())
    }

    fn sample(&mut self, sim: &Simulator, time: f64) -> Result<(), String> {
        let result = &sim.result;
        let seconds = time - self.time;
        while self.arrived < self.arrivals.len() && self.arrivals[self.arrived].0 <= time {
            self.pending.push(self.arrivals[self.arrived]);
            self.arrived += 1;
        }
        let (mut started, mut delay) = (0usize, 0.0);
        self.pending.retain(|&(at, job)| match result.first_starts.get(&job) {
            Some(&start) => {
                started += 1;
                delay += start - at;
                false
            }
            None => true,
        });
        let waiting = self.pending.iter().filter(|(_, job)| !result.lost_jobs.contains(job)).count();
        let (mut completed, mut completion, mut rejected) = (0usize, 0.0, 0usize);
        for o in &result.observations[self.observations..] {
            match &o.metric {
                Metric::JobCompleted { job_id, .. } => {
                    if self.completed.insert(*job_id) {
                        completed += 1;
                        completion += o.time - self.submitted_at[job_id];
                    }
                }
                Metric::ReservationRejected { .. } => rejected += 1,
                _ => {}
            }
        }
        self.observations = result.observations.len();
        let (messages, bytes) = (result.messages.total(), result.message_bytes.total());
        let (mut max_busy, mut total_busy) = (0.0f64, 0.0);
        for (&node, &busy) in &result.busy_seconds {
            let spent = busy - self.busy.insert(node, busy).unwrap_or(0.0);
            max_busy = max_busy.max(spent);
            total_busy += spent;
        }
        let share = |busy: f64| if seconds > 0.0 { busy / seconds } else { 0.0 };
        let line = format!(
            "{},{time},{seconds},{},{},{},{waiting},{},{started},{},{completed},{},{rejected},{},{},{},{}",
            self.prefix,
            self.arrived,
            self.completed.len(),
            result.lost_jobs.len(),
            sim.gpus_in_use(),
            mean_or_blank(delay, started),
            mean_or_blank(completion, completed),
            messages - self.messages,
            bytes - self.bytes,
            share(max_busy),
            share(total_busy / sim.nodes.len() as f64),
        );
        (self.messages, self.bytes, self.time) = (messages, bytes, time);
        self.timeline.line(&line)
    }
}
