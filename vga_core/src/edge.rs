//! Notices when a HyperBall run has reached the edge of the study area.
//!
//! Each step, every node's reach grows. Once it runs into the edge of the study
//! area there is nothing left to add, and from then on the measures describe the
//! area's outline more than the place itself (docs/DEPTH.md). The rule: growth
//! of the median node's reach falls below half of its peak. The step before that
//! is kept, so a run can stop there or carry on without losing it.

/// Result state at one step: (step, cardinalities, distance sums, entropy sums).
pub type Snapshot = (usize, Vec<f64>, Vec<f64>, Vec<f64>);

const GROWTH_THRESHOLD: f64 = 0.5; // of peak growth
const WARM_UP_STEPS: usize = 3;

/// What a run reports after each step.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub step: usize,
    /// Share of the largest connected area that its median node has reached.
    pub reach: f64,
    /// Set once the edge has been reached: the last step before it.
    pub edge_step: Option<usize>,
}

/// Called after each step; return true to stop the run.
pub type OnStep<'a> = Box<dyn FnMut(Step) -> bool + Send + 'a>;

pub struct EdgeWatch<'a> {
    enabled: bool,
    stop_at_edge: bool,
    on_step: Option<OnStep<'a>>,
    previous_median: f64,
    peak_growth: f64,
    before_edge: Option<Snapshot>,
    edge_step: Option<usize>,
    stopped: bool,
}

impl<'a> EdgeWatch<'a> {
    pub fn new(stop_at_edge: bool, on_step: Option<OnStep<'a>>) -> Self {
        EdgeWatch {
            enabled: true,
            stop_at_edge,
            on_step,
            previous_median: 0.0,
            peak_growth: 0.0,
            before_edge: None,
            edge_step: None,
            stopped: false,
        }
    }

    /// Run to the requested depth and report nothing.
    pub fn off() -> Self {
        EdgeWatch { enabled: false, ..EdgeWatch::new(false, None) }
    }

    /// Look at the reach after a step. `sums` fetches the distance and entropy sums,
    /// and is only called if they're needed. Returns true if the run should stop.
    pub fn after_step(
        &mut self,
        step: usize,
        cardinalities: &[f64],
        comp_id: &[u32],
        comp_sizes: &[usize],
        sums: impl FnOnce() -> Result<(Vec<f64>, Vec<f64>), String>,
    ) -> Result<bool, String> {
        if !self.enabled || comp_sizes.is_empty() {
            return Ok(false);
        }
        let largest = (0..comp_sizes.len()).max_by_key(|&c| comp_sizes[c]).unwrap_or(0);
        let median = median_in_component(cardinalities, comp_id, largest as u32);
        self.look_for_edge(step, median, cardinalities, sums)?;
        let report = Step {
            step,
            reach: (median / comp_sizes[largest] as f64).min(1.0),
            edge_step: self.edge_step,
        };
        let asked_to_stop = self.on_step.as_mut().map_or(false, |f| f(report));
        self.stopped = asked_to_stop || (self.stop_at_edge && self.edge_step.is_some());
        Ok(self.stopped)
    }

    /// Keep this step while reach is still growing; note the edge once it isn't.
    fn look_for_edge(
        &mut self,
        step: usize,
        median: f64,
        cardinalities: &[f64],
        sums: impl FnOnce() -> Result<(Vec<f64>, Vec<f64>), String>,
    ) -> Result<(), String> {
        let still_growing = self.still_growing(step, median);
        if step <= WARM_UP_STEPS || self.edge_step.is_some() {
            return Ok(());
        }
        if still_growing {
            let (distances, entropies) = sums()?;
            self.before_edge = Some((step, cardinalities.to_vec(), distances, entropies));
        } else {
            self.edge_step = self.before_edge.as_ref().map(|s| s.0);
        }
        Ok(())
    }

    /// Whether the median reach grew by at least half its fastest growth so far.
    fn still_growing(&mut self, step: usize, median: f64) -> bool {
        let growth = median - self.previous_median;
        self.previous_median = median;
        if step >= 2 {
            self.peak_growth = self.peak_growth.max(growth);
        }
        growth >= GROWTH_THRESHOLD * self.peak_growth
    }

    /// Settle the final result. A run stopped at the edge ends with the step before it;
    /// one that carried on keeps that step as an extra snapshot. The returned flag says
    /// whether the result is cut short of the whole component.
    pub fn finish(self, last: Snapshot, snapshots: &mut Vec<Snapshot>) -> (Snapshot, bool) {
        let before_edge = self.before_edge.filter(|_| self.edge_step.is_some());
        match before_edge {
            Some(snapshot) if self.stopped => {
                snapshots.retain(|s| s.0 <= snapshot.0);
                (snapshot, true)
            }
            Some(snapshot) => {
                if !snapshots.iter().any(|s| s.0 == snapshot.0) {
                    snapshots.push(snapshot);
                }
                (last, false)
            }
            None => (last, self.stopped),
        }
    }
}

fn median_in_component(cardinalities: &[f64], comp_id: &[u32], component: u32) -> f64 {
    let mut values: Vec<f64> = comp_id
        .iter()
        .zip(cardinalities)
        .filter(|(&c, _)| c == component)
        .map(|(_, &v)| v)
        .collect();
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed a watch the reach of a single 1000-node component; returns (watch, last step run).
    fn run<'a>(mut watch: EdgeWatch<'a>, reach: &[f64]) -> (EdgeWatch<'a>, usize) {
        let comp_id = vec![0u32; 1000];
        for (i, &r) in reach.iter().enumerate() {
            let step = i + 1;
            let sums = || Ok((vec![step as f64; 1000], vec![0.0; 1000]));
            if watch.after_step(step, &vec![r; 1000], &comp_id, &[1000], sums).unwrap() {
                return (watch, step);
            }
        }
        (watch, reach.len())
    }

    fn last(step: usize) -> Snapshot {
        (step, vec![1000.0; 1000], vec![0.0; 1000], vec![0.0; 1000])
    }

    // Growth peaks at 200 a step, then drops to 50 at step 7
    const REACH: [f64; 9] = [10.0, 60.0, 200.0, 400.0, 600.0, 800.0, 850.0, 900.0, 1000.0];

    #[test]
    fn stops_at_the_edge_when_asked() {
        let (watch, step) = run(EdgeWatch::new(true, None), &REACH);
        assert_eq!(step, 7);
        let (result, cut_short) = watch.finish(last(7), &mut Vec::new());
        assert_eq!((result.0, cut_short), (6, true));
    }

    #[test]
    fn carrying_on_keeps_the_step_before_the_edge() {
        let mut seen = Vec::new();
        let on_step = Box::new(|s: Step| { seen.push(s.edge_step); false });
        let (watch, step) = run(EdgeWatch::new(false, Some(on_step)), &REACH);
        assert_eq!(step, 9);
        let mut snapshots = Vec::new();
        let (result, cut_short) = watch.finish(last(9), &mut snapshots);
        assert_eq!((result.0, cut_short), (9, false));
        assert_eq!(snapshots.iter().map(|s| s.0).collect::<Vec<_>>(), [6]);
        assert_eq!(seen, [None, None, None, None, None, None, Some(6), Some(6), Some(6)]);
    }

    #[test]
    fn stopping_by_hand_after_the_edge_goes_back_to_it() {
        let (watch, step) = run(EdgeWatch::new(false, Some(Box::new(|s: Step| s.step == 8))), &REACH);
        assert_eq!(step, 8);
        let mut snapshots = vec![last(3), last(8)];
        assert_eq!(watch.finish(last(8), &mut snapshots).0 .0, 6);
        assert_eq!(snapshots.len(), 1, "steps past the edge are dropped");
    }

    #[test]
    fn stopping_by_hand_before_the_edge_keeps_the_current_step() {
        let (watch, _) = run(EdgeWatch::new(false, Some(Box::new(|s: Step| s.step == 4))), &REACH);
        let (result, cut_short) = watch.finish(last(4), &mut Vec::new());
        assert_eq!((result.0, cut_short), (4, true));
    }

    #[test]
    fn off_never_stops() {
        assert_eq!(run(EdgeWatch::off(), &REACH).1, 9);
    }
}
