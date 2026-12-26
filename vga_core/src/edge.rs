//! Notices when a HyperBall run has reached the edge of the study area.
//!
//! Each step, every node's reach grows. Once it runs into the edge of the study
//! area there is nothing left to add, and from then on the measures describe the
//! area's outline more than the place itself (docs/DEPTH.md). The rule: growth
//! of the median node's reach falls below half of its peak. The step before that
//! is kept, so a run can stop there or carry on without losing it.

use crate::components::Components;

/// Share of peak growth below which reach has stopped growing.
const STILL_GROWING: f64 = 0.5;
const WARM_UP_STEPS: usize = 3;

/// Totals over the steps so far, for each node. They leave out the first step, which is known
/// exactly: a node's neighbours are one step away.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sums {
    /// Steps to each node reached, added up.
    pub depths: Vec<f64>,
    /// s log2 s for the number of nodes s newly reached at each step, added up. Gives the entropy.
    pub shells: Vec<f64>,
}

/// The state of a run after one of its steps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub step: usize,
    /// Nodes each node has reached, itself included, as counted.
    pub reached: Vec<f64>,
    pub sums: Sums,
    /// log2((d + 1)!) for each node reached at depth d, added up as in `sums`. Gives the
    /// relativised entropy.
    pub log_factorials: Vec<f64>,
}

/// What a run reports after each step.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub step: usize,
    /// Share of the largest component that its median node has reached.
    pub reach: f64,
    /// Set once the edge has been reached: the last step before it.
    pub edge_step: Option<usize>,
}

/// Called after each step; return true to stop the run.
pub type OnStep<'a> = Box<dyn FnMut(Progress) -> bool + Send + 'a>;

pub struct EdgeWatch<'a> {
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
            stop_at_edge,
            on_step,
            previous_median: 0.0,
            peak_growth: 0.0,
            before_edge: None,
            edge_step: None,
            stopped: false,
        }
    }

    /// Look at how far nodes have reached after a step. `snapshot` takes a copy of the run's state,
    /// and is only called if it's needed. Returns true if the run should stop.
    pub fn after_step(
        &mut self,
        step: usize,
        reached: &[f64],
        components: &Components,
        snapshot: impl FnOnce() -> Result<Snapshot, String>,
    ) -> Result<bool, String> {
        let Some(largest) = components.largest() else { return Ok(false) };
        let median = median_in(largest, reached, components);
        if self.still_growing(step, median) {
            self.before_edge = Some(snapshot()?);
        }
        let progress = Progress {
            step,
            reach: (median / components.sizes[largest as usize] as f64).min(1.0),
            edge_step: self.edge_step,
        };
        let asked_to_stop = self.on_step.as_mut().is_some_and(|report| report(progress));
        self.stopped = asked_to_stop || (self.stop_at_edge && self.edge_step.is_some());
        Ok(self.stopped)
    }

    /// Whether reach is still growing after the warm-up, so this step is worth keeping. Notes
    /// the edge the first time it isn't.
    fn still_growing(&mut self, step: usize, median: f64) -> bool {
        let growth = median - self.previous_median;
        self.previous_median = median;
        if step >= 2 {
            self.peak_growth = self.peak_growth.max(growth);
        }
        if step <= WARM_UP_STEPS || self.edge_step.is_some() {
            return false;
        }
        let growing = growth >= STILL_GROWING * self.peak_growth;
        if !growing {
            self.edge_step = self.before_edge.as_ref().map(|s| s.step);
        }
        growing
    }

    /// Settle the final result. A run stopped at the edge ends with the step before it; one
    /// that carried on keeps that step as an extra checkpoint. The returned flag says whether
    /// the result is cut short, with some nodes left to reach.
    pub fn finish(self, last: Snapshot, checkpoints: &mut Vec<Snapshot>) -> (Snapshot, bool) {
        let before_edge = self.before_edge.filter(|_| self.edge_step.is_some());
        match before_edge {
            Some(snapshot) if self.stopped => {
                checkpoints.retain(|c| c.step <= snapshot.step);
                (snapshot, true)
            }
            Some(snapshot) => {
                if !checkpoints.iter().any(|c| c.step == snapshot.step) {
                    checkpoints.push(snapshot);
                }
                (last, false)
            }
            None => (last, self.stopped),
        }
    }
}

fn median_in(component: u32, values: &[f64], components: &Components) -> f64 {
    let in_component = components.of_node.iter().zip(values).filter(|(&c, _)| c == component);
    let mut values: Vec<f64> = in_component.map(|(_, &value)| value).collect();
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODES: usize = 1000;
    // Growth peaks at 200 a step, then drops to 50 at step 7
    const REACH: [f64; 9] = [10.0, 60.0, 200.0, 400.0, 600.0, 800.0, 850.0, 900.0, 1000.0];

    /// Show a watch the reach of one component step by step; returns it and the last step run.
    fn run(watch: EdgeWatch<'_>) -> (EdgeWatch<'_>, usize) {
        run_through(&REACH, watch)
    }

    fn run_through<'a>(reach: &[f64], mut watch: EdgeWatch<'a>) -> (EdgeWatch<'a>, usize) {
        let components = Components { of_node: vec![0; NODES], sizes: vec![NODES] };
        for (&reach, step) in reach.iter().zip(1..) {
            if watch.after_step(step, &[reach; NODES], &components, || Ok(at(step))).unwrap() {
                return (watch, step);
            }
        }
        (watch, reach.len())
    }

    #[test]
    fn the_edge_is_where_growth_halves_leaving_out_the_first_step() {
        // Grows by 500, which doesn't count, then 100, 100, 60, 60 and 40
        let (watch, step) = run_through(&[500.0, 600.0, 700.0, 760.0, 820.0, 860.0], EdgeWatch::new(true, None));
        assert_eq!(step, 6);
        assert_eq!(watch.finish(at(6), &mut Vec::new()).0.step, 5);
    }

    fn at(step: usize) -> Snapshot {
        Snapshot { step, ..Snapshot::default() }
    }

    fn stopping_at(step: usize) -> EdgeWatch<'static> {
        EdgeWatch::new(false, Some(Box::new(move |p| p.step == step)))
    }

    #[test]
    fn stops_at_the_edge_when_asked() {
        let (watch, step) = run(EdgeWatch::new(true, None));
        assert_eq!(step, 7);
        let (result, cut_short) = watch.finish(at(7), &mut Vec::new());
        assert_eq!((result.step, cut_short), (6, true));
    }

    #[test]
    fn carrying_on_keeps_the_step_before_the_edge() {
        let mut seen = Vec::new();
        let (watch, step) = run(EdgeWatch::new(false, Some(Box::new(|p| {
            seen.push(p.edge_step);
            false
        }))));
        assert_eq!(step, 9);
        let mut checkpoints = Vec::new();
        let (result, cut_short) = watch.finish(at(9), &mut checkpoints);
        assert_eq!((result.step, cut_short), (9, false));
        assert_eq!(checkpoints.iter().map(|c| c.step).collect::<Vec<_>>(), [6]);
        assert_eq!(seen, [None, None, None, None, None, None, Some(6), Some(6), Some(6)]);
    }

    #[test]
    fn stopping_by_hand_after_the_edge_goes_back_to_it() {
        let (watch, step) = run(stopping_at(8));
        assert_eq!(step, 8);
        let mut checkpoints = vec![at(3), at(8)];
        assert_eq!(watch.finish(at(8), &mut checkpoints).0.step, 6);
        assert_eq!(checkpoints, [at(3)], "steps past the edge are dropped");
    }

    #[test]
    fn stopping_by_hand_before_the_edge_keeps_the_current_step() {
        let (watch, _) = run(stopping_at(4));
        let (result, cut_short) = watch.finish(at(4), &mut Vec::new());
        assert_eq!((result.step, cut_short), (4, true));
    }
}
