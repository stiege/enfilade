//! The steps of a run, whatever does the counting, and the measures from its counts.

use super::{Backend, Growth, Steps};
use crate::edge::{EdgeWatch, Snapshot, Sums};
use crate::graph::VisibilityGraph;
use crate::metrics::{controllability, depth_columns, log_factorial, Columns, Reach, Spread};
use std::time::Instant;

struct Run<'a> {
    graph: &'a VisibilityGraph,
    backend: &'a mut dyn Backend,
    watch: EdgeWatch<'a>,
    started: Instant,
    /// The last step taken. Its sums are left empty until the end, since fetching them takes time.
    last: Snapshot,
    checkpoints: Vec<Snapshot>,
    /// Nodes counted within one step, and within two.
    first_two: Vec<Vec<f64>>,
}

/// Take steps until the limit, until there's nothing new to reach, or until `watch` says stop.
pub fn run<'a>(
    graph: &'a VisibilityGraph,
    backend: &'a mut dyn Backend,
    steps: &Steps<'_>,
    watch: EdgeWatch<'a>,
) -> Result<Columns, String> {
    let n = graph.n_nodes();
    let last = Snapshot { reached: vec![1.0; n], log_factorials: vec![0.0; n], ..Snapshot::default() };
    let (started, checkpoints, first_two) = (Instant::now(), Vec::new(), Vec::new());
    let mut run = Run { graph, backend, watch, started, last, checkpoints, first_two };
    while run.step(steps.checkpoints)? && run.last.step != steps.limit {}
    run.finish(steps.limit > 0)
}

impl Run<'_> {
    /// Take a step. Returns whether there's a reason to take another.
    fn step(&mut self, checkpoints: &[usize]) -> Result<bool, String> {
        let step = self.last.step + 1;
        let Growth { reached, any } = self.backend.grow(step)?;
        let log_factorials = self.add_log_factorials(step, &reached);
        let mut snapshot = || {
            let (reached, log_factorials) = (reached.clone(), log_factorials.clone());
            Ok::<_, String>(Snapshot { step, reached, sums: self.backend.sums()?, log_factorials })
        };
        if checkpoints.contains(&step) {
            self.checkpoints.push(snapshot()?);
        }
        let stop = self.watch.after_step(step, &reached, &self.graph.components, snapshot)?;
        eprintln!("    [hyperball] step {step}, {:.1} s", self.started.elapsed().as_secs_f64());
        if step <= 2 {
            self.first_two.push(reached.clone());
        }
        self.last = Snapshot { step, reached, sums: Sums::default(), log_factorials };
        Ok(any && !stop)
    }

    /// The last step's log factorials, plus those of the nodes that `reached` adds. Like the
    /// sums, they leave out the first step.
    fn add_log_factorials(&mut self, step: usize, reached: &[f64]) -> Vec<f64> {
        let mut totals = std::mem::take(&mut self.last.log_factorials);
        if step > 1 {
            let each = log_factorial(step);
            for ((total, now), before) in totals.iter_mut().zip(reached).zip(&self.last.reached) {
                *total += each * (now - before).max(0.0);
            }
        }
        totals
    }

    /// The results: the last step's, or the step before the edge's if it stopped there.
    fn finish(mut self, limited: bool) -> Result<Columns, String> {
        self.last.sums = self.backend.sums()?;
        if self.last.step < 2 {
            self.first_two.push(self.backend.grow(2)?.reached);
        }
        let graph = self.graph;
        let [within_one, within_two] = &self.first_two[..] else { unreachable!("both steps are taken") };
        let counts = Counts { graph, within_one };
        let (result, cut_short) = self.watch.finish(self.last, &mut self.checkpoints);
        let mut columns = counts.columns(&result, None, limited || cut_short);
        // What a node's neighbours see between them is what's within two steps, as long as every
        // neighbour is seen by another, as in any real plan
        let seen = |node| (1 + graph.degree(node) + counts.beyond_first(node, within_two[node])) as f64;
        columns.push(controllability(graph, seen));
        let sizes = (0..graph.n_nodes()).map(|node| graph.components.size_around(node) as f64).collect();
        columns.push(("Visual Component Size".into(), sizes));
        for checkpoint in &self.checkpoints {
            columns.extend(counts.columns(checkpoint, Some(checkpoint.step), true));
        }
        Ok(columns)
    }
}

/// Turns counts into measures.
///
/// A count is off by a few percent. That matters most where nearly everything is one step away,
/// since integration then depends on the few nodes that aren't. But counts of mostly the same
/// nodes are off by nearly the same number, which cancels in the growth from one to the next. So
/// everything here is a node's neighbours, known exactly, plus the growth since the first step.
struct Counts<'a> {
    graph: &'a VisibilityGraph,
    /// Nodes counted within one step.
    within_one: &'a [f64],
}

impl Counts<'_> {
    /// How many nodes are more than one step away, for a count of `reached` within two or more.
    fn beyond_first(&self, node: usize, reached: f64) -> usize {
        let all_beyond = self.graph.components.size_around(node) - 1 - self.graph.degree(node);
        let growth = (reached - self.within_one[node]).round() as usize;
        // There's always one at two steps, if there are any
        growth.clamp(all_beyond.min(1), all_beyond)
    }

    /// The measures at one step. `cut_short` says that there may be more to reach.
    fn columns(&self, at: &Snapshot, step: Option<usize>, cut_short: bool) -> Columns {
        depth_columns(self.graph.n_nodes(), step, |node| {
            let (first, component) = (self.graph.degree(node), self.graph.components.size_around(node));
            let beyond = match (at.step, cut_short) {
                (1, _) => 0,
                (_, true) => self.beyond_first(node, at.reached[node]),
                (_, false) => component - 1 - first,
            };
            Reach::from_parts(first, beyond, &self.spread_beyond_first(at, node))
        })
    }

    /// How the nodes beyond the first step spread across depths, going by the counts.
    fn spread_beyond_first(&self, at: &Snapshot, node: usize) -> Spread {
        let counted = at.reached[node] - self.within_one[node];
        if counted <= 0.0 {
            return Spread { mean_depth: 2.0, entropy: 0.0, log_factorial: log_factorial(2) };
        }
        Spread {
            mean_depth: at.sums.depths[node] / counted,
            // From the definition, with shares of s / counted. Rounding can take it just below 0.
            entropy: (counted.log2() - at.sums.shells[node] / counted).max(0.0),
            log_factorial: at.log_factorials[node] / counted,
        }
    }
}
