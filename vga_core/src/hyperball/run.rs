//! The steps of a run, whatever does the counting.

use super::{Backend, Growth, Steps};
use crate::edge::{EdgeWatch, Snapshot, Sums};
use crate::graph::VisibilityGraph;
use crate::metrics::{controllability, depth_columns, log_factorial, Columns, Reach};
use std::time::Instant;

struct Run<'a> {
    graph: &'a VisibilityGraph,
    backend: &'a mut dyn Backend,
    watch: EdgeWatch<'a>,
    started: Instant,
    /// The last step taken. Its sums are left empty until the end, since fetching them takes time.
    last: Snapshot,
    checkpoints: Vec<Snapshot>,
    /// Nodes reached within two steps, for controllability. That's what a node's neighbours see
    /// between them, as long as every neighbour is seen by another, as in any real plan.
    within_two: Vec<f64>,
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
    let (started, checkpoints, within_two) = (Instant::now(), Vec::new(), Vec::new());
    let mut run = Run { graph, backend, watch, started, last, checkpoints, within_two };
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
        if step == 2 {
            self.within_two.clone_from(&reached);
        }
        self.last = Snapshot { step, reached, sums: Sums::default(), log_factorials };
        Ok(any && !stop)
    }

    /// The last step's log factorials, plus those of the nodes that `reached` adds. How many are
    /// one step away is known exactly.
    fn add_log_factorials(&mut self, step: usize, reached: &[f64]) -> Vec<f64> {
        let each = log_factorial(step);
        let mut totals = std::mem::take(&mut self.last.log_factorials);
        for (node, total) in totals.iter_mut().enumerate() {
            let new = if step == 1 { self.graph.degree(node) as f64 } else { reached[node] - self.last.reached[node] };
            *total += each * new.max(0.0);
        }
        totals
    }

    /// The results: the last step's, or the step before the edge's if it stopped there.
    fn finish(mut self, limited: bool) -> Result<Columns, String> {
        self.last.sums = self.backend.sums()?;
        if self.last.step < 2 {
            self.within_two = self.backend.grow(2)?.reached;
        }
        let graph = self.graph;
        let (result, cut_short) = self.watch.finish(self.last, &mut self.checkpoints);
        let mut columns = snapshot_columns(graph, &result, None, limited || cut_short);
        columns.push(controllability(graph, |node| self.within_two[node]));
        let sizes = (0..graph.n_nodes()).map(|node| graph.components.size_around(node) as f64).collect();
        columns.push(("Visual Component Size".into(), sizes));
        for checkpoint in &self.checkpoints {
            columns.extend(snapshot_columns(graph, checkpoint, Some(checkpoint.step), true));
        }
        Ok(columns)
    }
}

/// The measures at one step. With nothing left to reach, a node's count is the size of its
/// component, which is known exactly; `cut_short` says that isn't so.
fn snapshot_columns(graph: &VisibilityGraph, at: &Snapshot, step: Option<usize>, cut_short: bool) -> Columns {
    depth_columns(graph.n_nodes(), step, |node| {
        let component = graph.components.size_around(node);
        if component <= 1 {
            return Reach { nodes: 1, ..Reach::default() };
        }
        let nodes = if cut_short { (at.reached[node].round() as usize).max(2) } else { component };
        let others = nodes as f64 - 1.0;
        Reach {
            nodes,
            total_depth: at.sums.depths[node],
            // From the definition, with shares of s / others. Estimates can take it just below 0.
            entropy: (others.log2() - at.sums.shells[node] / others).max(0.0),
            log_factorial: at.log_factorials[node] / others,
        }
    })
}
