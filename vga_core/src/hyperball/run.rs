//! The steps of a run, whatever does the counting.

use super::{Backend, Growth, Steps};
use crate::edge::{EdgeWatch, Snapshot, Sums};
use crate::graph::VisibilityGraph;
use crate::metrics::{depth_columns, Columns, Reach};
use std::time::Instant;

struct Run<'a> {
    graph: &'a VisibilityGraph,
    backend: &'a mut dyn Backend,
    watch: EdgeWatch<'a>,
    started: Instant,
    /// The last step taken. Its sums are left empty until the end, since fetching them takes time.
    last: Snapshot,
    checkpoints: Vec<Snapshot>,
}

/// Take steps until the limit, until there's nothing new to reach, or until `watch` says stop.
pub fn run<'a>(
    graph: &'a VisibilityGraph,
    backend: &'a mut dyn Backend,
    steps: &Steps<'_>,
    watch: EdgeWatch<'a>,
) -> Result<Columns, String> {
    let (last, checkpoints) = (Snapshot::default(), Vec::new());
    let mut run = Run { graph, backend, watch, started: Instant::now(), last, checkpoints };
    while run.step(steps.checkpoints)? && run.last.step != steps.limit {}
    run.finish(steps.limit > 0)
}

impl Run<'_> {
    /// Take a step. Returns whether there's a reason to take another.
    fn step(&mut self, checkpoints: &[usize]) -> Result<bool, String> {
        let step = self.last.step + 1;
        let Growth { reached, any } = self.backend.grow(step)?;
        if checkpoints.contains(&step) {
            self.checkpoints.push(Snapshot { step, reached: reached.clone(), sums: self.backend.sums()? });
        }
        let stop = self.watch.after_step(step, &reached, &self.graph.components, || self.backend.sums())?;
        eprintln!("    [hyperball] step {step}, {:.1} s", self.started.elapsed().as_secs_f64());
        self.last = Snapshot { step, reached, sums: Sums::default() };
        Ok(any && !stop)
    }

    /// The results: the last step's, or the step before the edge's if it stopped there.
    fn finish(mut self, limited: bool) -> Result<Columns, String> {
        self.last.sums = self.backend.sums()?;
        let graph = self.graph;
        let (result, cut_short) = self.watch.finish(self.last, &mut self.checkpoints);
        let mut columns = snapshot_columns(graph, &result, None, limited || cut_short);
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
    depth_columns(graph, step, |node| {
        let component = graph.components.size_around(node);
        if component <= 1 {
            return Reach { nodes: 1, total_depth: 0.0, entropy: 0.0 };
        }
        let nodes = if cut_short { (at.reached[node].round() as usize).max(2) } else { component };
        let others = nodes as f64 - 1.0;
        Reach {
            nodes,
            total_depth: at.sums.depths[node],
            // From the definition, with shares of s / others. Estimates can take it just below 0.
            entropy: (others.log2() - at.sums.shells[node] / others).max(0.0),
        }
    })
}
