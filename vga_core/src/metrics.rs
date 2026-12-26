//! The space syntax measures, exactly as depthmapX defines them (see NOTICE.md).
//!
//! Local measures need only a node's neighbours. The others depend on how many steps
//! away the rest of the graph is: here from a full search from every node, or in
//! `hyperball` from estimates. Undefined integration values are -1.

use crate::graph::VisibilityGraph;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Named results, one value a node.
pub type Columns = Vec<(String, Vec<f64>)>;

const LOCAL_MEASURES: [&str; 5] = [
    "Connectivity",
    "Visual Control",
    "Visual Controllability",
    "Visual Clustering Coefficient",
    "Point Second Moment",
];

/// Measures that depend on how many steps you look.
const DEPTH_MEASURES: [&str; 8] = [
    "Visual Node Count",
    "Visual Mean Depth",
    "Visual Integration [HH]",
    "Visual Integration [Tekl]",
    "Visual Integration [P-value]",
    "Point First Moment",
    "Visual Entropy",
    "Visual Relativised Entropy",
];

/// Threads for searching. Large graphs are read from disk as needed, and more readers than
/// this only push each other's pages out of memory. It also leaves some for the QGIS window.
/// On a 20-thread i7-12700H, going from 4 to 14 threads took an 8,100-node graph with 3.9M
/// edges from 14.3 s to 8.1 s; all 20 took 7.5 s.
pub const SEARCH_THREADS: usize = 12;
const PROGRESS_EVERY: usize = 10_000;

/// Values for DEPTH_MEASURES, in order.
type DepthValues = [f64; DEPTH_MEASURES.len()];

const NOTHING_REACHED: DepthValues = [1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0];

/// What a node reaches within some number of steps.
pub struct Reach {
    /// Nodes reached, itself included.
    pub nodes: usize,
    /// Steps to each of them, added up.
    pub total_depth: f64,
    /// Entropy in bits of how they spread across depths.
    pub entropy: f64,
}

impl Reach {
    fn values(&self, degree: usize) -> DepthValues {
        if self.nodes <= 1 {
            return NOTHING_REACHED;
        }
        let nodes = self.nodes as f64;
        let mean_depth = self.total_depth / (nodes - 1.0);
        [
            nodes,
            mean_depth,
            integration_hh(mean_depth, nodes),
            integration_tekl(self.total_depth, nodes),
            integration_p(mean_depth, nodes),
            mean_depth * degree as f64,
            self.entropy,
            self.entropy / nodes.log2(),
        ]
    }
}

/// Relative asymmetry: 0 if everything is one step away, 1 if it's all in a line.
fn relative_asymmetry(mean_depth: f64, nodes: f64) -> f64 {
    2.0 * (mean_depth - 1.0) / (nodes - 2.0)
}

/// Hillier and Hanson: relative asymmetry against that of a diamond-shaped graph as big.
fn integration_hh(mean_depth: f64, nodes: f64) -> f64 {
    let asymmetry = relative_asymmetry(mean_depth, nodes);
    if nodes <= 2.0 || asymmetry <= 0.0 {
        return -1.0;
    }
    let diamond = 2.0 * (nodes * (((nodes + 2.0) / 3.0).log2() - 1.0) + 1.0) / ((nodes - 1.0) * (nodes - 2.0));
    diamond / asymmetry
}

/// Teklenburg, as depthmapX computes it (`teklinteg` in genlib/pafmath.h).
fn integration_tekl(total_depth: f64, nodes: f64) -> f64 {
    let excess = total_depth - nodes + 1.0;
    if nodes <= 2.0 || excess <= 1.0 {
        return -1.0;
    }
    (0.5 * (nodes - 2.0)).ln() / excess.ln()
}

fn integration_p(mean_depth: f64, nodes: f64) -> f64 {
    if nodes <= 2.0 || mean_depth <= 0.0 {
        return -1.0;
    }
    (1.0 - relative_asymmetry(mean_depth, nodes)).max(0.0)
}

/// Turn one row of values per node into named columns.
fn to_columns<const N: usize>(names: [&str; N], rows: &[[f64; N]]) -> Columns {
    names.iter().enumerate().map(|(i, name)| (name.to_string(), rows.iter().map(|row| row[i]).collect())).collect()
}

/// The depth-dependent measures as columns. If given, `step` goes in their names: "... [d=3]".
pub fn depth_columns(graph: &VisibilityGraph, step: Option<usize>, reach: impl Fn(usize) -> Reach + Sync) -> Columns {
    let rows: Vec<DepthValues> =
        (0..graph.n_nodes()).into_par_iter().map(|node| reach(node).values(graph.degree(node))).collect();
    named_for(step, to_columns(DEPTH_MEASURES, &rows))
}

fn named_for(step: Option<usize>, mut columns: Columns) -> Columns {
    if let Some(step) = step {
        for (name, _) in &mut columns {
            *name = format!("{name} [d={step}]");
        }
    }
    columns
}

/// Measures of each node's own neighbourhood. The clustering coefficient takes time
/// proportional to the square of the number of neighbours, and is 0 unless asked for.
pub fn local_measures(graph: &VisibilityGraph, clustering: bool) -> Columns {
    let rows: Vec<_> = (0..graph.n_nodes())
        .into_par_iter()
        .map(|node| {
            let degree = graph.degree(node) as f64;
            let control = graph.neighbors(node).map(|n| share(graph.degree(n))).sum();
            let coefficient = if clustering { clustering_coefficient(graph, node) } else { 0.0 };
            [degree, control, share(graph.degree(node)), coefficient, degree]
        })
        .collect();
    to_columns(LOCAL_MEASURES, &rows)
}

/// The share of a node's view that each of its neighbours has.
fn share(degree: usize) -> f64 {
    if degree > 0 { 1.0 / degree as f64 } else { 0.0 }
}

/// Share of a node's pairs of neighbours that also see each other.
fn clustering_coefficient(graph: &VisibilityGraph, node: usize) -> f64 {
    let neighbors: Vec<usize> = graph.neighbors(node).collect();
    let k = neighbors.len();
    if k < 2 {
        return 0.0;
    }
    let mut pairs = 0u64;
    for (i, &a) in neighbors.iter().enumerate() {
        let seen_by_a: Vec<usize> = graph.neighbors(a).collect();
        pairs += neighbors[i + 1..].iter().filter(|b| seen_by_a.binary_search(b).is_ok()).count() as u64;
    }
    2.0 * pairs as f64 / (k as f64 * (k as f64 - 1.0))
}

/// The depth-dependent measures, found by searching from every node up to `max_depth`
/// steps (0 for no limit). `checkpoints` are shorter depths to report as well: they come
/// from the same searches.
pub fn exact_measures(graph: &VisibilityGraph, max_depth: usize, checkpoints: &[usize]) -> Columns {
    let shells = all_shells(graph, max_depth);
    let mut columns = depth_columns(graph, None, |node| reach_within(&shells[node], usize::MAX));
    for &step in checkpoints {
        columns.extend(depth_columns(graph, Some(step), |node| reach_within(&shells[node], step)));
    }
    columns
}

/// Number of nodes at each depth, 1 upwards, from every node.
fn all_shells(graph: &VisibilityGraph, max_depth: usize) -> Vec<Vec<u64>> {
    let n = graph.n_nodes();
    let threads = rayon::ThreadPoolBuilder::new()
        .num_threads(SEARCH_THREADS)
        .build()
        .expect("the system can start search threads");
    let started = Instant::now();
    let done = AtomicUsize::new(0);
    let search = |node| {
        let shells = shells_from(graph, node, max_depth);
        let done = done.fetch_add(1, Ordering::Relaxed) + 1;
        if done % PROGRESS_EVERY == 0 {
            eprintln!("    [exact] {done}/{n} nodes, {:.0} s", started.elapsed().as_secs_f64());
        }
        shells
    };
    threads.install(|| (0..n).into_par_iter().map(search).collect())
}

/// Breadth-first search from one node.
fn shells_from(graph: &VisibilityGraph, source: usize, max_depth: usize) -> Vec<u64> {
    const UNSEEN: u32 = u32::MAX;
    let mut depth_of = vec![UNSEEN; graph.n_nodes()];
    depth_of[source] = 0;
    let mut queue = VecDeque::from([source]);
    let mut shells = Vec::new();
    while let Some(node) = queue.pop_front() {
        let depth = depth_of[node] as usize;
        if max_depth > 0 && depth >= max_depth {
            break; // nodes come out in order of depth, so the rest are no nearer
        }
        for neighbor in graph.neighbors(node) {
            if depth_of[neighbor] == UNSEEN {
                depth_of[neighbor] = depth as u32 + 1;
                queue.push_back(neighbor);
                if shells.len() == depth {
                    shells.push(0);
                }
                shells[depth] += 1;
            }
        }
    }
    shells
}

fn reach_within(shells: &[u64], steps: usize) -> Reach {
    let shells = &shells[..shells.len().min(steps)];
    let others: u64 = shells.iter().sum();
    let total_depth: u64 = shells.iter().zip(1..).map(|(count, depth)| count * depth).sum();
    let mut entropy = 0.0;
    for &count in shells {
        let p = count as f64 / others as f64;
        entropy -= p * p.log2();
    }
    Reach { nodes: others as usize + 1, total_depth: total_depth as f64, entropy }
}

/// Look up a column by name.
#[cfg(test)]
pub fn column<'a>(columns: &'a Columns, name: &str) -> &'a [f64] {
    &columns.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no column '{name}'")).1
}

#[cfg(test)]
pub fn line_graph(n: usize) -> VisibilityGraph {
    let n = n as i32;
    let neighbors: Vec<Vec<i32>> =
        (0..n).map(|v| [v - 1, v + 1].into_iter().filter(|u| (0..n).contains(u)).collect()).collect();
    VisibilityGraph::from_neighbors(&neighbors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> VisibilityGraph {
        VisibilityGraph::from_neighbors(&[vec![1, 2], vec![0, 2], vec![0, 1]])
    }

    #[test]
    fn local_measures_of_a_triangle() {
        let local = local_measures(&triangle(), true);
        for (name, value) in LOCAL_MEASURES.iter().zip([2.0, 1.0, 0.5, 1.0, 2.0]) {
            assert_eq!(column(&local, name), [value; 3], "{name}");
        }
        assert_eq!(column(&local_measures(&triangle(), false), "Visual Clustering Coefficient"), [0.0; 3]);
    }

    #[test]
    fn everything_one_step_away_has_no_integration() {
        let exact = exact_measures(&triangle(), 0, &[]);
        assert_eq!(column(&exact, "Visual Mean Depth"), [1.0; 3]);
        assert_eq!(column(&exact, "Visual Integration [HH]"), [-1.0; 3]);
        assert_eq!(column(&exact, "Visual Integration [P-value]"), [1.0; 3]);
    }

    #[test]
    fn a_line_of_four_by_hand() {
        let exact = exact_measures(&line_graph(4), 0, &[]);
        assert_eq!(column(&exact, "Visual Node Count"), [4.0; 4]);
        assert_eq!(column(&exact, "Visual Mean Depth")[..2], [2.0, 4.0 / 3.0]);
        assert_eq!(column(&exact, "Point First Moment")[..2], [2.0, 8.0 / 3.0]);
        // From the end, one node at each of three depths
        assert!((column(&exact, "Visual Entropy")[0] - 3f64.log2()).abs() < 1e-12);
        // In a line from the end, asymmetry is 1; the diamond value for 4 nodes is (4(log2(2) - 1) + 1) / 3
        assert!((column(&exact, "Visual Integration [HH]")[0] - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(column(&exact, "Visual Integration [P-value]")[0], 0.0);
        // ln((4 - 2) / 2) = 0
        assert_eq!(column(&exact, "Visual Integration [Tekl]")[0], 0.0);
    }

    #[test]
    fn a_lone_node_reaches_nothing() {
        let graph = VisibilityGraph::from_neighbors(&[vec![1], vec![0], vec![]]);
        let exact = exact_measures(&graph, 0, &[2]);
        for (name, value) in DEPTH_MEASURES.iter().zip(NOTHING_REACHED) {
            assert_eq!(column(&exact, name)[2], value, "{name}");
            assert_eq!(column(&exact, &format!("{name} [d=2]"))[2], value, "{name}");
        }
    }

    #[test]
    fn checkpoints_match_separate_runs() {
        let graph = line_graph(9);
        let steps = [2, 3, 5, 20]; // 20 is past the end
        let together = exact_measures(&graph, 0, &steps);
        for step in steps {
            let alone = exact_measures(&graph, step, &[]);
            for name in DEPTH_MEASURES {
                assert_eq!(column(&together, &format!("{name} [d={step}]")), column(&alone, name), "{name} at {step}");
            }
        }
    }
}
