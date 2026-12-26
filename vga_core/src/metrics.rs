//! The space syntax measures, exactly as depthmapX defines them (see NOTICE.md).
//!
//! Local measures need only a node's neighbours. The others depend on how many steps
//! away the rest of the graph is: here from a full search from every node, or in
//! `hyperball` from estimates. Undefined integration values are -1.

use crate::geometry::Point;
use crate::graph::VisibilityGraph;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::LOG2_E;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// Named results, one value a node.
pub type Columns = Vec<(String, Vec<f64>)>;

const LOCAL_MEASURES: [&str; 5] = [
    "Connectivity",
    "Visual Control",
    "Visual Clustering Coefficient",
    "Point First Moment",
    "Point Second Moment",
];

/// Needs the neighbours' neighbours, which is a search of two steps.
pub const CONTROLLABILITY: &str = "Visual Controllability";

/// Measures that depend on how many steps you look.
const DEPTH_MEASURES: [&str; 7] = [
    "Visual Node Count",
    "Visual Mean Depth",
    "Visual Integration [HH]",
    "Visual Integration [Tekl]",
    "Visual Integration [P-value]",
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

const NOTHING_REACHED: DepthValues = [1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0];

/// What a node reaches within some number of steps.
#[derive(Default)]
pub struct Reach {
    /// Nodes reached, itself included.
    pub nodes: usize,
    /// Steps to each of them, added up.
    pub total_depth: f64,
    /// Entropy in bits of how they spread across depths.
    pub entropy: f64,
    /// log2((d + 1)!) for a node reached at depth d, on average.
    pub log_factorial: f64,
}

/// How some nodes spread across depths.
pub struct Spread {
    pub mean_depth: f64,
    /// In bits.
    pub entropy: f64,
    /// log2((d + 1)!) for a node at depth d, on average.
    pub log_factorial: f64,
}

impl Reach {
    /// From `first` nodes one step away and `beyond` further off, the latter spread as given.
    pub fn from_parts(first: usize, beyond: usize, spread: &Spread) -> Self {
        let others = (first + beyond) as f64;
        if others == 0.0 {
            return Reach { nodes: 1, ..Reach::default() };
        }
        let (near, far) = (first as f64 / others, beyond as f64 / others);
        let term = |share: f64| if share > 0.0 { -share * share.log2() } else { 0.0 };
        Reach {
            nodes: 1 + first + beyond,
            total_depth: first as f64 + beyond as f64 * spread.mean_depth,
            entropy: term(near) + term(far) + far * spread.entropy,
            log_factorial: near * log_factorial(1) + far * spread.log_factorial,
        }
    }

    fn values(&self) -> DepthValues {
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
            self.entropy,
            self.relativised_entropy(mean_depth),
        ]
    }

    /// How far the spread across depths is from the one expected for this mean depth m: the sum
    /// over depths d of p log2(p / q), where q = m^d e^-m / (d + 1)!. That's a Poisson
    /// distribution but for the d + 1, which is depthmapX's.
    fn relativised_entropy(&self, mean_depth: f64) -> f64 {
        self.log_factorial - self.entropy + mean_depth * (LOG2_E - mean_depth.log2())
    }
}

/// log2((depth + 1)!), for `Reach::log_factorial`.
pub fn log_factorial(depth: usize) -> f64 {
    (2..=depth + 1).map(|i| (i as f64).log2()).sum()
}

/// Relative asymmetry: 0 if everything is one step away, 1 if it's all in a line.
fn relative_asymmetry(mean_depth: f64, nodes: f64) -> f64 {
    2.0 * (mean_depth - 1.0) / (nodes - 2.0)
}

/// Relative asymmetry against that of a diamond-shaped graph as big (Hillier and Hanson).
fn integration_hh(mean_depth: f64, nodes: f64) -> f64 {
    relativise(nodes * (((nodes + 2.0) / 3.0).log2() - 1.0) + 1.0, mean_depth, nodes)
}

/// Relative asymmetry against that of a pyramid-shaped graph as big.
fn integration_p(mean_depth: f64, nodes: f64) -> f64 {
    relativise(nodes - nodes.log2() - 1.0, mean_depth, nodes)
}

/// `reference` is the reference graph's own asymmetry, before scaling for its size.
fn relativise(reference: f64, mean_depth: f64, nodes: f64) -> f64 {
    let asymmetry = relative_asymmetry(mean_depth, nodes);
    if nodes <= 2.0 || asymmetry <= 0.0 {
        return -1.0;
    }
    2.0 * reference / ((nodes - 1.0) * (nodes - 2.0)) / asymmetry
}

/// Teklenburg, as depthmapX computes it (`teklinteg` in genlib/pafmath.h).
fn integration_tekl(total_depth: f64, nodes: f64) -> f64 {
    let excess = total_depth - nodes + 1.0;
    if nodes <= 2.0 || excess <= 1.0 {
        return -1.0;
    }
    (0.5 * (nodes - 2.0)).ln() / excess.ln()
}

/// Turn one row of values per node into named columns.
fn to_columns<const N: usize>(names: [&str; N], rows: &[[f64; N]]) -> Columns {
    names.iter().enumerate().map(|(i, name)| (name.to_string(), rows.iter().map(|row| row[i]).collect())).collect()
}

/// The depth-dependent measures as columns. If given, `step` goes in their names: "... [d=3]".
pub fn depth_columns(n_nodes: usize, step: Option<usize>, reach: impl Fn(usize) -> Reach + Sync) -> Columns {
    let rows: Vec<DepthValues> = (0..n_nodes).into_par_iter().map(|node| reach(node).values()).collect();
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

/// Measures of each node's own neighbourhood. `points` are the nodes' positions, for the moments:
/// the distances to its neighbours, and their squares, added up. The clustering coefficient takes
/// time proportional to the square of the number of neighbours, and is 0 unless asked for.
pub fn local_measures(graph: &VisibilityGraph, points: &[Point], clustering: bool) -> Columns {
    let rows: Vec<_> = (0..graph.n_nodes())
        .into_par_iter()
        .map(|node| {
            let (mut control, mut first_moment, mut second_moment) = (0.0, 0.0, 0.0);
            for neighbor in graph.neighbors(node) {
                let (dx, dy) = (points[neighbor].x - points[node].x, points[neighbor].y - points[node].y);
                control += share(graph.degree(neighbor));
                first_moment += dx.hypot(dy);
                second_moment += dx * dx + dy * dy;
            }
            let coefficient = if clustering { clustering_coefficient(graph, node) } else { 0.0 };
            [graph.degree(node) as f64, control, coefficient, first_moment, second_moment]
        })
        .collect();
    to_columns(LOCAL_MEASURES, &rows)
}

/// What a node sees, as a share of everything its neighbours see. `seen` gives the latter.
pub fn controllability(graph: &VisibilityGraph, seen: impl Fn(usize) -> f64 + Sync) -> (String, Vec<f64>) {
    let value = |node| if graph.degree(node) > 0 { (graph.degree(node) as f64 / seen(node)).min(1.0) } else { 0.0 };
    (CONTROLLABILITY.into(), (0..graph.n_nodes()).into_par_iter().map(value).collect())
}

/// How many nodes a node's neighbours see between them.
fn seen_by_neighbors(graph: &VisibilityGraph, node: usize) -> usize {
    let mut seen = vec![false; graph.n_nodes()];
    for neighbor in graph.neighbors(node) {
        graph.neighbors(neighbor).for_each(|n| seen[n] = true);
    }
    seen.into_iter().filter(|&s| s).count()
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
    let n = graph.n_nodes();
    let mut columns = depth_columns(n, None, |node| reach_within(&shells[node], usize::MAX));
    columns.push(controllability(graph, |node| seen_by_neighbors(graph, node) as f64));
    for &step in checkpoints {
        columns.extend(depth_columns(n, Some(step), |node| reach_within(&shells[node], step)));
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
    let others = shells.iter().sum::<u64>() as f64;
    let mut reach = Reach { nodes: others as usize + 1, ..Reach::default() };
    for (&count, depth) in shells.iter().zip(1..) {
        let p = count as f64 / others;
        reach.total_depth += count as f64 * depth as f64;
        reach.entropy -= p * p.log2();
        reach.log_factorial += p * log_factorial(depth);
    }
    reach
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
        // With sides of 3, 4 and 5
        let points = [Point::new(0.0, 0.0), Point::new(3.0, 0.0), Point::new(0.0, 4.0)];
        let local = local_measures(&triangle(), &points, true);
        assert_eq!(column(&local, "Connectivity"), [2.0; 3]);
        assert_eq!(column(&local, "Visual Control"), [1.0; 3]);
        assert_eq!(column(&local, "Visual Clustering Coefficient"), [1.0; 3]);
        assert_eq!(column(&local, "Point First Moment"), [7.0, 8.0, 9.0]);
        assert_eq!(column(&local, "Point Second Moment"), [25.0, 34.0, 41.0]);
        let quick = local_measures(&triangle(), &points, false);
        assert_eq!(column(&quick, "Visual Clustering Coefficient"), [0.0; 3]);
    }

    #[test]
    fn everything_one_step_away_has_no_integration() {
        let exact = exact_measures(&triangle(), 0, &[]);
        assert_eq!(column(&exact, "Visual Mean Depth"), [1.0; 3]);
        assert_eq!(column(&exact, "Visual Integration [HH]"), [-1.0; 3]);
        assert_eq!(column(&exact, "Visual Integration [P-value]"), [-1.0; 3]);
        assert_eq!(column(&exact, CONTROLLABILITY), [2.0 / 3.0; 3]);
    }

    #[test]
    fn a_line_of_four_by_hand() {
        let exact = exact_measures(&line_graph(4), 0, &[]);
        let close = |name, expected: f64| {
            let found = column(&exact, name)[0];
            assert!((found - expected).abs() < 1e-12, "{name}: {found} for {expected}");
        };
        assert_eq!(column(&exact, "Visual Node Count"), [4.0; 4]);
        assert_eq!(column(&exact, "Visual Mean Depth")[..2], [2.0, 4.0 / 3.0]);
        // From the end, one node at each of three depths, and asymmetry is 1
        close("Visual Entropy", 3f64.log2());
        close("Visual Integration [HH]", 1.0 / 3.0); // 2 (4 (log2(2) - 1) + 1) / (3 x 2)
        close("Visual Integration [P-value]", 1.0 / 3.0); // 2 (4 - log2(4) - 1) / (3 x 2)
        close("Visual Integration [Tekl]", 0.0); // ln((4 - 2) / 2) = 0
        // p = 1/3 at depths 1 to 3, q = 2^d e^-2 / (d + 1)!
        let q = |d: i32, factorial: f64| 2f64.powi(d) * (-2f64).exp() / factorial;
        let expected = [q(1, 2.0), q(2, 6.0), q(3, 24.0)].iter().map(|q| (1.0 / 3.0 / q).log2() / 3.0).sum();
        close("Visual Relativised Entropy", expected);
        // Its one neighbour sees it and the next node along
        close(CONTROLLABILITY, 0.5);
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
