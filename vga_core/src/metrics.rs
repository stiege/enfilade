//! BFS-based space syntax metrics computation on compressed CSR graphs.
//!
//! Computes all 13 VGA metrics using parallel BFS traversal.

use crate::compressed_csr::CompressedCsr;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};

/// All 13 metric names in output order.
const METRIC_NAMES: [&str; 13] = [
    "Connectivity",
    "Visual Node Count",
    "Visual Mean Depth",
    "Visual Integration [HH]",
    "Visual Integration [Tekl]",
    "Visual Integration [P-value]",
    "Visual Control",
    "Visual Controllability",
    "Visual Clustering Coefficient",
    "Visual Entropy",
    "Visual Relativised Entropy",
    "Point First Moment",
    "Point Second Moment",
];

/// Per-node metric result (13 values).
struct NodeMetrics {
    connectivity: f64,
    visual_node_count: f64,
    visual_mean_depth: f64,
    integration_hh: f64,
    integration_tekl: f64,
    integration_pvalue: f64,
    visual_control: f64,
    visual_controllability: f64,
    clustering_coefficient: f64,
    visual_entropy: f64,
    relativised_entropy: f64,
    point_first_moment: f64,
    point_second_moment: f64,
}

/// BFS from source node, returns (depths, reachable_count).
/// depths[i] = depth from source to node i, or -1 if unreachable.
pub fn bfs(
    graph: &CompressedCsr,
    source: usize,
    max_depth: usize,
) -> (Vec<i32>, usize) {
    let mut depths = vec![-1i32; graph.n_nodes];
    depths[source] = 0;
    let mut queue = VecDeque::with_capacity(1024);
    queue.push_back(source);
    let mut reachable = 0usize;

    while let Some(node) = queue.pop_front() {
        let d = depths[node] as usize;
        if max_depth > 0 && d >= max_depth {
            continue;
        }
        for nb in graph.neighbors(node) {
            if depths[nb] < 0 {
                depths[nb] = (d + 1) as i32;
                reachable += 1;
                queue.push_back(nb);
            }
        }
    }

    (depths, reachable)
}

/// Compute Hillier-Hanson integration from mean depth and component size.
pub fn integration_hh(mean_depth: f64, component_n: usize) -> f64 {
    if component_n <= 2 {
        return -1.0;
    }
    let n = component_n as f64;
    let ra = 2.0 * (mean_depth - 1.0) / (n - 2.0);
    if ra <= 0.0 {
        return -1.0;
    }
    let d_n = 2.0 * (n * (((n + 2.0) / 3.0).log2() - 1.0) + 1.0) / ((n - 1.0) * (n - 2.0));
    d_n / ra
}

/// Teklenburg integration as implemented in depthmapX (`teklinteg` in
/// genlib/pafmath.h): ln((k - 2) / 2) / ln(TD - k + 1), where k is the
/// number of nodes reached (including the root) and TD the total depth.
/// Returns -1 where depthmapX leaves the value unset (k <= 2 or TD - k + 1 <= 1).
pub fn integration_tekl(reached_n: usize, total_depth: f64) -> f64 {
    if reached_n <= 2 {
        return -1.0;
    }
    let k = reached_n as f64;
    let denom = total_depth - k + 1.0;
    if denom <= 1.0 {
        return -1.0;
    }
    (0.5 * (k - 2.0)).ln() / denom.ln()
}

/// Compute clustering coefficient for a single node.
/// O(k²) where k = degree — can be very expensive for high-degree nodes.
/// Neighbors are already sorted in CompressedCsr, enabling binary_search.
fn clustering_coefficient(graph: &CompressedCsr, node: usize) -> f64 {
    let k = graph.degree(node);
    if k < 2 {
        return 0.0;
    }

    // Decompress this node's sorted neighbor list
    let neighbours = graph.neighbors_sorted_vec(node);

    let mut triangles = 0u64;
    for i in 0..k {
        let ni = neighbours[i] as usize;
        let ni_neighbours = graph.neighbors_sorted_vec(ni);
        for j in (i + 1)..k {
            let nj = neighbours[j];
            if ni_neighbours.binary_search(&nj).is_ok() {
                triangles += 1;
            }
        }
    }

    (2.0 * triangles as f64) / (k as f64 * (k as f64 - 1.0))
}

/// The measures that depend on how far you look, in DEPTH_METRIC_NAMES order.
type DepthMeasures = [f64; 8];

/// Names of the depth-dependent measures, shared with HyperBall's columns.
const DEPTH_METRIC_NAMES: [&str; 8] = [
    "Visual Node Count",
    "Visual Mean Depth",
    "Visual Integration [HH]",
    "Visual Integration [Tekl]",
    "Visual Integration [P-value]",
    "Point First Moment",
    "Visual Entropy",
    "Visual Relativised Entropy",
];

/// Column name of a measure taken at one depth of a multi-depth run.
fn depth_column(name: &str, depth: usize) -> String {
    format!("{} [d={}]", name, depth)
}

/// Number of nodes at each depth from the source; index 0 is unused.
fn depth_histogram(depths: &[i32]) -> Vec<u64> {
    let deepest = depths.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut counts = vec![0u64; deepest + 1];
    for &d in depths.iter().filter(|&&d| d > 0) {
        counts[d as usize] += 1;
    }
    counts
}

/// Exact measures from a depth histogram. Passing the first d+1 entries gives the
/// same result as a search limited to depth d.
fn depth_measures(counts: &[u64], degree: usize) -> DepthMeasures {
    let reachable: u64 = counts.iter().skip(1).sum();
    if reachable == 0 {
        return [1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0];
    }
    let reached_n = reachable as usize + 1;
    let total_depth: u64 = counts.iter().enumerate().map(|(d, &c)| d as u64 * c).sum();
    let mean_depth = total_depth as f64 / reachable as f64;

    let pvalue = if reached_n > 2 {
        let ra = 2.0 * (mean_depth - 1.0) / (reached_n as f64 - 2.0);
        (1.0 - ra).max(0.0)
    } else {
        -1.0
    };

    // Shannon entropy of the depth distribution
    let mut entropy = 0.0f64;
    for &c in counts.iter().skip(1).filter(|&&c| c > 0) {
        let p = c as f64 / reachable as f64;
        entropy -= p * p.log2();
    }

    [
        reached_n as f64,
        mean_depth,
        integration_hh(mean_depth, reached_n),
        integration_tekl(reached_n, total_depth as f64),
        pvalue,
        mean_depth * degree as f64,
        entropy,
        entropy / (reached_n as f64).log2(),
    ]
}

/// Compute all metrics for a single node, plus the depth-dependent ones at each checkpoint.
fn compute_node_metrics(
    graph: &CompressedCsr,
    node: usize,
    max_depth: usize,
    skip_clustering: bool,
    checkpoints: &[usize],
) -> (NodeMetrics, Vec<DepthMeasures>) {
    let deg = graph.degree(node);
    let counts = depth_histogram(&bfs(graph, node, max_depth).0);
    let at_checkpoints = checkpoints
        .iter()
        .map(|&d| depth_measures(&counts[..counts.len().min(d + 1)], deg))
        .collect();
    let [node_count, mean_depth, hh, tekl, pvalue, first_moment, entropy, rel_entropy] =
        depth_measures(&counts, deg);

    // Control
    let control: f64 = graph
        .neighbors(node)
        .map(|nb| {
            let nb_deg = graph.degree(nb);
            if nb_deg > 0 {
                1.0 / nb_deg as f64
            } else {
                0.0
            }
        })
        .sum();

    // Controllability
    let controllability = if deg > 0 { 1.0 / deg as f64 } else { 0.0 };

    // Clustering coefficient
    let cc = if skip_clustering {
        0.0
    } else {
        clustering_coefficient(graph, node)
    };

    let metrics = NodeMetrics {
        connectivity: deg as f64,
        visual_node_count: node_count,
        visual_mean_depth: mean_depth,
        integration_hh: hh,
        integration_tekl: tekl,
        integration_pvalue: pvalue,
        visual_control: control,
        visual_controllability: controllability,
        clustering_coefficient: cc,
        visual_entropy: entropy,
        relativised_entropy: rel_entropy,
        point_first_moment: first_moment,
        point_second_moment: deg as f64,
    };
    (metrics, at_checkpoints)
}

/// Columns for each checkpoint from the per-node results.
fn checkpoint_columns(
    per_node: &[(NodeMetrics, Vec<DepthMeasures>)],
    checkpoints: &[usize],
) -> Vec<(String, Vec<f64>)> {
    let mut columns = Vec::with_capacity(checkpoints.len() * DEPTH_METRIC_NAMES.len());
    for (c, &depth) in checkpoints.iter().enumerate() {
        for (m, name) in DEPTH_METRIC_NAMES.iter().enumerate() {
            let values = per_node.iter().map(|(_, at)| at[c][m]).collect();
            columns.push((depth_column(name, depth), values));
        }
    }
    columns
}

/// Compute all 13 metrics for a set of core nodes.
///
/// Returns a Vec of (metric_name, Vec<f64>) pairs.
/// Each Vec<f64> has length = core_nodes.len().
pub fn compute_all_metrics(
    graph: &CompressedCsr,
    core_nodes: &[i32],
    max_depth: usize,
    skip_clustering: bool,
) -> Vec<(String, Vec<f64>)> {
    compute_all_metrics_at_depths(graph, core_nodes, max_depth, skip_clustering, &[])
}

/// As `compute_all_metrics`, with extra "[d=N]" columns of the depth-dependent metrics at
/// each checkpoint. They come from the same searches, so they cost almost nothing.
pub fn compute_all_metrics_at_depths(
    graph: &CompressedCsr,
    core_nodes: &[i32],
    max_depth: usize,
    skip_clustering: bool,
    checkpoints: &[usize],
) -> Vec<(String, Vec<f64>)> {
    // Limited like HyperBall's pool: mmap'd graphs are I/O-bound, and too many
    // concurrent readers thrash the page cache. Leaves cores free for the QGIS
    // window too. On a 20-thread i7-12700H, 4 → 14 threads took an 8,100-cell
    // graph (3.9M edges) from 14.3 s to 8.1 s; 20 threads gave 7.5 s.
    let n = core_nodes.len();
    let bfs_threads = 12usize.min(n);
    let bfs_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(bfs_threads)
        .build()
        .expect("failed to create BFS thread pool");
    eprintln!("    [rust] Computing metrics for {} nodes ({} threads)...", n, bfs_threads);

    let counter = AtomicUsize::new(0);
    let t_start = std::time::Instant::now();

    let all_metrics: Vec<(NodeMetrics, Vec<DepthMeasures>)> = bfs_pool.install(|| {
        core_nodes
            .par_iter()
            .map(|&node| {
                let result = compute_node_metrics(graph, node as usize, max_depth, skip_clustering, checkpoints);
                let done = counter.fetch_add(1, Ordering::Relaxed) + 1;
                if done % 10_000 == 0 || done == n {
                    let elapsed = t_start.elapsed().as_secs_f64();
                    let rate = done as f64 / elapsed;
                    let eta = (n - done) as f64 / rate;
                    eprintln!(
                        "    [rust] Metrics: {}/{} ({:.0}%) {:.0} nodes/s, ETA {:.0}s",
                        done, n, done as f64 / n as f64 * 100.0, rate, eta,
                    );
                }
                result
            })
            .collect()
    });

    // Transpose from Vec<NodeMetrics> to Vec<(name, Vec<f64>)>
    let n = all_metrics.len();
    let mut results: Vec<(String, Vec<f64>)> = METRIC_NAMES
        .iter()
        .map(|name| (name.to_string(), Vec::with_capacity(n)))
        .collect();

    for (m, _) in &all_metrics {
        results[0].1.push(m.connectivity);
        results[1].1.push(m.visual_node_count);
        results[2].1.push(m.visual_mean_depth);
        results[3].1.push(m.integration_hh);
        results[4].1.push(m.integration_tekl);
        results[5].1.push(m.integration_pvalue);
        results[6].1.push(m.visual_control);
        results[7].1.push(m.visual_controllability);
        results[8].1.push(m.clustering_coefficient);
        results[9].1.push(m.visual_entropy);
        results[10].1.push(m.relativised_entropy);
        results[11].1.push(m.point_first_moment);
        results[12].1.push(m.point_second_moment);
    }
    results.extend(checkpoint_columns(&all_metrics, checkpoints));

    // Un-permute from Hilbert order back to original coordinate order
    if let Some(ref inv) = graph.inv_permutation {
        crate::hilbert::unpermute_metrics(&mut results, inv);
    }

    results
}

/// Compute only local (1-hop) metrics for a set of nodes.
///
/// Returns 5 metrics that don't require BFS: Connectivity, Control,
/// Controllability, Clustering Coefficient, Point Second Moment.
pub fn compute_local_metrics(
    graph: &CompressedCsr,
    core_nodes: &[i32],
    skip_clustering: bool,
) -> Vec<(String, Vec<f64>)> {
    // Neighbors are already sorted in CompressedCsr — no sort-clone needed.
    let local_results: Vec<(f64, f64, f64, f64, f64)> = core_nodes
        .par_iter()
        .map(|&node| {
            let node = node as usize;
            let deg = graph.degree(node);

            // Control
            let control: f64 = graph
                .neighbors(node)
                .map(|nb| {
                    let nb_deg = graph.degree(nb);
                    if nb_deg > 0 { 1.0 / nb_deg as f64 } else { 0.0 }
                })
                .sum();

            let controllability = if deg > 0 { 1.0 / deg as f64 } else { 0.0 };

            let cc = if skip_clustering {
                0.0
            } else {
                clustering_coefficient(graph, node)
            };

            (deg as f64, control, controllability, cc, deg as f64)
        })
        .collect();

    let n = local_results.len();
    let names = [
        "Connectivity",
        "Visual Control",
        "Visual Controllability",
        "Visual Clustering Coefficient",
        "Point Second Moment",
    ];
    let mut results: Vec<(String, Vec<f64>)> = names
        .iter()
        .map(|name| (name.to_string(), Vec::with_capacity(n)))
        .collect();

    for (conn, ctrl, ctrlb, cc, psm) in &local_results {
        results[0].1.push(*conn);
        results[1].1.push(*ctrl);
        results[2].1.push(*ctrlb);
        results[3].1.push(*cc);
        results[4].1.push(*psm);
    }

    // Un-permute from Hilbert order back to original coordinate order
    if let Some(ref inv) = graph.inv_permutation {
        crate::hilbert::unpermute_metrics(&mut results, inv);
    }

    results
}

/// Derive HyperBall/landmark-style metrics from pre-computed distance sums.
///
/// Used by both CPU HyperBall and GPU HyperBall (and potentially landmark BFS).
/// Returns 8 metric arrays: Node Count, Mean Depth, Integration [HH/Tekl/P-value],
/// First Moment, Entropy (NaN), Rel. Entropy (NaN).
pub fn derive_hyperball_metrics(
    graph: &CompressedCsr,
    cardinalities: &[f64],
    sum_of_distances: &[f64],
    sum_s_log_s: &[f64],
    comp_id: &[u32],
    comp_sizes: &[usize],
    truncated: bool,
) -> Vec<(String, Vec<f64>)> {
    let n = graph.n_nodes;

    let node_metrics: Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64)> = (0..n)
        .into_par_iter()
        .map(|v| {
            let v_comp = comp_id[v];
            let component_n = comp_sizes[v_comp as usize];
            let deg = graph.degree(v);

            if component_n <= 1 {
                return (1.0, 0.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, component_n as f64);
            }

            // When unlimited depth, use exact component size (noise-free).
            // When truncated, use HLL cardinality as effective reachable count.
            let effective_n = if truncated {
                let card = cardinalities[v].round() as usize;
                card.max(2)
            } else {
                component_n
            };

            let mean_depth = sum_of_distances[v] / (effective_n as f64 - 1.0);
            // depthmapX convention: every normalisation uses the number of nodes
            // reached within the radius (effective_n), not the component size.
            // Using component_n under a depth limit inflated Integration [HH]
            // for low-reach nodes by ~30% (validation vs depthmapX, 2026-09-20).
            let hh = integration_hh(mean_depth, effective_n);

            let tekl = integration_tekl(effective_n, sum_of_distances[v]);

            let pvalue = if effective_n > 2 && mean_depth > 0.0 {
                let ra = 2.0 * (mean_depth - 1.0) / (effective_n as f64 - 2.0);
                if ra <= 1.0 { 1.0 - ra } else { 0.0 }
            } else {
                -1.0
            };

            let first_moment = mean_depth * deg as f64;

            // Depth-distribution entropy from the per-shell accumulator:
            //   H = -Σ p_t log2 p_t,  p_t = s_t / R,  R = Σ s_t = reached − 1
            //     = log2 R − (Σ s_t log2 s_t) / R
            // Same definition as the exact-BFS path (root excluded); relativised
            // by log2(reached) as there. HLL deltas make R and Σ s_t agree only
            // approximately, so clamp at 0.
            let reached = (effective_n as f64 - 1.0).max(0.0);
            let entropy = if reached > 0.0 {
                (reached.log2() - sum_s_log_s[v] / reached).max(0.0)
            } else {
                0.0
            };
            let max_entropy = (effective_n as f64).log2();
            let rel_entropy = if max_entropy > 0.0 { entropy / max_entropy } else { 0.0 };

            (effective_n as f64, mean_depth, hh, tekl, pvalue, first_moment, entropy, rel_entropy, component_n as f64)
        })
        .collect();

    let names = [
        "Visual Node Count",
        "Visual Mean Depth",
        "Visual Integration [HH]",
        "Visual Integration [Tekl]",
        "Visual Integration [P-value]",
        "Point First Moment",
        "Visual Entropy",
        "Visual Relativised Entropy",
        "Visual Component Size",
    ];

    let mut results: Vec<(String, Vec<f64>)> = names
        .iter()
        .map(|name| (name.to_string(), Vec::with_capacity(n)))
        .collect();

    for (node_count, mean_depth, hh, tekl, pvalue, first_moment, entropy, rel_entropy, comp_size) in &node_metrics {
        results[0].1.push(*node_count);
        results[1].1.push(*mean_depth);
        results[2].1.push(*hh);
        results[3].1.push(*tekl);
        results[4].1.push(*pvalue);
        results[5].1.push(*first_moment);
        results[6].1.push(*entropy);
        results[7].1.push(*rel_entropy);
        results[8].1.push(*comp_size);
    }

    results
}

/// Derive HyperBall metrics at a specific depth checkpoint and rename columns
/// with a `[d=N]` suffix. Wraps `derive_hyperball_metrics`.
pub fn derive_hyperball_metrics_at_depth(
    graph: &CompressedCsr,
    cardinalities: &[f64],
    sum_of_distances: &[f64],
    sum_s_log_s: &[f64],
    comp_id: &[u32],
    comp_sizes: &[usize],
    depth: usize,
) -> Vec<(String, Vec<f64>)> {
    let mut results = derive_hyperball_metrics(
        graph, cardinalities, sum_of_distances, sum_s_log_s, comp_id, comp_sizes, true,
    );
    // Component size doesn't depend on depth
    results.retain(|(name, _)| DEPTH_METRIC_NAMES.contains(&name.as_str()));
    for (name, _) in &mut results {
        *name = depth_column(name, depth);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_triangle_graph() -> CompressedCsr {
        // Triangle: 0-1, 0-2, 1-2 (sorted neighbor lists)
        let neighbors = vec![
            vec![1i32, 2],  // node 0
            vec![0i32, 2],  // node 1
            vec![0i32, 1],  // node 2
        ];
        CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6)
    }

    #[test]
    fn test_triangle_connectivity() {
        let graph = make_triangle_graph();
        let core = vec![0i32, 1, 2];
        let results = compute_all_metrics(&graph, &core, 0, false);

        // All nodes should have connectivity 2
        let conn = &results[0].1;
        assert_eq!(conn, &[2.0, 2.0, 2.0]);
    }

    #[test]
    fn test_triangle_clustering() {
        let graph = make_triangle_graph();
        let core = vec![0i32];
        let results = compute_all_metrics(&graph, &core, 0, false);

        // Clustering coefficient of a triangle node = 1.0
        let cc = results[8].1[0];
        assert!(
            (cc - 1.0).abs() < 1e-10,
            "Triangle clustering should be 1.0, got {}",
            cc
        );
    }

    #[test]
    fn test_triangle_mean_depth() {
        let graph = make_triangle_graph();
        let core = vec![0i32];
        let results = compute_all_metrics(&graph, &core, 0, false);

        // Mean depth from any node in a triangle = 1.0 (all neighbours at depth 1)
        let md = results[2].1[0];
        assert!(
            (md - 1.0).abs() < 1e-10,
            "Triangle mean depth should be 1.0, got {}",
            md
        );
    }

    #[test]
    fn test_skip_clustering() {
        let graph = make_triangle_graph();
        let core = vec![0i32];
        let results = compute_all_metrics(&graph, &core, 0, true);

        // Should be 0 when skipped
        assert_eq!(results[8].1[0], 0.0);
    }

    #[test]
    fn test_line_graph() {
        // Line: 0-1-2-3
        let neighbors = vec![
            vec![1i32],        // node 0
            vec![0i32, 2],     // node 1
            vec![1i32, 3],     // node 2
            vec![2i32],        // node 3
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);
        let core = vec![0i32, 1, 2, 3];
        let results = compute_all_metrics(&graph, &core, 0, false);

        // Node 0: degree 1, mean depth = (1+2+3)/3 = 2.0
        assert_eq!(results[0].1[0], 1.0); // connectivity
        let md_0 = results[2].1[0];
        assert!(
            (md_0 - 2.0).abs() < 1e-10,
            "Node 0 mean depth should be 2.0, got {}",
            md_0
        );

        // Node 1: degree 2, mean depth = (1+1+2)/3 = 4/3
        assert_eq!(results[0].1[1], 2.0);
        let md_1 = results[2].1[1];
        assert!(
            (md_1 - 4.0 / 3.0).abs() < 1e-10,
            "Node 1 mean depth should be 4/3, got {}",
            md_1
        );
    }

    /// Checkpoints must equal separate depth-limited runs, including past the graph's end.
    #[test]
    fn test_checkpoints_match_separate_runs() {
        let n = 9i32;
        let neighbors: Vec<Vec<i32>> = (0..n)
            .map(|v| [v - 1, v + 1].into_iter().filter(|u| (0..n).contains(u)).collect())
            .collect();
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 2 * (n as usize - 1));
        let core: Vec<i32> = (0..n).collect();
        let checkpoints = [2usize, 3, 5, 20];
        let multi = compute_all_metrics_at_depths(&graph, &core, 0, true, &checkpoints);
        for &depth in &checkpoints {
            let single = compute_all_metrics(&graph, &core, depth, true);
            for name in DEPTH_METRIC_NAMES {
                let find = |set: &[(String, Vec<f64>)], key: &str| {
                    set.iter().find(|(k, _)| k == key).unwrap_or_else(|| panic!("no column {key}")).1.clone()
                };
                assert_eq!(find(&multi, &depth_column(name, depth)), find(&single, name), "{name} at {depth}");
            }
        }
    }

    #[test]
    fn test_local_metrics() {
        let graph = make_triangle_graph();
        let core = vec![0i32, 1, 2];
        let results = compute_local_metrics(&graph, &core, false);

        // Connectivity
        assert_eq!(results[0].1, vec![2.0, 2.0, 2.0]);
        // Clustering coefficient for triangle = 1.0
        for &cc in &results[3].1 {
            assert!((cc - 1.0).abs() < 1e-10);
        }
    }

    /// Build a line graph 0-1-2-3 and Hilbert-permute it.
    /// Returns (unpermuted_graph, permuted_graph, fwd_permutation).
    fn make_line_graph_hilbert() -> (CompressedCsr, CompressedCsr, Vec<u32>) {
        let neighbors = vec![
            vec![1i32],        // node 0
            vec![0i32, 2],     // node 1
            vec![1i32, 3],     // node 2
            vec![2i32],        // node 3
        ];
        let orig = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        // Permutation: rotate by 1 → fwd=[1,2,3,0], inv=[3,0,1,2]
        let fwd = vec![1u32, 2, 3, 0];
        let inv = vec![3u32, 0, 1, 2];
        let permuted = crate::hilbert::permute_csr(&orig, &fwd, &inv).expect("permute_csr failed");

        (orig, permuted, fwd)
    }

    #[test]
    fn test_compute_all_metrics_unpermutes_hilbert() {
        let (orig, permuted, _fwd) = make_line_graph_hilbert();
        assert!(permuted.inv_permutation.is_some());

        let core_orig = vec![0i32, 1, 2, 3];
        let results_orig = compute_all_metrics(&orig, &core_orig, 0, false);

        // For the permuted graph, core_nodes are in Hilbert order
        let core_perm: Vec<i32> = (0..4).collect();
        let results_perm = compute_all_metrics(&permuted, &core_perm, 0, false);

        // After internal un-permutation, results should match the original
        for (i, (name, vals_orig)) in results_orig.iter().enumerate() {
            let vals_perm = &results_perm[i].1;
            for j in 0..4 {
                assert!(
                    (vals_orig[j] - vals_perm[j]).abs() < 1e-10
                        || (vals_orig[j].is_nan() && vals_perm[j].is_nan()),
                    "Metric '{}' mismatch at node {}: orig={}, perm={}",
                    name, j, vals_orig[j], vals_perm[j]
                );
            }
        }
    }

    #[test]
    fn test_compute_local_metrics_unpermutes_hilbert() {
        let (orig, permuted, _fwd) = make_line_graph_hilbert();

        let core_orig = vec![0i32, 1, 2, 3];
        let results_orig = compute_local_metrics(&orig, &core_orig, false);

        let core_perm: Vec<i32> = (0..4).collect();
        let results_perm = compute_local_metrics(&permuted, &core_perm, false);

        for (i, (name, vals_orig)) in results_orig.iter().enumerate() {
            let vals_perm = &results_perm[i].1;
            for j in 0..4 {
                assert!(
                    (vals_orig[j] - vals_perm[j]).abs() < 1e-10,
                    "Local metric '{}' mismatch at node {}: orig={}, perm={}",
                    name, j, vals_orig[j], vals_perm[j]
                );
            }
        }
    }
}
