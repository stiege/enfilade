//! Landmark-based approximate BFS metrics for large visibility graphs.
//!
//! Instead of running BFS from every node (O(N²)), we run BFS from K
//! landmark nodes (K ≈ √N) and estimate mean depth for all nodes.
//! Since the graph is undirected, d(v, L) = d(L, v), so each landmark
//! BFS gives us the distance from every node to that landmark.
//!
//! Component sizes are exact (determined by flood-fill).
//! Entropy requires full depth distributions and cannot be estimated
//! from landmarks — returned as NaN.

use crate::compressed_csr::CompressedCsr;
use crate::metrics;
use rayon::prelude::*;

/// Compute BFS-based metrics using landmark sampling.
///
/// For each of K landmarks, runs a full BFS (unlimited depth) in parallel.
/// Then for each node v, estimates mean_depth as the average of d(L_k, v)
/// across all landmarks L_k that are in the same component as v.
///
/// Returns metric arrays for all N nodes (ordered 0..N-1).
pub fn compute_landmark_metrics(
    graph: &CompressedCsr,
    landmarks: &[i32],
    max_depth: usize,
) -> Vec<(String, Vec<f64>)> {
    let n_total = graph.n_nodes;

    // Step 1: Use pre-computed connected components
    let comp_id = &graph.comp_id;
    let comp_sizes = &graph.comp_sizes;
    eprintln!("    [rust] {} components (largest: {})",
        comp_sizes.len(), comp_sizes.iter().max().unwrap_or(&0));

    // Step 2: Run BFS from landmarks in batches, accumulating depth sums
    // incrementally to avoid storing all K depth vectors (would be K×N×4 bytes).
    //
    // Use a dedicated thread pool with fewer threads than the default:
    // BFS on mmap'd graphs is I/O-bound, and too many concurrent readers
    // thrash the page cache. 4 threads balances parallelism vs cache pressure.
    let k = landmarks.len();
    let bfs_threads = 12usize.min(k);
    let lm_batch = bfs_threads * 2;
    let bfs_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(bfs_threads)
        .build()
        .expect("failed to create BFS thread pool");

    let t_lm = std::time::Instant::now();
    eprintln!("    [rust] Running {} landmark BFS passes ({} threads, batches of {})...",
        k, bfs_threads, lm_batch);

    // Accumulators: ~35MB for 2.9M nodes
    let mut depth_sum = vec![0i64; n_total];
    let mut lm_count = vec![0u32; n_total];

    for batch_start in (0..k).step_by(lm_batch) {
        let batch_end = (batch_start + lm_batch).min(k);
        let batch_landmarks = &landmarks[batch_start..batch_end];

        let batch_depths: Vec<Vec<i32>> = bfs_pool.install(|| {
            batch_landmarks
                .par_iter()
                .map(|&lm| {
                    let (depths, _) = metrics::bfs(graph, lm as usize, max_depth);
                    depths
                })
                .collect()
        });

        // Accumulate into per-node sums (parallelised over chunks of nodes)
        for (bi, depths) in batch_depths.into_iter().enumerate() {
            let lm_comp = comp_id[batch_landmarks[bi] as usize];
            let chunk_size = 64 * 1024; // 64K nodes per chunk
            depth_sum
                .par_chunks_mut(chunk_size)
                .zip(lm_count.par_chunks_mut(chunk_size))
                .enumerate()
                .for_each(|(chunk_idx, (ds_chunk, lc_chunk))| {
                    let base = chunk_idx * chunk_size;
                    for i in 0..ds_chunk.len() {
                        let v = base + i;
                        if comp_id[v] == lm_comp && depths[v] > 0 {
                            ds_chunk[i] += depths[v] as i64;
                            lc_chunk[i] += 1;
                        }
                    }
                });
        }

        let lm_done = batch_end;
        let elapsed = t_lm.elapsed().as_secs_f64();
        let rate = lm_done as f64 / elapsed;
        let eta = (k - lm_done) as f64 / rate;
        eprintln!(
            "    [rust] Landmark BFS: {}/{} ({:.0}%) {:.2} BFS/s, ETA {:.0}s",
            lm_done, k, lm_done as f64 / k as f64 * 100.0, rate, eta,
        );
    }

    // Step 3: Derive metrics from accumulated depth sums
    eprintln!("    [rust] Computing metrics from landmark depths...");
    let node_metrics: Vec<(f64, f64, f64, f64, f64, f64)> = (0..n_total)
        .into_par_iter()
        .map(|v| {
            let v_comp = comp_id[v];
            let component_n = comp_sizes[v_comp as usize];
            let deg = graph.degree(v);

            if component_n <= 1 || lm_count[v] == 0 {
                let node_count = if component_n <= 1 { 1.0 } else { component_n as f64 };
                return (node_count, 0.0, -1.0, -1.0, -1.0, 0.0);
            }

            let mean_depth = depth_sum[v] as f64 / lm_count[v] as f64;
            let hh = metrics::integration_hh(mean_depth, component_n);

            let tekl = if mean_depth > 0.0 {
                ((mean_depth + 2.0) / 3.0).log2()
            } else {
                -1.0
            };

            let pvalue = if component_n > 2 && mean_depth > 0.0 {
                let ra = 2.0 * (mean_depth - 1.0) / (component_n as f64 - 2.0);
                if ra <= 1.0 { 1.0 - ra } else { 0.0 }
            } else {
                -1.0
            };

            let first_moment = mean_depth * deg as f64;

            (component_n as f64, mean_depth, hh, tekl, pvalue, first_moment)
        })
        .collect();

    // Step 5: Build output arrays
    let names = [
        "Visual Node Count",
        "Visual Mean Depth",
        "Visual Integration [HH]",
        "Visual Integration [Tekl]",
        "Visual Integration [P-value]",
        "Point First Moment",
        "Visual Entropy",
        "Visual Relativised Entropy",
    ];

    let mut results: Vec<(String, Vec<f64>)> = names
        .iter()
        .map(|name| (name.to_string(), Vec::with_capacity(n_total)))
        .collect();

    for (node_count, mean_depth, hh, tekl, pvalue, first_moment) in &node_metrics {
        results[0].1.push(*node_count);
        results[1].1.push(*mean_depth);
        results[2].1.push(*hh);
        results[3].1.push(*tekl);
        results[4].1.push(*pvalue);
        results[5].1.push(*first_moment);
        results[6].1.push(f64::NAN);  // Entropy — can't estimate from landmarks
        results[7].1.push(f64::NAN);  // Rel. Entropy — can't estimate from landmarks
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_landmark_triangle() {
        // Triangle: 0-1, 0-2, 1-2 (sorted)
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        // Use all nodes as landmarks (exact result)
        let landmarks = vec![0i32, 1, 2];
        let results = compute_landmark_metrics(&graph, &landmarks, 0);

        // Node count should be 3 for all
        for &nc in &results[0].1 {
            assert_eq!(nc, 3.0);
        }

        // Mean depth should be 1.0 for all (all at depth 1 from each other)
        for &md in &results[1].1 {
            assert!((md - 1.0).abs() < 1e-10, "Expected MD=1.0, got {}", md);
        }
    }

    #[test]
    fn test_landmark_line_graph() {
        // Line: 0-1-2-3
        let neighbors = vec![
            vec![1i32],
            vec![0i32, 2],
            vec![1i32, 3],
            vec![2i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        // Use all nodes as landmarks → should be exact
        let landmarks = vec![0i32, 1, 2, 3];
        let results = compute_landmark_metrics(&graph, &landmarks, 0);

        let md_0 = results[1].1[0];
        assert!(md_0 > 0.0, "Node 0 should have positive mean depth");

        // Node count should be 4 for all
        for &nc in &results[0].1 {
            assert_eq!(nc, 4.0);
        }
    }

    #[test]
    fn test_landmark_disconnected() {
        // Two disconnected edges: 0-1, 2-3
        let neighbors = vec![
            vec![1i32],
            vec![0i32],
            vec![3i32],
            vec![2i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);

        let landmarks = vec![0i32, 2];
        let results = compute_landmark_metrics(&graph, &landmarks, 0);

        // Node 0 and 1 should be in component of size 2
        assert_eq!(results[0].1[0], 2.0);
        assert_eq!(results[0].1[1], 2.0);
        // Node 2 and 3 should be in component of size 2
        assert_eq!(results[0].1[2], 2.0);
        assert_eq!(results[0].1[3], 2.0);
    }

    #[test]
    fn test_components() {
        // Two disconnected edges: 0-1, 2-3
        let neighbors = vec![
            vec![1i32],
            vec![0i32],
            vec![3i32],
            vec![2i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);

        let (comp_id, comp_sizes) = graph.find_components();

        assert_eq!(comp_id[0], comp_id[1]);
        assert_eq!(comp_id[2], comp_id[3]);
        assert_ne!(comp_id[0], comp_id[2]);
        assert_eq!(comp_sizes.len(), 2);
        assert_eq!(comp_sizes[0], 2);
        assert_eq!(comp_sizes[1], 2);
    }
}
