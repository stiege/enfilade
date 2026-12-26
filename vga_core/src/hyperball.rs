//! HyperBall: All-pairs distance estimation via HyperLogLog propagation.
//!
//! Replaces landmark BFS with level-synchronous HLL counter propagation
//! that converges in ~diameter iterations (10-30), each scanning all edges
//! once. With counters fitting entirely in RAM (~1.5 GB at p=8 for 2.9M
//! nodes), this completes in minutes rather than hours.

use crate::compressed_csr::CompressedCsr;
use crate::edge::EdgeWatch;
use crate::metrics;
use rayon::prelude::*;

/// SplitMix64-style hash finalizer for node IDs.
#[inline]
fn hash_node(node: u32) -> u64 {
    let mut x = node as u64;
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Count leading zeros + 1 in the non-index bits of the hash.
/// `w` = hash >> p, so the top `p` bits are always zero from the shift.
/// We must subtract those artificial zeros to get the true rank.
/// Clamped to 15 for 4-bit packed register storage.
#[inline]
fn rho(w: u64, p: u8) -> u8 {
    let r = if w == 0 {
        64 - p // all (64-p) bits are zero
    } else {
        // leading_zeros(w) includes p artificial zeros from the shift
        w.leading_zeros() as u8 - p + 1
    };
    r.min(15)
}

/// Insert a node into packed HLL registers (4-bit nibbles, 2 per byte).
/// Even register index → low nibble, odd → high nibble.
#[inline]
fn hll_insert(registers: &mut [u8], node: u32, p: u8) {
    let h = hash_node(node);
    let idx = (h & ((1u64 << p) - 1)) as usize;
    let w = h >> p;
    let r = rho(w, p);
    let byte_pos = idx / 2;
    let shift = (idx & 1) as u8 * 4;
    let old = (registers[byte_pos] >> shift) & 0x0F;
    if r > old {
        registers[byte_pos] = (registers[byte_pos] & !(0x0F << shift)) | (r << shift);
    }
}

/// Merge src registers into dst (nibble-wise max on packed bytes).
#[inline]
fn hll_union(dst: &mut [u8], src: &[u8]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        let lo = (*d & 0x0F).max(*s & 0x0F);
        let hi = (*d & 0xF0).max(*s & 0xF0);
        *d = lo | hi;
    }
}

/// Estimate cardinality from HLL registers using HLL++ (Heule et al. 2013).
fn hll_cardinality(registers: &[u8], p: u8) -> f64 {
    crate::hll_bias::hll_cardinality_corrected(registers, p)
}

/// Compute all-pairs distance metrics using HyperBall (HLL propagation).
///
/// Returns the same 8 metrics as landmark BFS:
/// Node Count, Mean Depth, Integration [HH/Tekl/P-value],
/// First Moment, Entropy (NaN), Rel. Entropy (NaN).
pub fn compute_hyperball_metrics(
    graph: &CompressedCsr,
    precision: u8,
    max_depth: usize,
    depth_checkpoints: &[usize],
    early_stopping: bool,
    mut watch: EdgeWatch<'_>,
) -> Vec<(String, Vec<f64>)> {
    let p = precision.clamp(4, 16);
    let m = 1usize << p;
    let m_bytes = m / 2; // packed: 2 registers per byte
    let n = graph.n_nodes;

    // Step 1: Use pre-computed connected components
    let comp_id = &graph.comp_id;
    let comp_sizes = &graph.comp_sizes;
    eprintln!(
        "    [rust/hyperball] {} components (largest: {})",
        comp_sizes.len(),
        comp_sizes.iter().max().unwrap_or(&0)
    );

    // Step 2: Allocate packed registers (double-buffered) and initialise
    let total_regs = n * m_bytes;
    eprintln!(
        "    [rust/hyperball] Allocating HLL registers: {:.1} MB (p={}, m={}, packed={}B/node)",
        (total_regs * 2) as f64 / 1e6,
        p,
        m,
        m_bytes
    );
    let mut current = vec![0u8; total_regs];
    let mut next = vec![0u8; total_regs];

    // Insert each node into its own counter
    for v in 0..n {
        hll_insert(&mut current[v * m_bytes..(v + 1) * m_bytes], v as u32, p);
    }

    // Compute initial cardinalities (should all be ~1.0)
    let mut cardinalities = vec![0.0f64; n];
    for v in 0..n {
        cardinalities[v] = hll_cardinality(&current[v * m_bytes..(v + 1) * m_bytes], p);
    }

    // Accumulators: sum of distances and Σ s_t·log2(s_t) over per-depth shells
    // (the latter yields the depth-distribution entropy, see metrics.rs).
    let mut sum_of_distances = vec![0.0f64; n];
    let mut sum_s_log_s = vec![0.0f64; n];

    // Depth checkpoint setup
    let mut sorted_checkpoints: Vec<usize> = depth_checkpoints.to_vec();
    sorted_checkpoints.sort_unstable();
    sorted_checkpoints.dedup();
    let mut snapshots: Vec<(usize, Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
    if !sorted_checkpoints.is_empty() {
        eprintln!(
            "    [rust/hyperball] Depth checkpoints: {:?}",
            sorted_checkpoints
        );
    }

    // Early stopping state
    let mut cv_history: Vec<f64> = Vec::new();

    // Step 3: Iteration loop
    let t_start = std::time::Instant::now();
    let mut iteration = 0u32;

    // Build a thread pool for the parallel propagation
    let n_threads = 12usize.min(n);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .expect("failed to create HyperBall thread pool");

    loop {
        iteration += 1;

        if max_depth > 0 && iteration as usize > max_depth {
            break;
        }

        // Parallel propagation: for each node, union its current counter
        // with all neighbors' current counters into the next buffer.
        // We use par_chunks_mut on `next` so each thread owns disjoint slices.
        // `current` is read-only (shared via &[u8]).
        let current_ref = &current;

        pool.install(|| {
            next.par_chunks_mut(m_bytes)
                .enumerate()
                .for_each(|(v, next_regs)| {
                    // Start with current[v]
                    let src = &current_ref[v * m_bytes..(v + 1) * m_bytes];
                    next_regs.copy_from_slice(src);

                    // Union with each neighbor's counter
                    for w in graph.neighbors(v) {
                        let nb_regs = &current_ref[w * m_bytes..(w + 1) * m_bytes];
                        hll_union(next_regs, nb_regs);
                    }
                });
        });

        // Compute new cardinalities and accumulate distances
        let new_cardinalities: Vec<f64> = pool.install(|| {
            next.par_chunks(m_bytes)
                .map(|regs| hll_cardinality(regs, p))
                .collect()
        });

        // Check convergence and accumulate
        let mut max_delta = 0.0f64;
        for v in 0..n {
            let delta = new_cardinalities[v] - cardinalities[v];
            if delta > 0.0 {
                // Accumulate: t * delta gives the number of nodes newly reached
                // at distance t (= iteration), times their distance
                sum_of_distances[v] += iteration as f64 * delta;
                sum_s_log_s[v] += delta * delta.log2();
            }
            if delta > max_delta {
                max_delta = delta;
            }
        }

        cardinalities = new_cardinalities;
        std::mem::swap(&mut current, &mut next);

        // Snapshot at depth checkpoints
        if sorted_checkpoints.contains(&(iteration as usize)) {
            eprintln!("    [rust/hyperball] Snapshot at depth {}", iteration);
            snapshots.push((iteration as usize, cardinalities.clone(), sum_of_distances.clone(), sum_s_log_s.clone()));
        }

        // Track CV of cardinality deltas (always, for diagnostics)
        {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for v in 0..n {
                let old_card = hll_cardinality(&current[v * m_bytes..(v + 1) * m_bytes], p);
                let delta = cardinalities[v] - old_card;
                if delta > 0.0 {
                    sum += delta;
                    sum_sq += delta * delta;
                    count += 1;
                }
            }
            if count > 1 {
                let mean = sum / count as f64;
                let var = sum_sq / count as f64 - mean * mean;
                let cv = if mean > 0.0 { var.sqrt() / mean } else { 0.0 };
                cv_history.push(cv);

                let past_first_checkpoint = sorted_checkpoints.is_empty()
                    || iteration as usize > sorted_checkpoints[0];
                if cv_history.len() >= 4 && past_first_checkpoint {
                    let len = cv_history.len();
                    let increasing = cv_history[len - 1] > cv_history[len - 2]
                        && cv_history[len - 2] > cv_history[len - 3]
                        && cv_history[len - 3] > cv_history[len - 4];
                    if increasing {
                        if early_stopping {
                            eprintln!(
                                "    [rust/hyperball] Early stopping: CV increasing for 3 iters (CV={:.4})",
                                cv_history[len - 1]
                            );
                            eprintln!("    [rust/hyperball] Snapshot at early-stop depth {}", iteration);
                            snapshots.push((iteration as usize, cardinalities.clone(), sum_of_distances.clone(), sum_s_log_s.clone()));
                            break;
                        } else {
                            eprintln!(
                                "    [rust/hyperball] CV trigger at iter {} (CV={:.4}, would early-stop)",
                                iteration, cv_history[len - 1]
                            );
                        }
                    }
                }
            }
        }

        let elapsed = t_start.elapsed().as_secs_f64();
        eprintln!(
            "    [rust/hyperball] Iteration {}: max_delta={:.2}, elapsed={:.1}s",
            iteration, max_delta, elapsed,
        );

        let stop = watch
            .after_step(iteration as usize, &cardinalities, comp_id, comp_sizes, || {
                Ok((sum_of_distances.clone(), sum_s_log_s.clone()))
            })
            .expect("copying sums in memory can't fail");
        if stop {
            eprintln!("    [rust/hyperball] Stopped after {} iterations", iteration);
            break;
        }

        // Convergence: no node's cardinality increased by > 0.5
        if max_delta <= 0.5 {
            eprintln!("    [rust/hyperball] Converged after {} iterations", iteration);
            break;
        }
    }

    // Step 4: Derive metrics using shared function
    eprintln!("    [rust/hyperball] Computing metrics from distance sums...");
    let last = (iteration as usize, cardinalities, sum_of_distances, sum_s_log_s);
    let ((_, cardinalities, sum_of_distances, sum_s_log_s), cut_short) = watch.finish(last, &mut snapshots);
    let truncated = max_depth > 0 || cut_short;
    let mut results = metrics::derive_hyperball_metrics(
        graph, &cardinalities, &sum_of_distances, &sum_s_log_s, &comp_id, &comp_sizes, truncated,
    );

    // Derive depth-tagged metrics from snapshots
    for (depth, snap_card, snap_dist, snap_sls) in &snapshots {
        let depth_results = metrics::derive_hyperball_metrics_at_depth(
            graph, snap_card, snap_dist, snap_sls, &comp_id, &comp_sizes, *depth,
        );
        results.extend(depth_results);
    }

    // Un-permute ALL columns (including depth-tagged) from Hilbert order
    if let Some(ref inv) = graph.inv_permutation {
        crate::hilbert::unpermute_metrics(&mut results, inv);
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hll_single_insert() {
        let p = 10u8;
        let m = 1 << p;
        let mut regs = vec![0u8; m / 2];
        hll_insert(&mut regs, 42, p);
        let card = hll_cardinality(&regs, p);
        assert!(
            (card - 1.0).abs() < 0.5,
            "Single insert cardinality should be ~1.0, got {}",
            card
        );
    }

    #[test]
    fn test_hll_1000_inserts() {
        let p = 10u8;
        let m = 1 << p;
        let mut regs = vec![0u8; m / 2];
        for i in 0..1000u32 {
            hll_insert(&mut regs, i, p);
        }
        let card = hll_cardinality(&regs, p);
        let err = (card - 1000.0).abs() / 1000.0;
        assert!(
            err < 0.10,
            "1000 inserts at p=10: cardinality={:.1}, error={:.1}%",
            card,
            err * 100.0
        );
    }

    /// Verify cardinality is sane across multiple precision levels.
    /// A systematic bias (e.g. rho inflated by p) would show as a
    /// cardinality proportional to m × true_count. With true_count=5000,
    /// even at p=4 (m=16) the inflated estimate would be 80,000 — trivially
    /// caught by the tolerance. Tolerance scales with HLL standard error
    /// (1.04/sqrt(m)), with 3-sigma margin.
    #[test]
    fn test_hll_cardinality_across_precisions() {
        let true_count = 5000u32;
        for p in [4u8, 8, 12, 14] {
            let m = 1usize << p;
            let mut regs = vec![0u8; m / 2];
            for i in 0..true_count {
                hll_insert(&mut regs, i, p);
            }
            let card = hll_cardinality(&regs, p);
            let rel_err = (card - true_count as f64).abs() / true_count as f64;
            // 3× the HLL standard error (1.04/sqrt(m))
            let tolerance = 3.0 * 1.04 / (m as f64).sqrt();
            assert!(
                rel_err < tolerance,
                "p={}: cardinality={:.0}, expected={}, rel_err={:.1}%, tolerance={:.1}% \
                 (if ~{}x off, rho is likely biased by p)",
                p, card, true_count, rel_err * 100.0, tolerance * 100.0,
                (card / true_count as f64).round()
            );
        }
    }

    #[test]
    fn test_hll_union_idempotent() {
        let p = 10u8;
        let m = 1 << p;
        let mut a = vec![0u8; m / 2];
        let mut b = vec![0u8; m / 2];

        hll_insert(&mut a, 0, p);
        hll_insert(&mut a, 1, p);
        hll_insert(&mut b, 1, p);
        hll_insert(&mut b, 2, p);

        hll_union(&mut a, &b);
        let card = hll_cardinality(&a, p);
        assert!(
            (card - 3.0).abs() < 1.0,
            "Union of {{0,1}} and {{1,2}} should be ~3.0, got {}",
            card
        );
    }

    #[test]
    fn test_triangle_graph() {
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);
        let results = compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());

        // Mean depth should be ~1.0 for all nodes in a triangle
        for v in 0..3 {
            let md = results[1].1[v];
            assert!(
                (md - 1.0).abs() < 0.15,
                "Triangle node {} mean depth should be ~1.0, got {}",
                v,
                md
            );
        }
    }

    #[test]
    fn test_line_graph() {
        // Line: 0-1-2-3
        let neighbors = vec![
            vec![1i32],
            vec![0i32, 2],
            vec![1i32, 3],
            vec![2i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);
        let results = compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());

        // Node 0: MD = (1+2+3)/3 = 2.0
        let md_0 = results[1].1[0];
        assert!(
            (md_0 - 2.0).abs() < 0.3,
            "Node 0 mean depth should be ~2.0, got {}",
            md_0
        );

        // Node 1: MD = (1+1+2)/3 = 4/3 ≈ 1.33
        let md_1 = results[1].1[1];
        assert!(
            (md_1 - 4.0 / 3.0).abs() < 0.3,
            "Node 1 mean depth should be ~1.33, got {}",
            md_1
        );
    }

    #[test]
    fn test_disconnected_graph() {
        // Two disconnected edges: 0-1, 2-3
        let neighbors = vec![
            vec![1i32],
            vec![0i32],
            vec![3i32],
            vec![2i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 4);
        let results = compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());

        // Node counts: each component has 2 nodes
        for v in 0..4 {
            assert_eq!(
                results[0].1[v], 2.0,
                "Node {} should be in component of size 2",
                v
            );
        }

        // Mean depth ~1.0 for all (each sees 1 node at distance 1)
        for v in 0..4 {
            let md = results[1].1[v];
            assert!(
                (md - 1.0).abs() < 0.15,
                "Node {} mean depth should be ~1.0, got {}",
                v,
                md
            );
        }
    }

    #[test]
    fn test_max_depth_truncation() {
        // Line: 0-1-2-3, with max_depth=1
        let neighbors = vec![
            vec![1i32],
            vec![0i32, 2],
            vec![1i32, 3],
            vec![2i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);
        let results = compute_hyperball_metrics(&graph, 14, 1, &[], false, EdgeWatch::off());

        // With max_depth=1, node 0 only sees node 1 → MD = 1.0
        // (HLL propagation limited to 1 iteration)
        let md_0 = results[1].1[0];
        assert!(
            (md_0 - 1.0).abs() < 0.15,
            "Node 0 with max_depth=1 should have MD ~1.0, got {}",
            md_0
        );
    }

    #[test]
    fn test_compare_with_exact_bfs() {
        // Star graph: node 0 connected to 1,2,3,4
        let neighbors = vec![
            vec![1i32, 2, 3, 4],
            vec![0i32],
            vec![0i32],
            vec![0i32],
            vec![0i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 8);

        // Exact BFS metrics for comparison
        let core = vec![0i32, 1, 2, 3, 4];
        let exact = metrics::compute_all_metrics(&graph, &core, 0, true);
        let exact_md: Vec<f64> = exact[2].1.clone();

        // HyperBall metrics
        let hb = compute_hyperball_metrics(&graph, 14, 0, &[], false, EdgeWatch::off());
        let hb_md: Vec<f64> = hb[1].1.clone();

        for v in 0..5 {
            let err = (hb_md[v] - exact_md[v]).abs();
            assert!(
                err < 0.3,
                "Node {} MD: exact={:.3}, hyperball={:.3}, err={:.3}",
                v,
                exact_md[v],
                hb_md[v],
                err
            );
        }
    }
}
