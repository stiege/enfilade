//! Hilbert curve spatial reordering for improved GPU cache locality.
//!
//! Reorders grid node indices along a space-filling Hilbert curve so that
//! spatially adjacent nodes get nearby indices. This clusters each node's
//! ~10K visible neighbors into a contiguous region of the HLL register array,
//! improving L2 cache hit rates during HyperBall iterations.
//!
//! The permutation is applied as a post-construction step on CompressedCsr:
//! build the visibility graph in row-major order, then permute all node
//! indices via the Hilbert curve.
//!
//! **Trade-off**: ~20% BFS speedup per iteration, but ~50s reorder cost at
//! city scale (2.7M cells). Only worthwhile at high depth (d>=6) where the
//! cumulative L2 benefit across many iterations outweighs the one-time cost.

use crate::compressed_csr::{encode_neighbor_list, CompressedCsr, GraphData};
use memmap2::Mmap;
use ndarray::ArrayView2;
use rayon::prelude::*;
use std::io::{self, BufWriter, Write};

/// Convert (x, y) to Hilbert curve index for an n×n grid.
/// n must be a power of 2. Uses signed arithmetic to avoid
/// underflow in the rotation step (matches Wikipedia's C version).
fn xy2d(n: u32, x: u32, y: u32) -> u64 {
    let mut d: u64 = 0;
    let mut x = x as i64;
    let mut y = y as i64;
    let mut s = (n / 2) as i64;
    while s > 0 {
        let rx: i64 = if (x & s) > 0 { 1 } else { 0 };
        let ry: i64 = if (y & s) > 0 { 1 } else { 0 };
        d += (s * s) as u64 * ((3 * rx) ^ ry) as u64;
        // Rotate quadrant
        if ry == 0 {
            if rx == 1 {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::mem::swap(&mut x, &mut y);
        }
        s /= 2;
    }
    d
}

/// Compute Hilbert-curve permutation for grid points.
///
/// Returns `(fwd, inv)` where:
/// - `fwd[row_major_idx] = hilbert_idx`
/// - `inv[hilbert_idx] = row_major_idx`
pub fn hilbert_order(coords: &ArrayView2<f64>, spacing: f64) -> (Vec<u32>, Vec<u32>) {
    let n = coords.nrows();

    let min_x = coords
        .column(0)
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let min_y = coords
        .column(1)
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let max_x = coords
        .column(0)
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let max_y = coords
        .column(1)
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);

    let max_col = ((max_x - min_x) / spacing).round() as u32;
    let max_row = ((max_y - min_y) / spacing).round() as u32;

    // Bounding power-of-2 side length
    let side = (max_col.max(max_row) + 1).next_power_of_two();

    // Compute Hilbert index for each node (parallel)
    let mut indexed: Vec<(u64, u32)> = (0..n as u32)
        .into_par_iter()
        .map(|i| {
            let col = ((coords[[i as usize, 0]] - min_x) / spacing).round() as u32;
            let row = ((coords[[i as usize, 1]] - min_y) / spacing).round() as u32;
            (xy2d(side, col, row), i)
        })
        .collect();

    // Sort by Hilbert index — this defines the new ordering (parallel)
    indexed.par_sort_unstable_by_key(|&(h, _)| h);

    // Build permutations
    let mut fwd = vec![0u32; n];
    let mut inv = vec![0u32; n];
    for (hilbert_pos, &(_, orig_idx)) in indexed.iter().enumerate() {
        fwd[orig_idx as usize] = hilbert_pos as u32;
        inv[hilbert_pos] = orig_idx;
    }

    (fwd, inv)
}

/// Rebuild a CompressedCsr with node indices permuted via the Hilbert curve.
///
/// For each node in the new (Hilbert) ordering:
/// 1. Look up its neighbors in the original graph
/// 2. Remap neighbor indices through fwd[]
/// 3. Sort and delta-encode the remapped neighbors
///
/// The resulting CSR has the same topology but with Hilbert-ordered indices,
/// so consecutive nodes are spatially adjacent.
///
/// Uses a streaming tempfile + mmap approach to avoid holding two copies of
/// the compressed data in RAM (the original may be 15+ GB).
pub fn permute_csr(graph: &CompressedCsr, fwd: &[u32], inv: &[u32]) -> io::Result<CompressedCsr> {
    let n = graph.n_nodes;
    let original_bytes = graph.data.len();

    let tmp_file = tempfile::tempfile()?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, tmp_file);

    let mut byte_offsets = Vec::with_capacity(n + 1);
    let mut degrees = Vec::with_capacity(n);
    byte_offsets.push(0u64);
    let mut written: u64 = 0;

    const CHUNK: usize = 65_536;

    for chunk_start in (0..n).step_by(CHUNK) {
        let chunk_end = (chunk_start + CHUNK).min(n);

        // Parallel encode this chunk (where 99% of CPU time is)
        let encoded: Vec<(Vec<u8>, u32)> = (chunk_start..chunk_end)
            .into_par_iter()
            .map(|h| {
                let orig = inv[h] as usize;
                let mut remapped: Vec<i32> = graph.neighbors(orig).map(|nb| fwd[nb] as i32).collect();
                encode_neighbor_list(&mut remapped)
            })
            .collect();

        // Sequential write this chunk, then encoded is dropped
        for (bytes, deg) in &encoded {
            writer.write_all(bytes)?;
            written += bytes.len() as u64;
            byte_offsets.push(written);
            degrees.push(*deg);
        }
    }

    // Flush and mmap the tempfile
    let tmp_file = writer.into_inner()?;
    let data = if written == 0 {
        GraphData::InMemory(Vec::new())
    } else {
        let mmap = unsafe { Mmap::map(&tmp_file) }?;
        GraphData::Mapped(mmap)
    };

    let n_edges = degrees.iter().map(|&d| d as usize).sum();

    // Permute component IDs (topology unchanged, just index mapping)
    let comp_id: Vec<u32> = (0..n).map(|h| graph.comp_id[inv[h] as usize]).collect();
    let comp_sizes = graph.comp_sizes.clone();

    let permuted_bytes = written as usize;
    let ratio = permuted_bytes as f64 / original_bytes.max(1) as f64;
    eprintln!(
        "    [hilbert] Permuted CSR: {:.1} MB → {:.1} MB ({:.1}% of original)",
        original_bytes as f64 / 1e6,
        permuted_bytes as f64 / 1e6,
        ratio * 100.0,
    );

    Ok(CompressedCsr {
        byte_offsets,
        data,
        degrees,
        n_nodes: n,
        n_edges,
        comp_id,
        comp_sizes,
        inv_permutation: Some(inv.to_vec()),
        hilbert_time: 0.0, // caller (lib.rs) overwrites with actual timing
    })
}

/// Un-permute metric arrays from Hilbert order back to original coordinate order.
///
/// If the graph has an `inv_permutation`, each metric value at position `h`
/// (Hilbert index) is moved to position `inv[h]` (original row-major index).
/// This ensures Python receives results aligned with the original coordinate array.
pub fn unpermute_metrics(
    metrics: &mut Vec<(String, Vec<f64>)>,
    inv: &[u32],
) {
    for (_, values) in metrics.iter_mut() {
        let permuted = values.clone();
        for (h, &orig) in inv.iter().enumerate() {
            values[orig as usize] = permuted[h];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_xy2d_basic() {
        // 2×2 grid: Wikipedia Hilbert curve visits (0,0), (0,1), (1,1), (1,0)
        assert_eq!(xy2d(2, 0, 0), 0);
        assert_eq!(xy2d(2, 0, 1), 1);
        assert_eq!(xy2d(2, 1, 1), 2);
        assert_eq!(xy2d(2, 1, 0), 3);
    }

    #[test]
    fn test_xy2d_4x4() {
        // 4×4 grid: verify all 16 positions produce unique indices in [0, 16)
        let mut indices: Vec<u64> = Vec::new();
        for x in 0..4 {
            for y in 0..4 {
                indices.push(xy2d(4, x, y));
            }
        }
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(indices.len(), 16);
        assert_eq!(*indices.first().unwrap(), 0);
        assert_eq!(*indices.last().unwrap(), 15);
    }

    #[test]
    fn test_hilbert_order_roundtrip() {
        // 4×4 grid of points at 1m spacing
        let mut coords_data = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                coords_data.push(x as f64);
                coords_data.push(y as f64);
            }
        }
        let coords = Array2::from_shape_vec((16, 2), coords_data).unwrap();
        let coords_view = coords.view();

        let (fwd, inv) = hilbert_order(&coords_view, 1.0);

        // Verify roundtrip: inv[fwd[i]] == i and fwd[inv[h]] == h
        for i in 0..16 {
            assert_eq!(inv[fwd[i] as usize], i as u32, "inv[fwd[{}]] != {}", i, i);
            assert_eq!(fwd[inv[i] as usize], i as u32, "fwd[inv[{}]] != {}", i, i);
        }
    }

    #[test]
    fn test_hilbert_order_locality() {
        // Verify that spatially adjacent points get nearby Hilbert indices
        let mut coords_data = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                coords_data.push(x as f64 * 3.0);
                coords_data.push(y as f64 * 3.0);
            }
        }
        let coords = Array2::from_shape_vec((64, 2), coords_data).unwrap();
        let (fwd, _inv) = hilbert_order(&coords.view(), 3.0);

        // Check that adjacent grid cells have Hilbert indices within a small window
        // (not a strict requirement, but the median should be much better than row-major)
        let mut hilbert_diffs = Vec::new();
        for y in 0..8 {
            for x in 0..7 {
                let i = y * 8 + x;
                let j = y * 8 + x + 1;
                let diff = (fwd[i] as i32 - fwd[j] as i32).unsigned_abs();
                hilbert_diffs.push(diff);
            }
        }
        hilbert_diffs.sort_unstable();
        let median = hilbert_diffs[hilbert_diffs.len() / 2];
        // Median Hilbert distance between horizontally adjacent cells should be small
        assert!(
            median <= 8,
            "Median Hilbert distance {} is too large for adjacent cells",
            median
        );
    }

    #[test]
    fn test_permute_csr_preserves_topology() {
        // Triangle graph: 0-1, 0-2, 1-2
        let neighbors = vec![vec![1i32, 2], vec![0i32, 2], vec![0i32, 1]];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 6);

        // Simple permutation: rotate by 1 (fwd = [1, 2, 0], inv = [2, 0, 1])
        let fwd = vec![1u32, 2, 0];
        let inv = vec![2u32, 0, 1];

        let permuted = permute_csr(&graph, &fwd, &inv).expect("permute_csr failed");

        // Verify same number of nodes/edges
        assert_eq!(permuted.n_nodes, 3);
        assert_eq!(permuted.n_edges, 6);

        // Verify topology: in permuted space, node 0 (was node 2) should connect
        // to nodes 1 and 2 (were nodes 0 and 1)
        for h in 0..3 {
            let orig = inv[h] as usize;
            let expected: Vec<u32> = graph
                .neighbors(orig)
                .map(|nb| fwd[nb])
                .collect::<Vec<_>>();
            let mut expected_sorted = expected.clone();
            expected_sorted.sort_unstable();

            let actual: Vec<u32> = permuted.neighbors(h).map(|n| n as u32).collect();
            assert_eq!(
                actual, expected_sorted,
                "Node {} (orig {}) neighbors mismatch",
                h, orig
            );
        }
    }

    #[test]
    fn test_permute_csr_with_hilbert() {
        // 4×4 grid with some edges
        let n = 16;
        let mut neighbors: Vec<Vec<i32>> = vec![Vec::new(); n];
        // Add edges between adjacent grid cells (4-connected)
        for y in 0..4i32 {
            for x in 0..4i32 {
                let i = (y * 4 + x) as usize;
                if x > 0 {
                    neighbors[i].push(i as i32 - 1);
                }
                if x < 3 {
                    neighbors[i].push(i as i32 + 1);
                }
                if y > 0 {
                    neighbors[i].push(i as i32 - 4);
                }
                if y < 3 {
                    neighbors[i].push(i as i32 + 4);
                }
            }
        }
        for nbs in &mut neighbors {
            nbs.sort_unstable();
        }
        let total_edges: usize = neighbors.iter().map(|v| v.len()).sum();
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges);

        // Compute Hilbert permutation
        let mut coords_data = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                coords_data.push(x as f64);
                coords_data.push(y as f64);
            }
        }
        let coords = Array2::from_shape_vec((16, 2), coords_data).unwrap();
        let (fwd, inv) = hilbert_order(&coords.view(), 1.0);

        let permuted = permute_csr(&graph, &fwd, &inv).expect("permute_csr failed");

        // Verify same topology
        assert_eq!(permuted.n_nodes, graph.n_nodes);
        assert_eq!(permuted.n_edges, graph.n_edges);

        // Verify inv_permutation is stored
        assert!(permuted.inv_permutation.is_some());
        assert_eq!(permuted.inv_permutation.as_ref().unwrap().len(), 16);

        // Verify each permuted node has correct neighbors
        for h in 0..n {
            let orig = inv[h] as usize;
            let mut expected: Vec<usize> = graph
                .neighbors(orig)
                .map(|nb| fwd[nb] as usize)
                .collect();
            expected.sort_unstable();

            let actual: Vec<usize> = permuted.neighbors(h).collect();
            assert_eq!(actual, expected, "Mismatch at hilbert node {} (orig {})", h, orig);
        }
    }

    #[test]
    fn test_unpermute_metrics() {
        let inv = vec![2u32, 0, 1]; // hilbert[0]→orig[2], hilbert[1]→orig[0], hilbert[2]→orig[1]
        let mut metrics = vec![
            ("test".to_string(), vec![10.0, 20.0, 30.0]),
        ];

        unpermute_metrics(&mut metrics, &inv);

        // After un-permutation:
        // orig[0] = hilbert[1] = 20.0
        // orig[1] = hilbert[2] = 30.0
        // orig[2] = hilbert[0] = 10.0
        assert_eq!(metrics[0].1, vec![20.0, 30.0, 10.0]);
    }

    #[test]
    fn test_permute_preserves_components() {
        // Two components: {0,1,2} triangle and {3,4} edge
        let neighbors = vec![
            vec![1i32, 2],
            vec![0i32, 2],
            vec![0i32, 1],
            vec![4i32],
            vec![3i32],
        ];
        let graph = CompressedCsr::from_sorted_neighbor_lists(&neighbors, 10);

        let fwd = vec![3u32, 0, 4, 1, 2]; // arbitrary permutation
        let inv = vec![1u32, 3, 4, 0, 2];

        let permuted = permute_csr(&graph, &fwd, &inv).expect("permute_csr failed");

        // Same number of components
        assert_eq!(permuted.comp_sizes.len(), graph.comp_sizes.len());

        // Same component groupings (nodes in same original component should
        // still be in the same component after permutation)
        for i in 0..5 {
            for j in (i + 1)..5 {
                let orig_same = graph.comp_id[i] == graph.comp_id[j];
                let perm_same = permuted.comp_id[fwd[i] as usize] == permuted.comp_id[fwd[j] as usize];
                assert_eq!(
                    orig_same, perm_same,
                    "Component grouping changed for nodes {} and {}",
                    i, j
                );
            }
        }
    }
}
