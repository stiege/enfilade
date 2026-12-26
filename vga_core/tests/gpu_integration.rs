//! Integration test: GPU vs CPU HyperBall on a random graph.
//! Verifies Spearman rank correlation > 0.99 on mean depth.

#[cfg(cuda)]
mod gpu_tests {
    use vga_core::compressed_csr::CompressedCsr;

    fn make_random_graph(n: usize, avg_degree: usize, seed: u64) -> CompressedCsr {
        let mut rng_state = seed;
        let edge_prob = avg_degree as f64 / n as f64;
        let mut neighbors: Vec<Vec<i32>> = vec![Vec::new(); n];
        let mut total_edges = 0usize;

        for i in 0..n {
            for j in (i + 1)..n {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let r = (rng_state >> 33) as f64 / (1u64 << 31) as f64;
                if r < edge_prob {
                    neighbors[i].push(j as i32);
                    neighbors[j].push(i as i32);
                    total_edges += 2;
                }
            }
        }
        for nbs in &mut neighbors {
            nbs.sort_unstable();
        }
        CompressedCsr::from_sorted_neighbor_lists(&neighbors, total_edges)
    }

    /// Spearman rank correlation between two f64 slices.
    fn spearman(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        if n < 2 {
            return 1.0;
        }

        fn rank(vals: &[f64]) -> Vec<f64> {
            let n = vals.len();
            let mut indexed: Vec<(usize, f64)> = vals.iter().copied().enumerate().collect();
            indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut ranks = vec![0.0; n];
            let mut i = 0;
            while i < n {
                let mut j = i;
                while j < n && (indexed[j].1 - indexed[i].1).abs() < 1e-12 {
                    j += 1;
                }
                let avg_rank = (i + j - 1) as f64 / 2.0 + 1.0;
                for k in i..j {
                    ranks[indexed[k].0] = avg_rank;
                }
                i = j;
            }
            ranks
        }

        let ra = rank(a);
        let rb = rank(b);

        let mean_a: f64 = ra.iter().sum::<f64>() / n as f64;
        let mean_b: f64 = rb.iter().sum::<f64>() / n as f64;

        let mut num = 0.0f64;
        let mut da2 = 0.0f64;
        let mut db2 = 0.0f64;
        for i in 0..n {
            let da = ra[i] - mean_a;
            let db = rb[i] - mean_b;
            num += da * db;
            da2 += da * da;
            db2 += db * db;
        }

        if da2 == 0.0 || db2 == 0.0 {
            return 1.0;
        }
        num / (da2 * db2).sqrt()
    }

    #[test]
    fn test_gpu_cpu_correlation_10k() {
        // Check if GPU is available
        if cudarc::driver::CudaContext::new(0).is_err() {
            eprintln!("Skipping GPU integration test: no CUDA device");
            return;
        }

        let n = 10_000;
        let graph = make_random_graph(n, 20, 42);

        eprintln!("Graph: {} nodes, {} edges", graph.n_nodes, graph.n_edges);

        // CPU HyperBall
        use vga_core::edge::EdgeWatch;
        let cpu = vga_core::hyperball::compute_hyperball_metrics(&graph, 10, 0, &[], false, EdgeWatch::off());
        let cpu_md = &cpu[1].1; // Visual Mean Depth

        // GPU HyperBall
        let gpu = vga_core::hyperball_gpu::compute_hyperball_metrics_gpu(&graph, 10, 0, &[], false, EdgeWatch::off()).unwrap();
        let gpu_md = &gpu[1].1;

        let rho = spearman(cpu_md, gpu_md);
        eprintln!("Spearman rho(mean_depth): {:.4}", rho);

        assert!(
            rho > 0.99,
            "GPU vs CPU mean depth Spearman rho = {:.4}, expected > 0.99",
            rho
        );
    }
}
