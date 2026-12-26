//! Probe how many nodes a HyperBall GPU backend can hold registers for.
//!
//! Register memory is n × 2^p bytes (two sets of 2^(p-1) packed bytes per
//! node) and does not depend on edge count, so this runs HyperBall on a cheap
//! synthetic graph — an 8-connected lattice of n nodes, row-major (local, like
//! a Hilbert-ordered VGA grid) — and reports success, failure or slowdown.
//!
//!   cargo run --release --example register_capacity --features wgpu -- wgpu 8388608 12 3
//!   cargo run --release --example register_capacity --features gpu  -- cuda 4000000 12 3
//!
//! Args: backend (cuda|wgpu), nodes, precision p, max depth (iterations).

use std::time::Instant;
use vga_core::compressed_csr::CompressedCsr;
#[cfg(any(cuda, feature = "wgpu"))]
use vga_core::edge::EdgeWatch;

fn lattice(n: usize) -> CompressedCsr {
    let w = (n as f64).sqrt().ceil() as i64;
    let n_i = n as i64;
    let mut total = 0usize;
    let neighbors: Vec<Vec<i32>> = (0..n_i)
        .map(|v| {
            let (r, c) = (v / w, v % w);
            let mut nbs = Vec::with_capacity(8);
            for dr in -1..=1 {
                for dc in -1..=1 {
                    let (rr, cc) = (r + dr, c + dc);
                    if (dr, dc) != (0, 0) && cc >= 0 && cc < w && rr >= 0 {
                        let u = rr * w + cc;
                        if u < n_i {
                            nbs.push(u as i32);
                        }
                    }
                }
            }
            nbs.sort_unstable();
            total += nbs.len();
            nbs
        })
        .collect();
    CompressedCsr::from_sorted_neighbor_lists(&neighbors, total)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 {
        eprintln!("usage: register_capacity <cuda|wgpu> <nodes> <precision> <max_depth>");
        std::process::exit(2);
    }
    let backend = args[1].as_str();
    let n: usize = args[2].parse().expect("nodes");
    let p: u8 = args[3].parse().expect("precision");
    let depth: usize = args[4].parse().expect("max_depth");

    let t = Instant::now();
    let graph = lattice(n);
    let reg_gb = (n as f64) * (1u64 << p) as f64 / 1e9;
    eprintln!(
        "lattice: {} nodes, {} edges, built in {:.1}s; registers {:.2} GB (both sets)",
        n, graph.n_edges, t.elapsed().as_secs_f64(), reg_gb
    );

    let t = Instant::now();
    let result = match backend {
        #[cfg(cuda)]
        "cuda" => vga_core::hyperball_gpu::compute_hyperball_metrics_gpu(&graph, p, depth, &[], false, EdgeWatch::off()),
        #[cfg(feature = "wgpu")]
        "wgpu" => vga_core::hyperball_wgpu::compute_hyperball_metrics_wgpu(&graph, p, depth, &[], false, EdgeWatch::off()),
        other => Err(format!("backend '{}' not built into this binary", other)),
    };
    let secs = t.elapsed().as_secs_f64();
    match result {
        Ok(_) => println!(
            "RESULT backend={} nodes={} p={} depth={} reg_gb={:.2} status=ok secs={:.1}",
            backend, n, p, depth, reg_gb, secs
        ),
        Err(e) => {
            println!(
                "RESULT backend={} nodes={} p={} depth={} reg_gb={:.2} status=error secs={:.1} error={}",
                backend, n, p, depth, reg_gb, secs, e
            );
            std::process::exit(1);
        }
    }
}
