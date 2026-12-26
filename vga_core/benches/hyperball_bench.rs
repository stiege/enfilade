use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use vga_core::compressed_csr::CompressedCsr;
use vga_core::edge::EdgeWatch;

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

fn cpu_hyperball(c: &mut Criterion) {
    let mut group = c.benchmark_group("cpu_hyperball");
    group.sample_size(10);

    for &(n, p) in &[(1000, 8), (10_000, 8)] {
        let graph = make_random_graph(n, 20, 42);
        group.bench_with_input(
            BenchmarkId::new(format!("n{}_p{}", n, p), n),
            &graph,
            |b, graph| {
                b.iter(|| vga_core::hyperball::compute_hyperball_metrics(graph, p, 0, &[], false, EdgeWatch::off()));
            },
        );
    }
    group.finish();
}

#[cfg(cuda)]
fn gpu_hyperball(c: &mut Criterion) {
    if cudarc::driver::CudaContext::new(0).is_err() {
        eprintln!("Skipping GPU benchmarks: no CUDA device");
        return;
    }

    let mut group = c.benchmark_group("gpu_hyperball");
    group.sample_size(10);

    for &(n, p) in &[(1000, 8), (10_000, 8)] {
        let graph = make_random_graph(n, 20, 42);
        group.bench_with_input(
            BenchmarkId::new(format!("n{}_p{}", n, p), n),
            &graph,
            |b, graph| {
                b.iter(|| {
                    vga_core::hyperball_gpu::compute_hyperball_metrics_gpu(graph, p, 0, &[], false, EdgeWatch::off()).unwrap()
                });
            },
        );
    }
    group.finish();
}

#[cfg(cuda)]
criterion_group!(benches, cpu_hyperball, gpu_hyperball);

#[cfg(not(cuda))]
criterion_group!(benches, cpu_hyperball);

criterion_main!(benches);
