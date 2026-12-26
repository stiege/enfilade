use super::*;
use crate::metrics::{column, exact_measures, line_graph, CONTROLLABILITY};

const PRECISION: u8 = 12;
const NO_LIMIT: Steps<'static> = Steps { limit: 0, checkpoints: &[] };

/// A graph with `degree` edges a node on average, the same every time.
fn random_graph(n: usize, degree: usize) -> VisibilityGraph {
    let mut state = 7u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize % n
    };
    let mut neighbors = vec![std::collections::BTreeSet::new(); n];
    for a in 0..n {
        for b in (0..degree / 2).map(|_| random()).collect::<Vec<_>>() {
            if a != b {
                neighbors[a].insert(b as i32);
                neighbors[b].insert(a as i32);
            }
        }
    }
    let lists: Vec<Vec<i32>> = neighbors.into_iter().map(|set| set.into_iter().collect()).collect();
    VisibilityGraph::from_neighbors(&lists)
}

fn estimate(graph: &VisibilityGraph, method: Method, steps: &Steps<'_>) -> Columns {
    estimate_measures(graph, method, PRECISION, steps, EdgeWatch::new(false, None)).unwrap()
}

/// Largest difference in a column, as a share of the expected value.
fn worst_error(found: &Columns, expected: &Columns, name: &str) -> f64 {
    let pairs = column(found, name).iter().zip(column(expected, name));
    pairs.map(|(f, e)| (f - e).abs() / e.abs().max(1.0)).fold(0.0, f64::max)
}

/// The methods this computer can run.
fn methods() -> Vec<Method> {
    #[allow(unused_mut)]
    let mut methods = vec![Method::Cpu];
    #[cfg(feature = "wgpu")]
    if portable::available() {
        methods.push(Method::Wgpu);
    }
    #[cfg(cuda)]
    if Method::Cuda.check().is_ok() {
        methods.push(Method::Cuda);
    }
    eprintln!("testing {methods:?}");
    methods
}

#[test]
fn estimates_are_close_to_exact() {
    let lonely = VisibilityGraph::from_neighbors(&[vec![1, 2], vec![0, 2], vec![0, 1], vec![]]);
    for graph in [line_graph(5), lonely, random_graph(400, 8)] {
        let exact = exact_measures(&graph, 0, &[]);
        let exact_to_two = exact_measures(&graph, 2, &[]);
        for method in methods() {
            let found = estimate(&graph, method, &NO_LIMIT);
            let to_two = estimate(&graph, method, &Steps { limit: 2, checkpoints: &[] });
            for (name, allowed) in [
                ("Visual Node Count", 0.0),
                ("Visual Mean Depth", 0.05),
                ("Visual Entropy", 0.1),
                ("Visual Relativised Entropy", 0.1),
            ] {
                assert!(worst_error(&found, &exact, name) <= allowed, "{name} with {method:?}");
            }
            assert!(worst_error(&to_two, &exact_to_two, "Visual Node Count") < 0.06, "{method:?} to 2 steps");
        }
    }
}

#[test]
fn checkpoints_match_separate_runs() {
    let graph = line_graph(30);
    let together = estimate(&graph, Method::Cpu, &Steps { limit: 6, checkpoints: &[2, 4, 99] });
    for step in [2, 4] {
        let alone = estimate(&graph, Method::Cpu, &Steps { limit: step, checkpoints: &[] });
        let once = ["Visual Component Size", CONTROLLABILITY]; // these don't depend on the step
        for (name, values) in alone.iter().filter(|(name, _)| !once.contains(&name.as_str())) {
            assert_eq!(column(&together, &format!("{name} [d={step}]")), values, "{name} at {step}");
        }
    }
    assert!(!together.iter().any(|(name, _)| name.ends_with("[d=99]")));
}

#[test]
fn unknown_methods_are_refused() {
    assert!(Method::named("magic").unwrap_err().contains("expected"));
}

/// As in a long QGIS session, and with two at a time.
#[cfg(feature = "wgpu")]
#[test]
fn the_gpu_survives_many_runs() {
    if !portable::available() {
        eprintln!("skipped: no GPU");
        return;
    }
    let graph = random_graph(300, 10);
    let expected = estimate(&graph, Method::Wgpu, &NO_LIMIT);
    std::thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| (0..15).for_each(|_| assert_eq!(estimate(&graph, Method::Wgpu, &NO_LIMIT), expected)));
        }
    });
}

/// Splitting the counters over several buffers only changes where they are.
#[cfg(feature = "wgpu")]
#[test]
fn shards_do_not_change_results() {
    if !portable::available() {
        eprintln!("skipped: no GPU");
        return;
    }
    let graph = random_graph(3000, 12);
    let run_with = |limit| {
        let mut backend = portable::WgpuBackend::new(&graph, PRECISION, limit)?;
        run::run(&graph, &mut backend, &NO_LIMIT, EdgeWatch::new(false, None))
    };
    // 2 KiB a counter, so 1 MiB shards hold 512 nodes: 6 shards
    assert_eq!(run_with(None).unwrap(), run_with(Some(1 << 20)).unwrap());
    // and 128 nodes: 24 shards, which is too many
    assert!(run_with(Some(1 << 18)).unwrap_err().contains("24 shards"));
}
