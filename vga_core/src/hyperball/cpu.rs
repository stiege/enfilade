//! HyperBall on the CPU.

use super::{Backend, Growth};
use crate::edge::Sums;
use crate::graph::VisibilityGraph;
use crate::hll::{self, Estimator};
use crate::metrics::SEARCH_THREADS;
use rayon::prelude::*;

/// Growth of less than half a node is rounding, not a new node.
const NEW_NODE: f64 = 0.5;

pub struct CpuBackend<'a> {
    graph: &'a VisibilityGraph,
    estimator: Estimator,
    counter_bytes: usize,
    /// Every node's counter, one after another, and room for the next step's.
    counters: Vec<u8>,
    next: Vec<u8>,
    reached: Vec<f64>,
    sums: Sums,
    threads: rayon::ThreadPool,
}

impl<'a> CpuBackend<'a> {
    pub fn new(graph: &'a VisibilityGraph, precision: u8) -> Self {
        let n = graph.n_nodes();
        let counter_bytes = hll::bytes_per_counter(precision);
        let estimator = Estimator::new(precision);
        let mut counters = vec![0; n * counter_bytes];
        for (node, counter) in counters.chunks_exact_mut(counter_bytes).enumerate() {
            hll::insert(counter, node as u32, precision);
        }
        let reached = counters.chunks_exact(counter_bytes).map(|c| estimator.count(c)).collect();
        CpuBackend {
            graph,
            estimator,
            counter_bytes,
            next: counters.clone(),
            counters,
            reached,
            sums: Sums { depths: vec![0.0; n], shells: vec![0.0; n] },
            threads: rayon::ThreadPoolBuilder::new()
                .num_threads(SEARCH_THREADS)
                .build()
                .expect("the system can start search threads"),
        }
    }

    fn join_neighbors(&mut self) {
        let (graph, counters, size) = (self.graph, &self.counters, self.counter_bytes);
        let counter = |node: usize| &counters[node * size..(node + 1) * size];
        let next = &mut self.next;
        self.threads.install(|| {
            next.par_chunks_exact_mut(size).enumerate().for_each(|(node, joined)| {
                joined.copy_from_slice(counter(node));
                for neighbor in graph.neighbors(node) {
                    hll::join(joined, counter(neighbor));
                }
            });
        });
        std::mem::swap(&mut self.counters, &mut self.next);
    }

    fn count(&self) -> Vec<f64> {
        let count = |counter| self.estimator.count(counter);
        self.threads.install(|| self.counters.par_chunks_exact(self.counter_bytes).map(count).collect())
    }
}

impl Backend for CpuBackend<'_> {
    fn grow(&mut self, step: usize) -> Result<Growth, String> {
        self.join_neighbors();
        let reached = self.count();
        let mut any = false;
        for (node, (now, before)) in reached.iter().zip(&self.reached).enumerate() {
            let new = now - before;
            if new > 0.0 && step > 1 {
                self.sums.depths[node] += step as f64 * new;
                self.sums.shells[node] += new * new.log2();
            }
            any |= new > NEW_NODE;
        }
        self.reached.clone_from(&reached);
        Ok(Growth { reached, any })
    }

    fn sums(&mut self) -> Result<Sums, String> {
        Ok(self.sums.clone())
    }
}
