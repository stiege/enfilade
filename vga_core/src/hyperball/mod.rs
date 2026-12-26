//! HyperBall: estimates every node's depths at once.
//!
//! Each node keeps a counter of the nodes it has reached (see `hll`). In each step,
//! every node joins its neighbours' counters to its own, so its reach grows by one
//! step along the graph. How much each count grew is the number of nodes at that
//! depth. A run takes as many passes over the graph as there are steps, where exact
//! searches take one per node. (Boldi and Vigna, 2013.)
//!
//! The steps are the same everywhere (`run`); a `Backend` does the counting on the
//! CPU, or on a GPU through wgpu or CUDA.

mod cpu;
#[cfg(cuda)]
mod cuda;
#[cfg(feature = "wgpu")]
mod portable;
mod run;
#[cfg(test)]
mod tests;

use crate::edge::{EdgeWatch, Sums};
use crate::graph::VisibilityGraph;
use crate::metrics::Columns;

/// Nodes to send to a GPU at a time.
#[cfg(any(cuda, feature = "wgpu"))]
const BATCH_NODES: usize = 10_000;

/// Keeps the counters, and grows them.
trait Backend {
    /// Grow every node's reach by one step. Steps count from 1.
    fn grow(&mut self, step: usize) -> Result<Growth, String>;
    /// The totals over the steps so far.
    fn sums(&mut self) -> Result<Sums, String>;
}

struct Growth {
    /// Nodes each node has reached now, itself included.
    reached: Vec<f64>,
    /// False once no node reaches anything new.
    any: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Cpu,
    Wgpu,
    Cuda,
}

impl Method {
    pub fn named(name: &str) -> Result<Self, String> {
        match name {
            "cpu" => Ok(Method::Cpu),
            "wgpu" => Ok(Method::Wgpu),
            "cuda" => Ok(Method::Cuda),
            other => Err(format!("unknown method '{other}': expected 'cpu', 'wgpu' or 'cuda'")),
        }
    }

    /// Whether this build and this computer can use the method. For wgpu it only checks the build.
    pub fn check(self) -> Result<(), String> {
        match self {
            Method::Cpu => Ok(()),
            #[cfg(feature = "wgpu")]
            Method::Wgpu => Ok(()),
            #[cfg(cuda)]
            Method::Cuda => cuda::check(),
            #[allow(unreachable_patterns)]
            other => Err(format!("this build doesn't include {other:?}")),
        }
    }

    fn start(self, graph: &VisibilityGraph, precision: u8) -> Result<Box<dyn Backend + '_>, String> {
        self.check()?;
        Ok(match self {
            Method::Cpu => Box::new(cpu::CpuBackend::new(graph, precision)),
            #[cfg(feature = "wgpu")]
            Method::Wgpu => Box::new(portable::WgpuBackend::new(graph, precision, None)?),
            #[cfg(cuda)]
            Method::Cuda => Box::new(cuda::CudaBackend::new(graph, precision)?),
            #[allow(unreachable_patterns)]
            _ => unreachable!("check() refuses methods that aren't built in"),
        })
    }
}

/// How far to go.
pub struct Steps<'a> {
    /// 0 for no limit.
    pub limit: usize,
    /// Steps to report as well as the last. Any the run doesn't get to are left out.
    pub checkpoints: &'a [usize],
}

/// Estimate the depth-dependent measures.
pub fn estimate_measures(
    graph: &VisibilityGraph,
    method: Method,
    precision: u8,
    steps: &Steps<'_>,
    watch: EdgeWatch<'_>,
) -> Result<Columns, String> {
    let mut backend = method.start(graph, precision)?;
    run::run(graph, backend.as_mut(), steps, watch)
}

/// s log2 s, or 0 for nothing.
fn shell_term(size: f64) -> f64 {
    if size > 0.0 { size * size.log2() } else { 0.0 }
}
