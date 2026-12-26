//! VGA Core — high-performance Visibility Graph Analysis in Rust.
//!
//! Provides PyO3 bindings for:
//! - SparkSieve visibility graph construction (depthmapX-matching)
//! - BFS-based space syntax metrics computation
//! - Landmark sampling for approximate BFS metrics on large grids
//! - Delta-compressed CSR graph for cache-friendly, memory-efficient traversal

pub mod geometry;
pub mod compressed_csr;
pub mod edge;
pub mod gpkg;
pub mod hilbert;
pub mod hll_bias;
pub mod hyperball;
pub mod grid;
#[cfg(cuda)]
pub mod hyperball_gpu;
#[cfg(feature = "wgpu")]
pub mod hyperball_wgpu;
pub mod landmarks;
pub mod metrics;
pub mod sparksieve;

use compressed_csr::CompressedCsr;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Build a visibility graph using the SparkSieve algorithm.
///
/// Args:
///     coords: (N, 2) float64 array of grid point coordinates
///     spacing: Grid spacing in meters
///     radius: Visibility radius in meters
///     hilbert: Apply Hilbert curve reordering (default: true)
///     cell_line_offsets: CSR offsets for per-cell building line segments
///     cell_line_coords: Flat [x0,y0,x1,y1,...] building line coordinates
///     cell_grid_nrows: Number of rows in the cell-line grid
///     cell_grid_ncols: Number of columns in the cell-line grid
///     cell_grid_origin_x: X origin of cell-line grid
///     cell_grid_origin_y: Y origin of cell-line grid
///
/// Returns:
///     CompressedCsr: Delta-compressed CSR graph
#[pyfunction]
#[pyo3(signature = (coords, spacing, radius, hilbert=true,
                    cell_line_offsets=None, cell_line_coords=None,
                    cell_grid_nrows=0, cell_grid_ncols=0,
                    cell_grid_origin_x=0.0, cell_grid_origin_y=0.0))]
fn build_visibility_graph(
    py: Python<'_>,
    coords: PyReadonlyArray2<'_, f64>,
    spacing: f64,
    radius: f64,
    hilbert: bool,
    cell_line_offsets: Option<PyReadonlyArray1<'_, u32>>,
    cell_line_coords: Option<PyReadonlyArray1<'_, f64>>,
    cell_grid_nrows: usize,
    cell_grid_ncols: usize,
    cell_grid_origin_x: f64,
    cell_grid_origin_y: f64,
) -> PyResult<Py<CompressedCsr>> {
    let coords = coords.as_array();
    let n = coords.nrows();

    let offsets = cell_line_offsets.as_ref()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(
            "build_visibility_graph requires cell_line_offsets"))?;
    let cl_coords = cell_line_coords.as_ref()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(
            "build_visibility_graph requires cell_line_coords"))?;
    let cell_lines = geometry::CellLines {
        offsets: offsets.as_slice()?.to_vec(),
        coords: cl_coords.as_slice()?.to_vec(),
        nrows: cell_grid_nrows,
        ncols: cell_grid_ncols,
    };

    let cell_to_node = sparksieve::build_cell_to_node(
        &coords, cell_grid_origin_x, cell_grid_origin_y,
        spacing, cell_lines.nrows, cell_lines.ncols, n,
    );

    // Release the GIL during heavy computation (CPU SparkSieve + Hilbert reorder).
    let csr: PyResult<CompressedCsr> = py.allow_threads(|| {
        eprintln!("    [rust] Using sparkSieve (depthmapX-matching) visibility backend");
        let mut graph = sparksieve::build_visibility_csr_sparksieve(
            &coords, &cell_lines, &cell_to_node, cell_grid_origin_x, cell_grid_origin_y,
            spacing, radius, n,
        );

        // Apply Hilbert reordering for improved GPU cache locality.
        if hilbert && n > 1 {
            eprintln!("    [rust] Applying Hilbert curve reordering ({} nodes)...", n);
            let t0 = std::time::Instant::now();
            let (fwd, inv) = hilbert::hilbert_order(&coords, spacing);
            graph = hilbert::permute_csr(&graph, &fwd, &inv)
                .expect("failed to permute CSR for Hilbert reordering");
            let hilbert_secs = t0.elapsed().as_secs_f64();
            graph.hilbert_time = hilbert_secs;
            eprintln!(
                "    [rust] Hilbert reordering done in {:.1}s",
                hilbert_secs
            );
        }

        Ok(graph)
    });

    Py::new(py, csr?)
}

/// Compute all VGA metrics for specified nodes using BFS on a compressed CSR graph.
///
/// Args:
///     graph: CompressedCsr graph object
///     core_nodes: Array of node indices to compute metrics for (int32)
///     max_depth: BFS depth limit (0 = unlimited)
///     skip_clustering: If true, skip O(k²) clustering coefficient
///     depth_checkpoints: Depths at which to also report the depth-dependent
///         metrics, in extra columns named "<metric> [d=N]"
///
/// Returns:
///     dict of metric_name -> float64 array (length = len(core_nodes))
#[pyfunction]
#[pyo3(signature = (graph, core_nodes, max_depth=0, skip_clustering=false, depth_checkpoints=None))]
fn compute_metrics<'py>(
    py: Python<'py>,
    graph: PyRef<'_, CompressedCsr>,
    core_nodes: PyReadonlyArray1<'py, i32>,
    max_depth: usize,
    skip_clustering: bool,
    depth_checkpoints: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let core = core_nodes.as_slice()?;
    let graph: &CompressedCsr = &graph;
    let checkpoints = depth_checkpoints.unwrap_or_default();

    let results = py.allow_threads(|| {
        metrics::compute_all_metrics_at_depths(graph, core, max_depth, skip_clustering, &checkpoints)
    });

    let dict = PyDict::new_bound(py);
    for (name, values) in results {
        let arr = PyArray1::from_vec_bound(py, values);
        dict.set_item(name, arr)?;
    }
    Ok(dict)
}

/// Compute only local (1-hop) metrics — always exact, no BFS needed.
///
/// Args:
///     graph: CompressedCsr graph object
///     core_nodes: Array of node indices to compute metrics for (int32)
///     skip_clustering: If true, skip O(k²) clustering coefficient
///
/// Returns:
///     dict with keys: Connectivity, Visual Control, Visual Controllability,
///     Visual Clustering Coefficient, Point Second Moment
#[pyfunction]
#[pyo3(signature = (graph, core_nodes, skip_clustering=false))]
fn compute_local_metrics<'py>(
    py: Python<'py>,
    graph: PyRef<'_, CompressedCsr>,
    core_nodes: PyReadonlyArray1<'py, i32>,
    skip_clustering: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let core = core_nodes.as_slice()?;

    let graph: &CompressedCsr = &graph;

    let results = py.allow_threads(|| metrics::compute_local_metrics(graph, core, skip_clustering));

    let dict = PyDict::new_bound(py);
    for (name, values) in results {
        let arr = PyArray1::from_vec_bound(py, values);
        dict.set_item(name, arr)?;
    }
    Ok(dict)
}

/// Compute BFS-based metrics using landmark sampling (approximate).
///
/// Runs BFS from K landmark nodes in parallel, then estimates mean depth
/// for all nodes. Component size is determined exactly via flood-fill.
/// Entropy/Rel. Entropy are set to NaN (require full depth distribution).
///
/// Args:
///     graph: CompressedCsr graph object
///     landmarks: Array of landmark node indices (int32)
///
/// Returns:
///     dict with keys: Visual Node Count, Visual Mean Depth,
///     Visual Integration [HH/Tekl/P-value], Point First Moment,
///     Visual Entropy (NaN), Visual Relativised Entropy (NaN)
#[pyfunction]
#[pyo3(signature = (graph, landmarks, max_depth=0))]
fn compute_landmark_metrics<'py>(
    py: Python<'py>,
    graph: PyRef<'_, CompressedCsr>,
    landmarks: PyReadonlyArray1<'py, i32>,
    max_depth: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let lm = landmarks.as_slice()?;

    let results = landmarks::compute_landmark_metrics(
        &*graph, lm, max_depth,
    );

    let dict = PyDict::new_bound(py);
    for (name, values) in results {
        let arr = PyArray1::from_vec_bound(py, values);
        dict.set_item(name, arr)?;
    }
    Ok(dict)
}

/// Compute BFS-based metrics using HyperBall (HLL counter propagation).
///
/// Propagates HyperLogLog counters level-synchronously until convergence,
/// estimating all-pairs distances in ~diameter iterations. Much faster than
/// landmark BFS for large graphs.
///
/// Args:
///     graph: CompressedCsr graph object
///     precision: HLL precision parameter p (4-16, default 8). m=2^p registers/node.
///     max_depth: Maximum propagation depth (0 = unlimited, converge to diameter)
///     gpu: If true, run on the GPU backend named by `gpu_backend`.
///     gpu_backend: "cuda" (cudarc, NVIDIA only) or "wgpu" (Vulkan/Metal/DX12).
///         Raises if that backend was not compiled in or fails — no fallback.
///     depth_checkpoints: Depths at which to also report the measures, in extra
///         columns named "<measure> [d=N]". A depth the run doesn't get to
///         (it converged or was stopped first) gets no columns.
///     stop_at_edge: Stop once the median node's reach stops growing, i.e. it has
///         met the edge of the study area, and return the step before that.
///     on_step: Called as on_step(step, reach, edge_step) after each step, where
///         reach is the share of the largest component the median node has reached
///         and edge_step is None until the edge is met. Return True to stop: the
///         result is then edge_step, or the current step if there isn't one yet.
///         A run that carries on past the edge also returns "[d=edge_step]" columns.
///
/// Returns:
///     dict with keys: Visual Node Count, Visual Mean Depth,
///     Visual Integration [HH/Tekl/P-value], Point First Moment,
///     Visual Entropy, Visual Relativised Entropy, Visual Component Size
#[pyfunction]
#[pyo3(signature = (graph, precision=8, max_depth=0, gpu=false, depth_checkpoints=None, early_stopping=false, gpu_backend="cuda", stop_at_edge=false, on_step=None))]
fn compute_hyperball_metrics<'py>(
    py: Python<'py>,
    graph: PyRef<'_, CompressedCsr>,
    precision: u8,
    max_depth: usize,
    gpu: bool,
    depth_checkpoints: Option<Vec<usize>>,
    early_stopping: bool,
    gpu_backend: &str,
    stop_at_edge: bool,
    on_step: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let checkpoints = depth_checkpoints.unwrap_or_default();
    let graph: &CompressedCsr = &graph;
    let err = |msg: String| pyo3::exceptions::PyRuntimeError::new_err(msg);

    // An exception in the callback stops the run and is raised once it has wound down
    let mut callback_error: Option<PyErr> = None;
    let report = on_step.map(|callback| -> edge::OnStep<'_> {
        let callback_error = &mut callback_error;
        Box::new(move |s: edge::Step| {
            Python::with_gil(|py| callback.call1(py, (s.step, s.reach, s.edge_step))?.is_truthy(py))
                .unwrap_or_else(|e| {
                    *callback_error = Some(e);
                    true
                })
        })
    });
    let watch = edge::EdgeWatch::new(stop_at_edge, report);

    let results = if gpu {
        match gpu_backend {
            "cuda" => {
                #[cfg(cuda)]
                {
                    py.allow_threads(|| hyperball_gpu::compute_hyperball_metrics_gpu(
                        graph, precision, max_depth, &checkpoints, early_stopping, watch,
                    )).map_err(|e| err(format!("CUDA HyperBall failed: {}", e)))?
                }
                #[cfg(not(cuda))]
                {
                    return Err(err("gpu_backend='cuda' but vga_core was built without CUDA (needs the 'gpu' feature, and CUDA doesn't exist on macOS: use gpu_backend='wgpu')".into()));
                }
            }
            "wgpu" => {
                #[cfg(feature = "wgpu")]
                {
                    py.allow_threads(|| hyperball_wgpu::compute_hyperball_metrics_wgpu(
                        graph, precision, max_depth, &checkpoints, early_stopping, watch,
                    )).map_err(|e| err(format!("wgpu HyperBall failed: {}", e)))?
                }
                #[cfg(not(feature = "wgpu"))]
                {
                    return Err(err("gpu_backend='wgpu' but vga_core was built without the 'wgpu' feature".into()));
                }
            }
            other => return Err(err(format!("unknown gpu_backend '{}' (expected 'cuda' or 'wgpu')", other))),
        }
    } else {
        py.allow_threads(|| hyperball::compute_hyperball_metrics(
            graph, precision, max_depth, &checkpoints, early_stopping, watch,
        ))
    };
    if let Some(e) = callback_error {
        return Err(e);
    }

    let dict = PyDict::new_bound(py);
    for (name, values) in results {
        let arr = PyArray1::from_vec_bound(py, values);
        dict.set_item(name, arr)?;
    }
    Ok(dict)
}

/// Query GPU VRAM. Returns (free_bytes, total_bytes) or raises if no GPU.
#[pyfunction]
fn gpu_vram_info() -> PyResult<(usize, usize)> {
    #[cfg(cuda)]
    {
        use cudarc::driver::CudaContext;
        // Initialize context to make CUDA calls valid
        let _ctx = CudaContext::new(0).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("CUDA init failed: {}", e))
        })?;
        let (free, total) = cudarc::driver::result::mem_get_info().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("mem_get_info failed: {}", e))
        })?;
        Ok((free, total))
    }
    #[cfg(not(cuda))]
    {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "gpu_vram_info needs CUDA (the 'gpu' feature, not available on macOS)",
        ))
    }
}

/// Query GPU hardware info for throughput estimation.
///
/// Returns dict with:
///   vram_free, vram_total: bytes
///   mem_bus_width_bits: GPU memory bus width (e.g. 256)
///   mem_clock_khz: peak memory clock in kHz
///   pcie_gen: PCIe generation (e.g. 4)
///   pcie_width: PCIe link width (e.g. 8)
#[pyfunction]
fn gpu_hw_info() -> PyResult<std::collections::HashMap<String, i64>> {
    #[cfg(cuda)]
    {
        use cudarc::driver::sys::CUdevice_attribute::*;
        use cudarc::driver::CudaContext;

        let ctx = CudaContext::new(0).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("CUDA init failed: {}", e))
        })?;

        let (free, total) = cudarc::driver::result::mem_get_info().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("mem_get_info: {}", e))
        })?;

        let bus_width = ctx
            .attribute(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("bus_width: {}", e))
            })?;

        let mem_clock = ctx
            .attribute(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("mem_clock: {}", e))
            })?;

        // PCIe info via nvidia-smi (no CUDA attribute for link gen/width)
        let (pcie_gen, pcie_width) = _pcie_info_from_smi();

        let mut info = std::collections::HashMap::new();
        info.insert("vram_free".into(), free as i64);
        info.insert("vram_total".into(), total as i64);
        info.insert("mem_bus_width_bits".into(), bus_width as i64);
        info.insert("mem_clock_khz".into(), mem_clock as i64);
        info.insert("pcie_gen".into(), pcie_gen);
        info.insert("pcie_width".into(), pcie_width);
        Ok(info)
    }
    #[cfg(not(cuda))]
    {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "gpu_hw_info needs CUDA (the 'gpu' feature, not available on macOS)",
        ))
    }
}

/// Parse PCIe gen and width from nvidia-smi.
#[allow(dead_code)]
fn _pcie_info_from_smi() -> (i64, i64) {
    use std::process::Command;
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=pcie.link.gen.gpucurrent,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match output {
        Ok(o) if o.status.success() => {
            let s = String::from_utf8_lossy(&o.stdout);
            let parts: Vec<&str> = s.trim().split(',').collect();
            if parts.len() == 2 {
                let gen = parts[0].trim().parse::<i64>().unwrap_or(3);
                let width = parts[1].trim().parse::<i64>().unwrap_or(16);
                (gen, width)
            } else {
                (3, 16) // safe default
            }
        }
        _ => (3, 16),
    }
}

#[pymodule]
fn vga_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CompressedCsr>()?;
    m.add_function(wrap_pyfunction!(build_visibility_graph, m)?)?;
    m.add_function(wrap_pyfunction!(compute_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(compute_local_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(compute_landmark_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(compute_hyperball_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_vram_info, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_hw_info, m)?)?;
    m.add_function(wrap_pyfunction!(gpkg::write_gpkg, m)?)?;
    m.add_class::<gpkg::GpkgIndexJob>()?;
    m.add_function(wrap_pyfunction!(grid::points_in_polygons, m)?)?;
    m.add_function(wrap_pyfunction!(grid::rasterize_cell_lines, m)?)?;
    Ok(())
}
