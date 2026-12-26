//! Enfilade's engine: visibility graph analysis on a grid.
//!
//! From Python, in the order a run uses them:
//!
//!   inside = points_in_polygons(points, rings, on_edge, tolerance)
//!   graph = build_visibility_graph(points, obstacles, grid, radius)
//!   columns = local_measures(graph, points)
//!   columns |= exact_measures(graph, max_depth=3)
//!       or HyperBall(graph, "wgpu").run(max_depth=3)
//!   write_gpkg(path, points, columns, epsg)
//!
//! Points are (N, 2) float64 arrays. Rings are polygons as a tuple of arrays: every ring's
//! vertices (K, 2), where each ring starts plus the end of the last (uint32), and which
//! polygon each ring belongs to (uint32). Results are dicts of column name to array. The
//! long-running functions let other Python threads carry on.

mod components;
mod edge;
mod geometry;
mod gpkg;
mod graph;
mod hll;
mod hll_bias;
mod hyperball;
mod metrics;
mod polygons;
mod visibility;

use edge::{EdgeWatch, OnStep, Progress};
use geometry::{CellGrid, Point};
use graph::VisibilityGraph;
use hyperball::{Method, Steps};
use metrics::Columns;
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use polygons::{PolygonIndex, Rings};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

type RingArrays<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, u32>, PyReadonlyArray1<'py, u32>);

fn invalid(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

fn failed(message: impl ToString) -> PyErr {
    PyRuntimeError::new_err(message.to_string())
}

fn to_rings<'a>((coords, offsets, polygon): &'a RingArrays<'_>) -> PyResult<Rings<'a>> {
    Rings::new(coords.as_array(), offsets.as_slice()?, polygon.as_slice()?).map_err(invalid)
}

fn to_dict(py: Python<'_>, columns: Columns) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new_bound(py);
    for (name, values) in columns {
        dict.set_item(name, PyArray1::from_vec_bound(py, values))?;
    }
    Ok(dict)
}

/// Which points are inside any of the polygons (bool array). `on_edge` is the answer for
/// points within `tolerance` of a polygon's edge.
#[pyfunction]
fn points_in_polygons<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    rings: RingArrays<'py>,
    on_edge: bool,
    tolerance: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (points, rings) = (points.as_array(), to_rings(&rings)?);
    let inside = py.allow_threads(|| PolygonIndex::new(&rings).contains_all(points, on_edge, tolerance));
    Ok(PyArray1::from_vec_bound(py, inside))
}

/// Work out which points see each other, up to `radius` metres apart, past the obstacles.
///
/// There should be a point at most in each cell of `grid`, which is a tuple: x and y of the
/// bottom-left cell's centre, the cell size, and the number of rows and columns.
#[pyfunction]
fn build_visibility_graph(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    obstacles: RingArrays<'_>,
    grid: (f64, f64, f64, usize, usize),
    radius: f64,
) -> PyResult<VisibilityGraph> {
    let (x, y, spacing, rows, cols) = grid;
    if !(spacing > 0.0 && radius > 0.0) {
        return Err(invalid("the cell size and radius must be above 0"));
    }
    let grid = CellGrid { origin: Point::new(x, y), spacing, rows, cols };
    let (points, obstacles) = (points.as_array(), to_rings(&obstacles)?);
    py.allow_threads(|| visibility::build_graph(points, &obstacles, grid, radius)).map_err(failed)
}

/// Measures of each point's own view. `points` are the ones the graph was made from. The
/// clustering coefficient is slow, and is 0 unless asked for.
#[pyfunction]
#[pyo3(signature = (graph, points, clustering=false))]
fn local_measures<'py>(
    py: Python<'py>,
    graph: PyRef<'py, VisibilityGraph>,
    points: PyReadonlyArray2<'py, f64>,
    clustering: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let graph: &VisibilityGraph = &graph;
    let points = to_points(&points);
    if points.len() != graph.n_nodes() {
        return Err(invalid(format!("{} points for a graph of {}", points.len(), graph.n_nodes())));
    }
    to_dict(py, py.allow_threads(|| metrics::local_measures(graph, &points, clustering)))
}

fn to_points(points: &PyReadonlyArray2<'_, f64>) -> Vec<Point> {
    points.as_array().rows().into_iter().map(|p| Point::new(p[0], p[1])).collect()
}

/// Measures that depend on how many steps you look, by searching from every point up to
/// `max_depth` steps (0 for no limit). Each of `checkpoints` adds columns for that many
/// steps, named "<measure> [d=N]".
#[pyfunction]
#[pyo3(signature = (graph, max_depth=0, checkpoints=Vec::new()))]
fn exact_measures<'py>(
    py: Python<'py>,
    graph: PyRef<'py, VisibilityGraph>,
    max_depth: usize,
    checkpoints: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let graph: &VisibilityGraph = &graph;
    to_dict(py, py.allow_threads(|| metrics::exact_measures(graph, max_depth, &checkpoints)))
}

/// Estimates the same measures as `exact_measures`, for graphs too big for that.
///
/// `method` is "cpu", "wgpu" (any GPU with Vulkan, Metal or DirectX 12) or "cuda". Counters
/// have 2^precision registers (4 to 16): 10 gives about 3% error on node counts.
#[pyclass]
struct HyperBall {
    graph: Py<VisibilityGraph>,
    method: Method,
    precision: u8,
}

#[pymethods]
impl HyperBall {
    #[new]
    #[pyo3(signature = (graph, method, precision=10))]
    fn new(graph: Py<VisibilityGraph>, method: &str, precision: u8) -> PyResult<Self> {
        if !hll::PRECISIONS.contains(&precision) {
            return Err(invalid(format!("precision must be 4 to 16, not {precision}")));
        }
        Ok(HyperBall { graph, method: Method::named(method).map_err(invalid)?, precision })
    }

    /// Raise RuntimeError if this build or computer can't use a method. For "wgpu", only the
    /// build is checked.
    #[staticmethod]
    fn check(method: &str) -> PyResult<()> {
        Method::named(method).map_err(invalid)?.check().map_err(failed)
    }

    /// Run up to `max_depth` steps (0 for no limit).
    ///
    /// Each of `checkpoints` adds columns for that many steps, named "<measure> [d=N]", if
    /// the run gets that far.
    ///
    /// With `stop_at_edge`, the run stops once a typical point has reached most of what it
    /// can, and returns the step before that. Without it the run carries on, and adds that
    /// step's columns as well.
    ///
    /// `on_step(step, reach, edge_step)` is called after each step. `reach` is the share of the
    /// largest connected area that its median point has reached; `edge_step` is None until that
    /// stops growing. Return True to stop: the result is then `edge_step`, or the current step.
    #[pyo3(signature = (max_depth=0, checkpoints=Vec::new(), stop_at_edge=false, on_step=None))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        max_depth: usize,
        checkpoints: Vec<usize>,
        stop_at_edge: bool,
        on_step: Option<PyObject>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let graph = self.graph.borrow(py);
        let (graph, method, precision): (&VisibilityGraph, _, _) = (&graph, self.method, self.precision);
        let steps = Steps { limit: max_depth, checkpoints: &checkpoints };
        let mut raised = None;
        let watch = EdgeWatch::new(stop_at_edge, on_step.map(|callback| call_back(callback, &mut raised)));
        let result = py.allow_threads(|| hyperball::estimate_measures(graph, method, precision, &steps, watch));
        match raised {
            Some(error) => Err(error),
            None => to_dict(py, result.map_err(failed)?),
        }
    }
}

/// Report steps to a Python function. If it raises an exception, stop the run and leave the
/// exception in `raised`.
fn call_back(callback: PyObject, raised: &mut Option<PyErr>) -> OnStep<'_> {
    Box::new(move |p: Progress| {
        let stop = Python::with_gil(|py| callback.call1(py, (p.step, p.reach, p.edge_step))?.is_truthy(py));
        stop.unwrap_or_else(|error| {
            *raised = Some(error);
            true
        })
    })
}

/// Write results to a GeoPackage, replacing any file that's there. Columns are float64 or
/// uint32 arrays with a value for each point.
#[pyfunction]
fn write_gpkg(
    py: Python<'_>,
    path: PathBuf,
    points: PyReadonlyArray2<'_, f64>,
    columns: &Bound<'_, PyDict>,
    epsg: i32,
) -> PyResult<()> {
    let points = to_points(&points);
    let columns = to_gpkg_columns(columns, points.len())?;
    if path.exists() {
        std::fs::remove_file(&path)?;
    }
    py.allow_threads(|| gpkg::write(&path, &points, &columns, epsg))
        .map_err(|e| failed(format!("could not write {}: {e}", path.display())))
}

fn to_gpkg_columns(columns: &Bound<'_, PyDict>, rows: usize) -> PyResult<Vec<(String, gpkg::Column)>> {
    let convert = |(name, values): (Bound<'_, PyAny>, Bound<'_, PyAny>)| {
        let name: String = name.extract()?;
        let column = match values.extract::<PyReadonlyArray1<'_, u32>>() {
            Ok(whole) => gpkg::Column::Integer(whole.as_array().to_vec()),
            Err(_) => gpkg::Column::Real(values.extract::<PyReadonlyArray1<'_, f64>>()?.as_array().to_vec()),
        };
        if column.len() != rows {
            return Err(invalid(format!("column '{name}' has {} values for {rows} points", column.len())));
        }
        Ok((name, column))
    };
    columns.iter().map(convert).collect()
}

#[pymodule]
fn vga_core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let functions = [
        wrap_pyfunction!(points_in_polygons, module),
        wrap_pyfunction!(build_visibility_graph, module),
        wrap_pyfunction!(local_measures, module),
        wrap_pyfunction!(exact_measures, module),
        wrap_pyfunction!(write_gpkg, module),
    ];
    for function in functions {
        module.add_function(function?)?;
    }
    module.add_class::<VisibilityGraph>()?;
    module.add_class::<HyperBall>()
}
