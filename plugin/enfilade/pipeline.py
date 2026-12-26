"""VGA pipeline for the QGIS plugin: QGIS layers → grid → sparkSieve graph →
metrics → GeoPackage. Depends only on numpy, the QGIS API and the compiled
`vga_core` engine (no shapely / geopandas), so it runs inside QGIS's Python.
"""
import math
import time
from dataclasses import dataclass

import numpy as np
from qgis.core import (
    QgsCoordinateTransform,
    QgsFeatureRequest,
    QgsGeometry,
    QgsProcessingException,
    QgsProcessingFeatureSource,
    QgsProject,
    QgsUnitTypes,
    QgsWkbTypes,
)

from .steps import StepMonitor, depth_warning

EXACT_CELL_LIMIT = 100_000  # above this, the exact method gets very slow
FEW_CELLS = 200  # below this, the spacing is probably wrong for the area

# The measures that depend on how many steps you look; the engine's names
DEPTH_MEASURES = (
    "Visual Node Count", "Visual Mean Depth",
    "Visual Integration [HH]", "Visual Integration [Tekl]", "Visual Integration [P-value]",
    "Visual Entropy", "Visual Relativised Entropy",
)


def depth_column(measure, depth):
    """Column holding a measure at one of the saved steps."""
    return f"{measure} [d={depth}]"


@dataclass
class Settings:
    spacing: float
    radius: float  # 0 = unlimited
    max_depth: int  # 0 = unlimited
    precision: int
    backend: str  # exact, cpu, wgpu or cuda
    clustering: bool = False
    depths: tuple = ()  # steps to save as well as the last one
    stop_at_edge: bool = False  # estimates only


@dataclass
class Grid:
    coords: np.ndarray  # (N, 2) cell centres
    obstacles: tuple  # ring set, see rings_from_source
    bounds: tuple  # minx, miny, maxx, maxy of the boundary
    epsg: int

    @property
    def diagonal(self):
        minx, miny, maxx, maxy = self.bounds
        return math.hypot(maxx - minx, maxy - miny)


# ── Layers to rings ─────────────────────────────────────────────────────

def epsg_code(crs):
    """EPSG number of a projected CRS in metres; anything else is an error."""
    if crs.isGeographic():
        raise QgsProcessingException(
            f"The study area is in {crs.authid()}, which is in degrees. Reproject it to a "
            "projected CRS in metres, such as your local UTM zone."
        )
    if crs.mapUnits() != QgsUnitTypes.DistanceMeters:
        raise QgsProcessingException(
            f"The study area is in {crs.authid()}, which isn't in metres. Reproject it to a "
            "projected CRS in metres, such as your local UTM zone."
        )
    authid = crs.authid()
    if not authid.upper().startswith("EPSG:"):
        raise QgsProcessingException(f"The study area's CRS ('{authid}') has no EPSG code. Reproject it to one that has.")
    return int(authid.split(":")[1])


def _open_ring(ring):
    """Ring vertices without the repeated closing point; None if degenerate."""
    pts = [(p.x(), p.y()) for p in ring]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    return pts if len(pts) >= 3 else None


def _polygons(source, target_crs):
    """Every polygon of a source as a list of rings, exterior first, in `target_crs`."""
    xform = None
    if source.sourceCrs() != target_crs:
        xform = QgsCoordinateTransform(source.sourceCrs(), target_crs, QgsProject.instance())
    # Footprint data is full of small invalidities that don't matter here
    features = source.getFeatures(
        QgsFeatureRequest().setNoAttributes(), QgsProcessingFeatureSource.FlagSkipGeometryValidityChecks
    )
    for feature in features:
        geom = QgsGeometry(feature.geometry())
        if geom.isEmpty() or QgsWkbTypes.geometryType(geom.wkbType()) != QgsWkbTypes.PolygonGeometry:
            continue
        if xform is not None:
            geom.transform(xform)
        yield from geom.asMultiPolygon() if geom.isMultipart() else [geom.asPolygon()]


def rings_from_source(source, target_crs, feedback):
    """Flatten a polygon source into (ring_coords (K,2), ring_offsets (R+1), ring_polygon (R)).

    Multipolygon parts are separate polygons. A missing source gives an empty set.
    """
    coords, offsets, poly_ids = [], [0], []
    polygons = _polygons(source, target_crs) if source is not None else []
    for pid, rings in enumerate(polygons):
        for pts in filter(None, map(_open_ring, rings)):
            coords.extend(pts)
            offsets.append(len(coords))
            poly_ids.append(pid)
    if source is not None:
        feedback.pushInfo(f"  {source.sourceName()}: {len(set(poly_ids)):,} polygons, {len(coords):,} vertices")
    return (
        np.asarray(coords, dtype=np.float64).reshape(-1, 2),
        np.asarray(offsets, dtype=np.uint32),
        np.asarray(poly_ids, dtype=np.uint32),
    )


def concat_rings(first, second):
    """Join two ring sets, renumbering the second's polygons."""
    (c1, o1, p1), (c2, o2, p2) = first, second
    next_id = int(p1.max()) + 1 if len(p1) else 0
    return (
        np.concatenate([c1, c2]),
        np.concatenate([o1, o2[1:] + len(c1)]).astype(np.uint32),
        np.concatenate([p1, p2 + next_id]).astype(np.uint32),
    )


# ── Grid ────────────────────────────────────────────────────────────────

def depthmapx_grid_origin(minx, miny, maxx, maxy, spacing):
    """Grid origin and dimensions matching depthmapX PointMap::setGrid."""
    xoffset = math.fmod(minx, spacing)
    yoffset = math.fmod(miny, spacing)
    if xoffset < spacing / 2.0:
        xoffset += spacing
    if xoffset > spacing / 2.0:
        xoffset -= spacing
    if yoffset < spacing / 2.0:
        yoffset += spacing
    if yoffset > spacing / 2.0:
        yoffset -= spacing
    width = maxx - minx
    height = maxy - miny
    cols = int(math.floor((xoffset + width) / spacing + 0.5)) + 1
    rows = int(math.floor((yoffset + height) / spacing + 0.5)) + 1
    return minx - xoffset, miny - yoffset, cols, rows


def grid_cells(vc, boundary, obstacles, spacing):
    """Cell centres on multiples of `spacing`, inside the boundary and outside every obstacle."""
    minx, miny = boundary[0].min(axis=0)
    maxx, maxy = boundary[0].max(axis=0)
    xs = np.arange(math.ceil(minx / spacing) * spacing, maxx, spacing)
    ys = np.arange(math.ceil(miny / spacing) * spacing, maxy, spacing)
    xx, yy = np.meshgrid(xs, ys)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    # depthmapX semantics: a centre on the boundary line is outside, a centre
    # on an obstacle edge is blocked (edge tolerance: a millionth of a cell).
    tolerance = spacing * 1e-6
    points = points[vc.points_in_polygons(points, boundary, on_edge=False, tolerance=tolerance)]
    points = points[~vc.points_in_polygons(points, obstacles, on_edge=True, tolerance=tolerance)]
    return points, (minx, miny, maxx, maxy)


def build_grid(vc, sources, spacing, feedback):
    """Read the (boundary, obstacles, more obstacles or None) sources and lay out the grid."""
    boundary, obstacles, extra = sources
    crs = boundary.sourceCrs()
    epsg = epsg_code(crs)
    feedback.setProgressText("Reading layers")
    area = rings_from_source(boundary, crs, feedback)
    if len(area[2]) == 0:
        raise QgsProcessingException("The study area has no polygons.")
    blocks = concat_rings(rings_from_source(obstacles, crs, feedback), rings_from_source(extra, crs, feedback))
    feedback.setProgressText("Placing grid cells")
    coords, bounds = grid_cells(vc, area, blocks, spacing)
    if len(coords) == 0:
        raise QgsProcessingException(
            "No grid cells fit in the study area. Check that the layers overlap, and try a smaller grid spacing."
        )
    feedback.pushInfo(f"  {len(coords):,} cells")
    if len(coords) < FEW_CELLS:
        feedback.pushWarning(f"Only {len(coords)} grid cells. Use a smaller grid spacing for a useful result.")
    return Grid(coords, blocks, bounds, epsg)


# ── Analysis ────────────────────────────────────────────────────────────

def check_backend(vc, backend, cells, feedback):
    """Fail or warn about an unsuitable method before the slow steps start."""
    if backend == "cuda":
        try:
            vc.HyperBall.check("cuda")
        except RuntimeError as e:
            raise QgsProcessingException(f"The CUDA method isn't available ({e}). Choose another method.") from e
    if backend == "exact" and cells > EXACT_CELL_LIMIT:
        feedback.pushWarning(
            f"{cells:,} cells is a lot for the exact method, and it can't be stopped once it starts. "
            "The GPU estimate is much faster."
        )


def visibility_graph(vc, grid, spacing, radius):
    minx, miny, maxx, maxy = grid.bounds
    bl_x, bl_y, cols, rows = depthmapx_grid_origin(minx, miny, maxx, maxy, spacing)
    return vc.build_visibility_graph(grid.coords, grid.obstacles, (bl_x, bl_y, spacing, rows, cols), radius)


def depth_measures(vc, graph, settings, monitor):
    """The measures that depend on how many steps you look, as {column name: array}."""
    depths = list(settings.depths)
    if settings.backend == "exact":
        return vc.exact_measures(graph, settings.max_depth, depths)
    try:
        return vc.HyperBall(graph, settings.backend, settings.precision).run(
            settings.max_depth, depths, stop_at_edge=settings.stop_at_edge, on_step=monitor)
    except RuntimeError as e:
        raise QgsProcessingException(f"The GPU run failed: {e}. The exact and CPU methods don't need a GPU.") from e
    finally:
        monitor.finished()


def fill_saved_depths(arrays, settings, monitor, feedback):
    """Account for every step the user asked to save. If the run finished before a step, there
    was nothing left to reach, so the final values are that step's values."""
    missing = [d for d in settings.depths if depth_column(DEPTH_MEASURES[0], d) not in arrays]
    if missing and monitor.stopped:
        feedback.pushWarning(f"Not saved, because the run stopped first: step {', '.join(map(str, missing))}.")
        return
    for depth in missing:
        arrays.update({depth_column(m, depth): arrays[m] for m in DEPTH_MEASURES})


def saved_depths(arrays):
    """The steps that have their own columns, in order."""
    prefix, suffix = depth_column(DEPTH_MEASURES[0], "|").split("|")
    return sorted(int(name[len(prefix):-len(suffix)]) for name in arrays if name.startswith(prefix))


def run(vc, grid, settings, output_path, feedback):
    """Analyse the grid and write the GeoPackage. Returns {cells, edges, arrays, depth, edge_step},
    where depth is the main result's step (0 = no limit), or None if cancelled."""
    started = time.perf_counter()
    cells = len(grid.coords)
    monitor = StepMonitor(settings, feedback)
    check_backend(vc, settings.backend, cells, feedback)
    warning = depth_warning(settings)
    if warning:
        feedback.pushWarning(warning)
    radius = settings.radius if settings.radius > 0 else grid.diagonal
    feedback.setProgress(5)

    feedback.setProgressText("Finding which cells see each other")
    graph = visibility_graph(vc, grid, settings.spacing, radius)
    feedback.pushInfo(f"  {graph.edge_count:,} sightlines ({time.perf_counter() - started:.1f} s)")
    if feedback.isCanceled():
        return None
    feedback.setProgress(40)

    feedback.setProgressText("Computing measures")
    arrays = {**vc.local_measures(graph, grid.coords, settings.clustering),
              **depth_measures(vc, graph, settings, monitor)}
    if feedback.isCanceled():
        return None
    fill_saved_depths(arrays, settings, monitor, feedback)
    depth = monitor.keeps if monitor.stopped else settings.max_depth
    if monitor.stopped:
        feedback.pushInfo(f"Stopped early. The results are for step {depth}.")
    feedback.setProgress(90)

    feedback.setProgressText("Saving results")
    vc.write_gpkg(output_path, grid.coords, {**arrays, "Component ID": graph.component_ids}, grid.epsg)
    feedback.setProgress(100)
    feedback.pushInfo(f"Done in {time.perf_counter() - started:.1f} s")
    return {
        "cells": cells, "edges": graph.edge_count, "arrays": arrays,
        "depth": depth, "edge_step": monitor.edge_step,
    }
