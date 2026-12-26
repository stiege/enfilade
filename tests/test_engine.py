"""End-to-end engine tests: grid cells and obstacles in, measures out."""

import numpy as np
import pytest

import vga_core as vc

N = 21  # cells per side, 1 m spacing
WALL_X = 10.5  # wall between columns 10 and 11
DOOR_ROWS = (10, 11)  # the wall stops either side of these rows


def build(walls):
    """Visibility graph of an N x N grid with the given (x0, y0, x1, y1) rectangles as obstacles."""
    ys, xs = np.mgrid[0:N, 0:N].astype(np.float64)
    coords = np.column_stack([xs.ravel(), ys.ravel()])
    rings = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for x0, y0, x1, y1 in walls]
    ring_coords = np.array([p for r in rings for p in r], dtype=np.float64).reshape(-1, 2)
    ring_offsets = np.arange(0, 4 * len(rings) + 1, 4, dtype=np.uint32)
    offsets, lines = vc.rasterize_cell_lines(ring_coords, ring_offsets, 0.0, 0.0, N, N, 1.0)
    graph = vc.build_visibility_graph(
        coords, 1.0, 100.0, hilbert=False,
        cell_line_offsets=offsets, cell_line_coords=lines,
        cell_grid_nrows=N, cell_grid_ncols=N,
        cell_grid_origin_x=0.0, cell_grid_origin_y=0.0,
    )
    return coords, graph


def exact(graph):
    return dict(vc.compute_metrics(graph, np.arange(N * N, dtype=np.int32), 0, True))


FULL_WALL = [(WALL_X - 0.1, -1.0, WALL_X + 0.1, N + 1.0)]
WALL_WITH_DOOR = [
    (WALL_X - 0.1, -1.0, WALL_X + 0.1, DOOR_ROWS[0] - 0.5),
    (WALL_X - 0.1, DOOR_ROWS[1] + 0.5, WALL_X + 0.1, N + 1.0),
]


def test_open_floor_sees_everything():
    _, graph = build([])
    m = exact(graph)
    np.testing.assert_array_equal(m["Connectivity"], N * N - 1)
    np.testing.assert_allclose(m["Visual Mean Depth"], 1.0)


def test_solid_wall_splits_the_floor():
    coords, graph = build(FULL_WALL)
    left = coords[:, 0] < WALL_X
    m = exact(graph)
    np.testing.assert_array_equal(m["Connectivity"][left], left.sum() - 1)
    np.testing.assert_array_equal(m["Connectivity"][~left], (~left).sum() - 1)
    assert len(np.unique(np.asarray(graph.comp_id_array))) == 2


def test_door_joins_the_rooms():
    _, graph = build(WALL_WITH_DOOR)
    m = exact(graph)
    assert len(np.unique(np.asarray(graph.comp_id_array))) == 1
    np.testing.assert_array_equal(m["Visual Node Count"], N * N)
    assert m["Visual Mean Depth"].max() > 1.0


def test_hyperball_cpu_agrees_with_exact():
    _, graph = build(WALL_WITH_DOOR)
    m = exact(graph)
    hb = dict(vc.compute_hyperball_metrics(graph, 12, 0, False))
    for name in ("Visual Node Count", "Visual Mean Depth"):
        np.testing.assert_allclose(hb[name], m[name], rtol=0.05)


def test_unknown_gpu_backend_raises():
    _, graph = build([])
    with pytest.raises(RuntimeError, match="unknown gpu_backend"):
        vc.compute_hyperball_metrics(graph, 10, 3, True, gpu_backend="nope")
