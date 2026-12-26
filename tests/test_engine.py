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
    obstacles = (
        np.array(rings, dtype=np.float64).reshape(-1, 2),
        np.arange(0, 4 * len(rings) + 1, 4, dtype=np.uint32),
        np.arange(len(rings), dtype=np.uint32),
    )
    return coords, vc.build_visibility_graph(coords, obstacles, (0.0, 0.0, 1.0, N, N), 100.0)


def exact(coords, graph):
    return {**vc.local_measures(graph, coords), **vc.exact_measures(graph)}


FULL_WALL = [(WALL_X - 0.1, -1.0, WALL_X + 0.1, N + 1.0)]
WALL_WITH_DOOR = [
    (WALL_X - 0.1, -1.0, WALL_X + 0.1, DOOR_ROWS[0] - 0.5),
    (WALL_X - 0.1, DOOR_ROWS[1] + 0.5, WALL_X + 0.1, N + 1.0),
]


def test_open_floor_sees_everything():
    m = exact(*build([]))
    np.testing.assert_array_equal(m["Connectivity"], N * N - 1)
    np.testing.assert_allclose(m["Visual Mean Depth"], 1.0)


def test_solid_wall_splits_the_floor():
    coords, graph = build(FULL_WALL)
    left = coords[:, 0] < WALL_X
    m = exact(coords, graph)
    np.testing.assert_array_equal(m["Connectivity"][left], left.sum() - 1)
    np.testing.assert_array_equal(m["Connectivity"][~left], (~left).sum() - 1)
    assert len(np.unique(graph.component_ids)) == 2


def test_door_joins_the_rooms():
    coords, graph = build(WALL_WITH_DOOR)
    m = exact(coords, graph)
    assert len(np.unique(graph.component_ids)) == 1
    np.testing.assert_array_equal(m["Visual Node Count"], N * N)
    assert m["Visual Mean Depth"].max() > 1.0


def test_hyperball_cpu_agrees_with_exact():
    coords, graph = build(WALL_WITH_DOOR)
    m = exact(coords, graph)
    hb = vc.HyperBall(graph, "cpu", precision=12).run()
    for name in ("Visual Node Count", "Visual Mean Depth", "Visual Controllability"):
        np.testing.assert_allclose(hb[name], m[name], rtol=0.05)


def test_bad_settings_raise():
    _, graph = build([])
    with pytest.raises(ValueError, match="unknown method"):
        vc.HyperBall(graph, "nope")
    with pytest.raises(ValueError, match="precision"):
        vc.HyperBall(graph, "cpu", precision=3)


def test_an_exception_in_on_step_stops_the_run():
    _, graph = build(WALL_WITH_DOOR)
    calls = []

    def fail(*step):
        calls.append(step)
        raise KeyError("from the callback")

    with pytest.raises(KeyError, match="from the callback"):
        vc.HyperBall(graph, "cpu").run(on_step=fail)
    assert len(calls) == 1
