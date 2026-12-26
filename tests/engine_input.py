"""A small plan with awkward geometry, run through every part of the engine."""
import numpy as np

import vga_core as vc

SPACING = 1.0
RADIUS = 9.0
SIZE = (40, 24)  # metres
OBSTACLES = [  # polygons, each a list of rings (outline, then holes)
    [[(12, -1), (13, -1), (13, 15.5), (12, 15.5)]],  # a wall with a way round it
    [[(20, 4), (28, 4), (28, 12), (20, 12)], [(22, 6), (26, 6), (26, 10), (22, 10)]],  # with a courtyard
    [[(31.3, 17.2), (36.1, 14.8), (37.4, 20.9), (32.2, 21.7)]],  # not square to the grid
    [[(5, 5), (7, 7), (5, 9), (3, 7)]],  # vertices exactly on cell centres
    [[(16, 18), (19, 18), (19, 18.4), (16, 18.4)]],  # thinner than a cell
]


def ring_set(polygons):
    coords = [p for rings in polygons for ring in rings for p in ring]
    sizes = [len(ring) for rings in polygons for ring in rings]
    owner = [i for i, rings in enumerate(polygons) for _ in rings]
    return (np.array(coords, float), np.cumsum([0, *sizes]).astype(np.uint32), np.array(owner, np.uint32))


def analyse_plan():
    """{name: array} for the grid, the graph, and the exact and CPU-estimated measures."""
    w, h = SIZE
    area = ring_set([[[(0, 0), (w, 0), (w, h), (0, h)]]])
    obstacles = ring_set(OBSTACLES)
    xx, yy = np.meshgrid(np.arange(0, w, SPACING), np.arange(0, h, SPACING))
    points = np.column_stack([xx.ravel(), yy.ravel()])
    points = points[vc.points_in_polygons(points, area, on_edge=False, tolerance=1e-6)]
    points = points[~vc.points_in_polygons(points, obstacles, on_edge=True, tolerance=1e-6)]

    graph = vc.build_visibility_graph(points, obstacles, (0.0, 0.0, SPACING, h + 1, w + 1), RADIUS)
    results = {"points": points, "components": graph.component_ids}

    exact = {**vc.local_measures(graph, points, clustering=True), **vc.exact_measures(graph, checkpoints=[2, 3])}
    results.update({f"exact/{k}": v for k, v in exact.items()})
    for stop in (False, True):
        steps = []
        estimate = vc.HyperBall(graph, "cpu", precision=8).run(
            checkpoints=[2, 3], stop_at_edge=stop,
            on_step=lambda step, reach, edge: steps.append((step, reach, edge or 0)) and False)
        prefix = "stopped" if stop else "estimate"
        results.update({f"{prefix}/{k}": v for k, v in estimate.items()})
        results[f"{prefix}/steps"] = np.array(steps)
    return {k.replace(" ", "_"): np.asarray(v) for k, v in results.items()}
