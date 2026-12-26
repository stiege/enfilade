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
    x, y = xx.ravel().copy(), yy.ravel().copy()
    keep = vc.points_in_polygons(x, y, *area, on_edge_value=False, edge_eps=1e-6)
    keep &= ~vc.points_in_polygons(x, y, *obstacles, on_edge_value=True, edge_eps=1e-6)
    points = np.column_stack([x[keep], y[keep]])

    rows, cols = h + 1, w + 1
    offsets, lines = vc.rasterize_cell_lines(obstacles[0], obstacles[1], 0.0, 0.0, cols, rows, SPACING)
    graph = vc.build_visibility_graph(
        points, SPACING, RADIUS, hilbert=False, cell_line_offsets=offsets, cell_line_coords=lines,
        cell_grid_nrows=rows, cell_grid_ncols=cols, cell_grid_origin_x=0.0, cell_grid_origin_y=0.0)
    nodes = np.arange(len(points), dtype=np.int32)
    results = {"points": points, "components": np.asarray(graph.comp_id_array)}

    exact = vc.compute_metrics(graph, nodes, 0, False, depth_checkpoints=[2, 3])
    results.update({f"exact/{k}": v for k, v in exact.items()})
    for stop in (False, True):
        steps = []
        estimate = vc.compute_hyperball_metrics(
            graph, 8, 0, False, depth_checkpoints=[2, 3], stop_at_edge=stop,
            on_step=lambda step, reach, edge: steps.append((step, reach, edge or 0)) and False)
        prefix = "stopped" if stop else "estimate"
        results.update({f"{prefix}/{k}": v for k, v in estimate.items()})
        results[f"{prefix}/steps"] = np.array(steps)
    return {k.replace(" ", "_"): np.asarray(v) for k, v in results.items()}
