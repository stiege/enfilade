"""Every measure against depthmapX itself, on a small plan with three walls and a 0.5 m grid.

depthmapx/*.csv are from depthmapXcli 02ceaec, with 16 bits instead of 4 for the offsets that it
saves (https://github.com/SpaceGroupUCL/depthmapX/issues/467):

  -m IMPORT -if plan.dxf          # the outline and WALLS below, as lines
  -m VISPREP -pg 0.5 -pp 1,1 -pm
  -m VGA -vm visibility -vg -vl -vr 2      (or -vr n)
  -m EXPORT -em pointmap-data-csv
"""
import csv
from pathlib import Path

import numpy as np
import pytest

import vga_core as vc
from engine_input import ring_set

SIZE, SPACING = (16, 12), 0.5  # metres
WALLS = [(5.1, 3.1, 5.5, 12.0), (9.3, 0.0, 9.7, 7.7), (12.1, 4.3, 14.5, 5.9)]
MEASURES = 13


def reference(name):
    """({measure: array}, points) in row order from the bottom left."""
    with open(Path(__file__).parent / "depthmapx" / f"{name}.csv") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (float(r["y"]), float(r["x"])))
    columns = {c.removesuffix(" R2"): np.array([float(r[c]) for r in rows]) for c in rows[0] if c not in ("Ref", "x", "y")}
    return columns, np.array([[float(r["x"]), float(r["y"])] for r in rows])


@pytest.mark.parametrize("name, max_depth", [("two_steps", 2), ("no_limit", 0)])
def test_every_measure_matches_depthmapx(name, max_depth):
    expected, points = reference(name)
    walls = ring_set([[[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]] for x0, y0, x1, y1 in WALLS])
    grid = (0.0, 0.0, SPACING, int(SIZE[1] / SPACING) + 1, int(SIZE[0] / SPACING) + 1)
    graph = vc.build_visibility_graph(points, walls, grid, radius=100.0)
    found = {**vc.local_measures(graph, points, clustering=True), **vc.exact_measures(graph, max_depth)}
    assert sorted(found) == sorted(expected) and len(found) == MEASURES
    for measure, values in expected.items():
        np.testing.assert_allclose(found[measure], values, rtol=2e-6, err_msg=measure)
