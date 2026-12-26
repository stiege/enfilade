"""GeoPackages written by the engine, read back with other programs' code."""
import sqlite3

import geopandas as gpd
import numpy as np
import pytest

import vga_core as vc

N = 50
EPSG = 32718


@pytest.fixture
def points():
    return np.column_stack([np.linspace(500000, 500100, N), np.linspace(5600000, 5600200, N)])


@pytest.fixture
def columns():
    random = np.random.default_rng(42)
    components = np.zeros(N, dtype=np.uint32)
    components[40:] = 1
    return {
        "Connectivity": random.uniform(10, 200, N),
        "Visual Integration [HH]": random.uniform(0.5, 3, N),
        'A "quoted" name': random.uniform(0, 1, N),
        "Component ID": components,
    }


@pytest.fixture
def path(tmp_path):
    return tmp_path / "test.gpkg"


def test_everything_survives(path, points, columns):
    vc.write_gpkg(path, points, columns, EPSG)
    layer = gpd.read_file(path)
    assert [c for c in layer.columns if c != "geometry"] == list(columns)
    for name, values in columns.items():
        np.testing.assert_array_equal(layer[name], values)
    assert np.issubdtype(layer["Component ID"].dtype, np.integer)
    np.testing.assert_array_equal(np.column_stack([layer.geometry.x, layer.geometry.y]), points)
    assert layer.crs.to_epsg() == EPSG


def test_the_spatial_index_finds_points(path, points, columns):
    vc.write_gpkg(path, points, columns, EPSG)
    x, y = points[7]
    found = gpd.read_file(path, bbox=(x - 0.1, y - 0.1, x + 0.1, y + 0.1))
    np.testing.assert_array_equal(found["Connectivity"], columns["Connectivity"][7:8])


def test_extent_is_recorded(path, points, columns):
    vc.write_gpkg(path, points, columns, EPSG)
    with sqlite3.connect(path) as file:
        extent = file.execute("SELECT min_x, min_y, max_x, max_y FROM gpkg_contents").fetchone()
    assert extent == (*points.min(axis=0), *points.max(axis=0))


def test_undefined_values_become_null(path):
    vc.write_gpkg(path, np.array([[1.0, 2.0], [3.0, 4.0]]), {"Visual Entropy": np.array([np.nan, 1.5])}, EPSG)
    np.testing.assert_array_equal(gpd.read_file(path)["Visual Entropy"], [np.nan, 1.5])


def test_an_existing_file_is_replaced(path, points, columns):
    vc.write_gpkg(path, points, columns, EPSG)
    vc.write_gpkg(path, points[:3], {"Connectivity": columns["Connectivity"][:3]}, 4326)
    layer = gpd.read_file(path)
    assert len(layer) == 3 and layer.crs.to_epsg() == 4326


def test_columns_of_the_wrong_length_are_refused(path, points):
    with pytest.raises(ValueError, match="'Short' has 3 values for 50 points"):
        vc.write_gpkg(path, points, {"Short": np.zeros(3)}, EPSG)
    assert not path.exists()
