"""Tests for the Rust GPKG writer (vga_core.write_gpkg)."""

import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest

import vga_core as vc


@pytest.fixture
def sample_data():
    """Create sample VGA-like data for testing."""
    np.random.seed(42)
    n = 50
    coords = np.column_stack([
        np.linspace(500000, 500100, n),
        np.linspace(5600000, 5600100, n),
    ]).astype(np.float64)
    metric_arrays = {
        "Connectivity": np.random.uniform(10, 200, n).astype(np.float64),
        "Visual Mean Depth": np.random.uniform(1, 5, n).astype(np.float64),
        "Visual Integration [HH]": np.random.uniform(0.5, 3.0, n).astype(np.float64),
    }
    comp_id = np.zeros(n, dtype=np.uint32)
    comp_id[40:] = 1  # two components
    return coords, metric_arrays, comp_id


class TestWriteGpkg:
    def test_roundtrip_values(self, sample_data, tmp_path):
        """Written metric values survive a geopandas roundtrip exactly."""
        coords, metric_arrays, comp_id = sample_data
        path = str(tmp_path / "test.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        gdf = gpd.read_file(path)

        assert len(gdf) == len(coords)
        for col, orig in metric_arrays.items():
            np.testing.assert_array_equal(gdf[col].values, orig)

    def test_coordinates_exact(self, sample_data, tmp_path):
        """Point geometries have exact coordinate values."""
        coords, metric_arrays, comp_id = sample_data
        path = str(tmp_path / "test.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        gdf = gpd.read_file(path)

        for i in range(len(coords)):
            pt = gdf.geometry.iloc[i]
            assert pt.x == pytest.approx(coords[i, 0], abs=1e-10)
            assert pt.y == pytest.approx(coords[i, 1], abs=1e-10)

    def test_crs_preserved(self, sample_data, tmp_path):
        """CRS EPSG code roundtrips correctly."""
        coords, metric_arrays, comp_id = sample_data
        path = str(tmp_path / "test.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        gdf = gpd.read_file(path)

        assert gdf.crs is not None
        assert gdf.crs.to_epsg() == 32718

    def test_component_id_column(self, sample_data, tmp_path):
        """Component ID is written as an integer column."""
        coords, metric_arrays, comp_id = sample_data
        path = str(tmp_path / "test.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        gdf = gpd.read_file(path)

        np.testing.assert_array_equal(gdf["Component ID"].values, comp_id)

    def test_extent_populated(self, sample_data, tmp_path):
        """gpkg_contents extent matches actual coordinate range."""
        coords, metric_arrays, comp_id = sample_data
        path = str(tmp_path / "test.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)

        import sqlite3
        con = sqlite3.connect(path)
        row = con.execute(
            "SELECT min_x, min_y, max_x, max_y FROM gpkg_contents"
        ).fetchone()
        con.close()

        assert row[0] == pytest.approx(coords[:, 0].min())
        assert row[1] == pytest.approx(coords[:, 1].min())
        assert row[2] == pytest.approx(coords[:, 0].max())
        assert row[3] == pytest.approx(coords[:, 1].max())

    def test_empty_metric_dict(self, tmp_path):
        """Handles an empty metric dictionary (just geometry + comp_id)."""
        coords = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        comp_id = np.array([0, 0], dtype=np.uint32)
        path = str(tmp_path / "empty_metrics.gpkg")

        vc.write_gpkg(path, coords, {}, comp_id, crs_epsg=4326)
        gdf = gpd.read_file(path)

        assert len(gdf) == 2
        assert "Component ID" in gdf.columns

    def test_nan_values_preserved(self, tmp_path):
        """NaN metric values (e.g. entropy for HyperBall) survive roundtrip."""
        coords = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        metric_arrays = {
            "Visual Entropy": np.array([float("nan"), 1.5], dtype=np.float64),
        }
        comp_id = np.array([0, 0], dtype=np.uint32)
        path = str(tmp_path / "nan_test.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        gdf = gpd.read_file(path)

        assert np.isnan(gdf["Visual Entropy"].iloc[0])
        assert gdf["Visual Entropy"].iloc[1] == pytest.approx(1.5)

    def test_overwrites_existing_file(self, sample_data, tmp_path):
        """Overwrites an existing GPKG without error."""
        coords, metric_arrays, comp_id = sample_data
        path = str(tmp_path / "overwrite.gpkg")

        # Write twice
        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)

        gdf = gpd.read_file(path)
        assert len(gdf) == len(coords)

    def test_many_metric_columns(self, tmp_path):
        """Handles the full set of 13 VGA metric columns."""
        n = 10
        coords = np.column_stack([
            np.arange(n, dtype=np.float64),
            np.arange(n, dtype=np.float64),
        ])
        metric_names = [
            "Connectivity", "Visual Node Count", "Visual Mean Depth",
            "Visual Integration [HH]", "Visual Integration [Tekl]",
            "Visual Integration [P-value]", "Visual Control",
            "Visual Controllability", "Visual Clustering Coefficient",
            "Visual Entropy", "Visual Relativised Entropy",
            "Point First Moment", "Point Second Moment",
        ]
        metric_arrays = {
            name: np.random.uniform(0, 10, n).astype(np.float64)
            for name in metric_names
        }
        comp_id = np.zeros(n, dtype=np.uint32)
        path = str(tmp_path / "full_metrics.gpkg")

        vc.write_gpkg(path, coords, metric_arrays, comp_id, crs_epsg=32718)
        gdf = gpd.read_file(path)

        for name in metric_names:
            assert name in gdf.columns
            np.testing.assert_array_equal(gdf[name].values, metric_arrays[name])
