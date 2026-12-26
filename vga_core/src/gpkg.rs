//! GPKG (GeoPackage) writer — writes VGA metric arrays directly to SQLite/GPKG
//! without going through Python GeoDataFrame serialization.
//!
//! GPKG is SQLite with three metadata tables + a features table with WKB geometry.

use numpy::PyReadonlyArray1;
use numpy::PyReadonlyArray2;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rusqlite::params;

/// Background build of a GeoPackage's metadata tables and R-tree spatial index.
///
/// The index depends only on the cell coordinates, which are known long before the
/// metrics. Starting this job before HyperBall builds the index (the bulk of the write
/// time on large grids) on a plain Rust thread while the GPU works. Pass the job to
/// `write_gpkg(..., index_job=job)` to finish the file: it joins the thread, adds the
/// feature rows, registers the index and renames the file to its final path.
#[pyclass]
pub struct GpkgIndexJob {
    tmp_path: String,
    crs_epsg: i32,
    n: usize,
    handle: Option<std::thread::JoinHandle<Result<(), String>>>,
}

#[pymethods]
impl GpkgIndexJob {
    /// Start building the index into `tmp_path` (removed first if it exists).
    #[new]
    #[pyo3(signature = (tmp_path, coords, crs_epsg=32718))]
    fn new(tmp_path: &str, coords: PyReadonlyArray2<'_, f64>, crs_epsg: i32) -> PyResult<Self> {
        let c = coords.as_array();
        let xy: Vec<(f64, f64)> = (0..c.nrows()).map(|i| (c[[i, 0]], c[[i, 1]])).collect();
        let n = xy.len();
        let path = tmp_path.to_string();
        let handle = std::thread::Builder::new()
            .name("gpkg-index".into())
            .spawn(move || build_index_file(&path, &xy, crs_epsg))
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("spawn gpkg-index: {}", e)))?;
        Ok(Self { tmp_path: tmp_path.to_string(), crs_epsg, n, handle: Some(handle) })
    }
}

impl GpkgIndexJob {
    /// Wait for the background build (without holding the GIL).
    fn join(&mut self, py: Python<'_>) -> PyResult<()> {
        let handle = self.handle.take().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("GpkgIndexJob already used")
        })?;
        py.allow_threads(|| handle.join())
            .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("gpkg-index thread panicked"))?
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }
}

/// Body of the background thread: file header pragmas, GPKG metadata tables and the
/// populated R-tree (ids are 1-based, matching the fids write_gpkg will insert).
fn build_index_file(path: &str, xy: &[(f64, f64)], crs_epsg: i32) -> Result<(), String> {
    use rusqlite::Connection;
    let s = |e: rusqlite::Error| format!("SQLite error (index build): {}", e);
    if std::path::Path::new(path).exists() {
        std::fs::remove_file(path).map_err(|e| format!("Cannot remove existing file: {}", e))?;
    }
    let conn = Connection::open(path).map_err(s)?;
    conn.execute_batch(
        "PRAGMA journal_mode=OFF;
         PRAGMA synchronous=OFF;
         PRAGMA page_size=8192;
         PRAGMA application_id=0x47504B47;
         PRAGMA user_version=10300;",
    )
    .map_err(s)?;
    // The helpers return PyResult; their errors are created lazily, so this thread never
    // needs the GIL unless one fails, and then only to format it.
    create_gpkg_tables(&conn, crs_epsg).map_err(|e| Python::with_gil(|_| e.to_string()))?;
    conn.execute_batch(
        "CREATE VIRTUAL TABLE rtree_vga_results_geom USING rtree(id, minx, maxx, miny, maxy);
         BEGIN TRANSACTION;",
    )
    .map_err(s)?;
    {
        let mut stmt = conn
            .prepare("INSERT INTO rtree_vga_results_geom VALUES (?, ?, ?, ?, ?)")
            .map_err(s)?;
        for (i, &(x, y)) in xy.iter().enumerate() {
            stmt.execute(params![(i + 1) as i64, x, x, y, y]).map_err(s)?;
        }
    }
    conn.execute_batch("COMMIT;").map_err(s)?;
    Ok(())
}

/// Write VGA results directly to a GeoPackage file.
///
/// Takes numpy arrays (coords, metric columns, component IDs) and writes them
/// as a GPKG file using rusqlite. This bypasses the expensive Python dict-of-dicts
/// → GeoDataFrame → Fiona/GPKG serialization path.
///
/// Args:
///     path: Output file path
///     coords: (N, 2) float64 array of point coordinates
///     metric_arrays: dict of {metric_name: float64[N]} numpy arrays
///     comp_id: N-length uint32 array of component IDs
///     crs_epsg: EPSG code for the coordinate reference system (default 32718 = UTM 18S)
///     index_job: optional GpkgIndexJob started earlier with the same coords and CRS; its
///         file already holds the metadata tables and the R-tree, so only the rows, the
///         index registration and triggers are written here, then the file is renamed
///         to `path`.
#[pyfunction]
#[pyo3(signature = (path, coords, metric_arrays, comp_id, crs_epsg=32718, index_job=None))]
pub fn write_gpkg(
    py: Python<'_>,
    path: &str,
    coords: PyReadonlyArray2<'_, f64>,
    metric_arrays: &Bound<'_, PyDict>,
    comp_id: PyReadonlyArray1<'_, u32>,
    crs_epsg: i32,
    index_job: Option<PyRefMut<'_, GpkgIndexJob>>,
) -> PyResult<()> {
    use rusqlite::{params, Connection};

    let coords = coords.as_array();
    let n = coords.nrows();
    let comp_id = comp_id.as_slice()?;

    // With a prebuilt index, finish the job's temporary file and rename it at the end.
    let prebuilt_tmp: Option<String> = match index_job {
        Some(mut job) => {
            if job.n != n || job.crs_epsg != crs_epsg {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "index_job was built for {} cells / EPSG:{}, got {} / EPSG:{}",
                    job.n, job.crs_epsg, n, crs_epsg
                )));
            }
            job.join(py)?;
            Some(job.tmp_path.clone())
        }
        None => None,
    };

    // Collect metric names and their data slices
    let mut metric_names: Vec<String> = Vec::new();
    let mut metric_vecs: Vec<Vec<f64>> = Vec::new();
    for (key, val) in metric_arrays.iter() {
        let name: String = key.extract()?;
        let arr: PyReadonlyArray1<'_, f64> = val.extract()?;
        metric_vecs.push(arr.as_slice()?.to_vec());
        metric_names.push(name);
    }

    // Remove existing file if present
    if std::path::Path::new(path).exists() {
        std::fs::remove_file(path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("Cannot remove existing file: {}", e))
        })?;
    }

    let open_path = prebuilt_tmp.as_deref().unwrap_or(path);
    let conn = Connection::open(open_path).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("SQLite open failed: {}", e))
    })?;

    if prebuilt_tmp.is_some() {
        // Header pragmas and metadata tables were written by the index job; journal
        // and sync settings are per connection.
        conn.execute_batch("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;")
            .map_err(sqlite_err)?;
    } else {
        // Performance pragmas + GPKG identification
        conn.execute_batch(
            "PRAGMA journal_mode=OFF;
             PRAGMA synchronous=OFF;
             PRAGMA page_size=8192;
             PRAGMA application_id=0x47504B47;
             PRAGMA user_version=10300;"  // GPKG 1.3.0
        )
        .map_err(sqlite_err)?;

        // Create GPKG metadata tables
        create_gpkg_tables(&conn, crs_epsg)?;
    }

    // Build feature table DDL
    let mut col_defs = String::from(
        "fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB",
    );
    for name in &metric_names {
        let safe_name = sanitize_column_name(name);
        col_defs.push_str(&format!(", \"{}\" REAL", safe_name));
    }
    col_defs.push_str(", \"Component ID\" INTEGER");

    conn.execute_batch(&format!(
        "CREATE TABLE vga_results ({});",
        col_defs
    ))
    .map_err(sqlite_err)?;

    // Register feature table in GPKG metadata
    register_feature_table(&conn, crs_epsg)?;

    // Prepare insert statement
    let n_cols = metric_names.len() + 1; // metrics + Component ID
    let placeholders: Vec<&str> = std::iter::repeat_n("?", n_cols + 1).collect(); // +1 for geom
    let metric_col_list = metric_names
        .iter()
        .map(|n| format!("\"{}\"", sanitize_column_name(n)))
        .collect::<Vec<_>>();
    let col_list = if metric_col_list.is_empty() {
        "geom, \"Component ID\"".to_string()
    } else {
        format!("geom, {}, \"Component ID\"", metric_col_list.join(", "))
    };
    let insert_sql = format!(
        "INSERT INTO vga_results ({}) VALUES ({})",
        col_list,
        placeholders.join(", ")
    );

    // Single transaction for all inserts
    conn.execute_batch("BEGIN TRANSACTION;").map_err(sqlite_err)?;

    {
        let mut stmt = conn.prepare(&insert_sql).map_err(sqlite_err)?;

        for i in 0..n {
            let x = coords[[i, 0]];
            let y = coords[[i, 1]];
            let wkb = encode_gpkg_point_wkb(x, y, crs_epsg);

            // Build params dynamically
            let mut param_values: Vec<rusqlite::types::Value> = Vec::with_capacity(n_cols + 1);
            param_values.push(rusqlite::types::Value::Blob(wkb));
            for col_data in &metric_vecs {
                param_values.push(rusqlite::types::Value::Real(col_data[i]));
            }
            param_values.push(rusqlite::types::Value::Integer(comp_id[i] as i64));

            stmt.execute(rusqlite::params_from_iter(param_values))
                .map_err(sqlite_err)?;
        }
    }

    // Spatial index (GeoPackage rtree extension). Without it every bbox query
    // and every QGIS render pass scans the whole table. Populated in the same
    // transaction; fids are 1-based AUTOINCREMENT in insertion order.
    // With an index job the R-tree is already built (same ids and coordinates).
    if prebuilt_tmp.is_none() {
        conn.execute_batch(
            "CREATE VIRTUAL TABLE rtree_vga_results_geom USING rtree(id, minx, maxx, miny, maxy);"
        ).map_err(sqlite_err)?;
        let mut stmt = conn
            .prepare("INSERT INTO rtree_vga_results_geom VALUES (?, ?, ?, ?, ?)")
            .map_err(sqlite_err)?;
        for i in 0..n {
            let x = coords[[i, 0]];
            let y = coords[[i, 1]];
            stmt.execute(params![(i + 1) as i64, x, x, y, y]).map_err(sqlite_err)?;
        }
    }
    register_rtree_extension(&conn)?;

    conn.execute_batch("COMMIT;").map_err(sqlite_err)?;

    // Update extent in gpkg_contents
    if n > 0 {
        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        for i in 0..n {
            let x = coords[[i, 0]];
            let y = coords[[i, 1]];
            if x < min_x { min_x = x; }
            if y < min_y { min_y = y; }
            if x > max_x { max_x = x; }
            if y > max_y { max_y = y; }
        }
        conn.execute(
            "UPDATE gpkg_contents SET min_x=?, min_y=?, max_x=?, max_y=? WHERE table_name='vga_results'",
            params![min_x, min_y, max_x, max_y],
        ).map_err(sqlite_err)?;
    }

    if let Some(tmp) = prebuilt_tmp {
        drop(conn);
        std::fs::rename(&tmp, path).map_err(|e| {
            pyo3::exceptions::PyIOError::new_err(format!("rename {} -> {}: {}", tmp, path, e))
        })?;
    }

    Ok(())
}

fn sqlite_err(e: rusqlite::Error) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(format!("SQLite error: {}", e))
}

fn sanitize_column_name(name: &str) -> String {
    // Column names from Rust metrics are already clean, but escape any quotes
    name.replace('"', "\"\"")
}

fn create_gpkg_tables(conn: &rusqlite::Connection, crs_epsg: i32) -> PyResult<()> {
    // gpkg_spatial_ref_sys
    conn.execute_batch(
        "CREATE TABLE gpkg_spatial_ref_sys (
            srs_name TEXT NOT NULL,
            srs_id INTEGER NOT NULL PRIMARY KEY,
            organization TEXT NOT NULL,
            organization_coordsys_id INTEGER NOT NULL,
            definition TEXT NOT NULL,
            description TEXT
        );"
    ).map_err(sqlite_err)?;

    // Insert WGS84 (required by spec) and the target CRS
    conn.execute(
        "INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS 84 geodetic', 4326, 'EPSG', 4326, ?, NULL)",
        params![WKT_4326],
    ).map_err(sqlite_err)?;

    conn.execute(
        "INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined cartesian', -1, 'NONE', -1, 'undefined', NULL)",
        params![],
    ).map_err(sqlite_err)?;

    if crs_epsg != 4326 {
        let (srs_name, wkt) = epsg_wkt(crs_epsg);
        conn.execute(
            "INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, 'EPSG', ?, ?, NULL)",
            params![srs_name, crs_epsg, crs_epsg, wkt],
        ).map_err(sqlite_err)?;
    }

    // gpkg_contents
    conn.execute_batch(
        "CREATE TABLE gpkg_contents (
            table_name TEXT NOT NULL PRIMARY KEY,
            data_type TEXT NOT NULL DEFAULT 'features',
            identifier TEXT UNIQUE,
            description TEXT DEFAULT '',
            last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            min_x DOUBLE,
            min_y DOUBLE,
            max_x DOUBLE,
            max_y DOUBLE,
            srs_id INTEGER,
            CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
        );"
    ).map_err(sqlite_err)?;

    // gpkg_geometry_columns
    conn.execute_batch(
        "CREATE TABLE gpkg_geometry_columns (
            table_name TEXT NOT NULL,
            column_name TEXT NOT NULL,
            geometry_type_name TEXT NOT NULL,
            srs_id INTEGER NOT NULL,
            z TINYINT NOT NULL,
            m TINYINT NOT NULL,
            CONSTRAINT pk_gc PRIMARY KEY (table_name, column_name),
            CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
            CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id)
        );"
    ).map_err(sqlite_err)?;

    Ok(())
}

fn register_feature_table(conn: &rusqlite::Connection, crs_epsg: i32) -> PyResult<()> {
    conn.execute(
        "INSERT INTO gpkg_contents (table_name, data_type, identifier, srs_id) VALUES ('vga_results', 'features', 'vga_results', ?)",
        params![crs_epsg],
    ).map_err(sqlite_err)?;

    conn.execute(
        "INSERT INTO gpkg_geometry_columns VALUES ('vga_results', 'geom', 'POINT', ?, 0, 0)",
        params![crs_epsg],
    ).map_err(sqlite_err)?;

    Ok(())
}

/// Register the rtree spatial index in gpkg_extensions and install the
/// maintenance triggers from the GeoPackage spec (extension_rtree), so that
/// edits made later by OGR/QGIS keep the index in sync.
fn register_rtree_extension(conn: &rusqlite::Connection) -> PyResult<()> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS gpkg_extensions (
            table_name TEXT,
            column_name TEXT,
            extension_name TEXT NOT NULL,
            definition TEXT NOT NULL,
            scope TEXT NOT NULL,
            CONSTRAINT ge_tce UNIQUE (table_name, column_name, extension_name)
        );
        INSERT INTO gpkg_extensions VALUES (
            'vga_results', 'geom', 'gpkg_rtree_index',
            'http://www.geopackage.org/spec120/#extension_rtree', 'write-only'
        );
        CREATE TRIGGER rtree_vga_results_geom_insert AFTER INSERT ON vga_results
            WHEN (new.geom NOT NULL AND NOT ST_IsEmpty(NEW.geom))
        BEGIN
            INSERT OR REPLACE INTO rtree_vga_results_geom VALUES (
                NEW.fid, ST_MinX(NEW.geom), ST_MaxX(NEW.geom), ST_MinY(NEW.geom), ST_MaxY(NEW.geom)
            );
        END;
        CREATE TRIGGER rtree_vga_results_geom_update1 AFTER UPDATE OF geom ON vga_results
            WHEN OLD.fid = NEW.fid AND (NEW.geom NOTNULL AND NOT ST_IsEmpty(NEW.geom))
        BEGIN
            INSERT OR REPLACE INTO rtree_vga_results_geom VALUES (
                NEW.fid, ST_MinX(NEW.geom), ST_MaxX(NEW.geom), ST_MinY(NEW.geom), ST_MaxY(NEW.geom)
            );
        END;
        CREATE TRIGGER rtree_vga_results_geom_update2 AFTER UPDATE OF geom ON vga_results
            WHEN OLD.fid = NEW.fid AND (NEW.geom ISNULL OR ST_IsEmpty(NEW.geom))
        BEGIN
            DELETE FROM rtree_vga_results_geom WHERE id = OLD.fid;
        END;
        CREATE TRIGGER rtree_vga_results_geom_update3 AFTER UPDATE ON vga_results
            WHEN OLD.fid != NEW.fid AND (NEW.geom NOTNULL AND NOT ST_IsEmpty(NEW.geom))
        BEGIN
            DELETE FROM rtree_vga_results_geom WHERE id = OLD.fid;
            INSERT OR REPLACE INTO rtree_vga_results_geom VALUES (
                NEW.fid, ST_MinX(NEW.geom), ST_MaxX(NEW.geom), ST_MinY(NEW.geom), ST_MaxY(NEW.geom)
            );
        END;
        CREATE TRIGGER rtree_vga_results_geom_update4 AFTER UPDATE ON vga_results
            WHEN OLD.fid != NEW.fid AND (NEW.geom ISNULL OR ST_IsEmpty(NEW.geom))
        BEGIN
            DELETE FROM rtree_vga_results_geom WHERE id IN (OLD.fid, NEW.fid);
        END;
        CREATE TRIGGER rtree_vga_results_geom_delete AFTER DELETE ON vga_results
            WHEN old.geom NOT NULL
        BEGIN
            DELETE FROM rtree_vga_results_geom WHERE id = OLD.fid;
        END;"
    ).map_err(sqlite_err)?;
    Ok(())
}

/// Encode a point as GPKG binary geometry (GeoPackage header + WKB).
///
/// Format: 2-byte magic ('GP'), 1-byte version, 1-byte flags,
/// 4-byte SRS ID, 32-byte envelope (minx,maxx,miny,maxy),
/// then standard WKB Point (1-byte order, 4-byte type, 8-byte X, 8-byte Y).
fn encode_gpkg_point_wkb(x: f64, y: f64, srs_id: i32) -> Vec<u8> {
    let mut buf = Vec::with_capacity(60);

    // GPKG header
    buf.extend_from_slice(b"GP");     // magic
    buf.push(0);                       // version 0
    buf.push(0b0000_0010);             // flags: little-endian, envelope type 1 (xy)
    buf.extend_from_slice(&srs_id.to_le_bytes()); // SRS ID

    // Envelope (type 1 = minx, maxx, miny, maxy)
    buf.extend_from_slice(&x.to_le_bytes()); // minx
    buf.extend_from_slice(&x.to_le_bytes()); // maxx
    buf.extend_from_slice(&y.to_le_bytes()); // miny
    buf.extend_from_slice(&y.to_le_bytes()); // maxy

    // WKB Point
    buf.push(1);                       // byte order: little-endian
    buf.extend_from_slice(&1u32.to_le_bytes()); // geometry type: Point
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&y.to_le_bytes());

    buf
}

/// Lookup WKT definition for common EPSG codes used in VGA.
fn epsg_wkt(epsg: i32) -> (&'static str, &'static str) {
    match epsg {
        32718 => ("WGS 84 / UTM zone 18S", WKT_32718),
        32717 => ("WGS 84 / UTM zone 17S", WKT_32717),
        32719 => ("WGS 84 / UTM zone 19S", WKT_32719),
        4326 => ("WGS 84", WKT_4326),
        _ => ("Unknown CRS", "undefined"),
    }
}

// WKT strings for common CRS codes
const WKT_4326: &str = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#;

const WKT_32718: &str = r#"PROJCS["WGS 84 / UTM zone 18S",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-75],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",10000000],UNIT["metre",1]]"#;

const WKT_32717: &str = r#"PROJCS["WGS 84 / UTM zone 17S",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-81],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",10000000],UNIT["metre",1]]"#;

const WKT_32719: &str = r#"PROJCS["WGS 84 / UTM zone 19S",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",-69],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",10000000],UNIT["metre",1]]"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpkg_point_wkb_length() {
        let wkb = encode_gpkg_point_wkb(1.0, 2.0, 32718);
        // GP header (2) + version (1) + flags (1) + srs_id (4) + envelope (32) + WKB point (21) = 61
        assert_eq!(wkb.len(), 61);
        assert_eq!(&wkb[0..2], b"GP");
    }

    #[test]
    fn test_gpkg_point_wkb_roundtrip() {
        let x = 654321.5;
        let y = 5678901.25;
        let wkb = encode_gpkg_point_wkb(x, y, 32718);

        // Check SRS ID
        let srs = i32::from_le_bytes(wkb[4..8].try_into().unwrap());
        assert_eq!(srs, 32718);

        // Check WKB point coordinates (at offset 40)
        let wx = f64::from_le_bytes(wkb[45..53].try_into().unwrap());
        let wy = f64::from_le_bytes(wkb[53..61].try_into().unwrap());
        assert_eq!(wx, x);
        assert_eq!(wy, y);
    }
}
