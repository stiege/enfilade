//! Writes results as a GeoPackage: a SQLite file with one row per cell, the tables that say
//! what's in it, and a spatial index. Without the index, QGIS would read every row to draw.

use crate::geometry::{Point, Rect};
use rusqlite::types::Value;
use rusqlite::{params, params_from_iter, Connection, Result};
use std::path::Path;

/// One column of results.
pub enum Column {
    Real(Vec<f64>),
    Integer(Vec<u32>),
}

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Column::Real(values) => values.len(),
            Column::Integer(values) => values.len(),
        }
    }

    fn sql_type(&self) -> &'static str {
        match self {
            Column::Real(_) => "REAL",
            Column::Integer(_) => "INTEGER",
        }
    }

    fn value(&self, row: usize) -> Value {
        match self {
            Column::Real(values) => Value::Real(values[row]),
            Column::Integer(values) => Value::Integer(values[row].into()),
        }
    }
}

/// Write a new file with a point for each cell. `path` must not exist.
pub fn write(path: &Path, points: &[Point], columns: &[(String, Column)], epsg: i32) -> Result<()> {
    let mut file = create(path)?;
    let writing = file.transaction()?;
    writing.execute_batch(include_str!("gpkg/tables.sql"))?;
    describe(&writing, points, epsg)?;
    write_rows(&writing, points, columns, epsg)?;
    index(&writing, points)?;
    // Last, or adding each row above would set them off
    writing.execute_batch(include_str!("gpkg/index_upkeep.sql"))?;
    writing.commit()
}

fn create(path: &Path) -> Result<Connection> {
    let file = Connection::open(path)?;
    // No journal: if this is interrupted, the file is useless either way
    file.execute_batch("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA page_size=8192;")?;
    // "GPKG" and version 1.3, in the file's header
    file.execute_batch("PRAGMA application_id=0x47504B47; PRAGMA user_version=10300;")?;
    Ok(file)
}

/// Say which coordinate system the file uses and what area it covers.
fn describe(file: &Connection, points: &[Point], epsg: i32) -> Result<()> {
    // Programs that read GeoPackages, QGIS included, look the EPSG code up themselves
    file.execute(
        "INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES ('EPSG:' || ?1, ?1, 'EPSG', ?1, 'undefined', NULL)",
        [epsg],
    )?;
    let mut extent = Rect::EMPTY;
    points.iter().for_each(|&p| extent.include(p));
    let known = |v: f64| (!points.is_empty()).then_some(v);
    file.execute(
        "INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id)
         VALUES ('vga_results', 'features', 'vga_results', ?, ?, ?, ?, ?)",
        params![known(extent.min.x), known(extent.min.y), known(extent.max.x), known(extent.max.y), epsg],
    )?;
    file.execute("INSERT INTO gpkg_geometry_columns VALUES ('vga_results', 'geom', 'POINT', ?, 0, 0)", [epsg])?;
    Ok(())
}

fn write_rows(file: &Connection, points: &[Point], columns: &[(String, Column)], epsg: i32) -> Result<()> {
    let mut declared = vec!["fid INTEGER PRIMARY KEY AUTOINCREMENT".to_string(), "geom BLOB".to_string()];
    declared.extend(columns.iter().map(|(name, c)| format!("\"{}\" {}", name.replace('"', "\"\""), c.sql_type())));
    file.execute(&format!("CREATE TABLE vga_results ({})", declared.join(", ")), [])?;
    // The row number, left empty for SQLite to fill in, then the geometry and the columns
    let mut insert =
        file.prepare(&format!("INSERT INTO vga_results VALUES (NULL, ?{})", ", ?".repeat(columns.len())))?;
    for (row, &point) in points.iter().enumerate() {
        let geometry = Value::Blob(encode_point(point, epsg));
        let values = columns.iter().map(|(_, column)| column.value(row));
        insert.execute(params_from_iter(std::iter::once(geometry).chain(values)))?;
    }
    Ok(())
}

/// Add every point to the spatial index. Rows are numbered from 1.
fn index(file: &Connection, points: &[Point]) -> Result<()> {
    let mut insert = file.prepare("INSERT INTO rtree_vga_results_geom VALUES (?, ?, ?, ?, ?)")?;
    for (p, row) in points.iter().zip(1i64..) {
        insert.execute(params![row, p.x, p.x, p.y, p.y])?;
    }
    Ok(())
}

/// A point in GeoPackage's own format: a header with its bounds, then standard WKB.
fn encode_point(p: Point, epsg: i32) -> Vec<u8> {
    const LITTLE_ENDIAN_WITH_BOUNDS: u8 = 0b0000_0010;
    const WKB_LITTLE_ENDIAN: u8 = 1;
    const WKB_POINT: u32 = 1;
    let mut bytes = Vec::with_capacity(61);
    bytes.extend(b"GP");
    bytes.extend([0, LITTLE_ENDIAN_WITH_BOUNDS]);
    bytes.extend(epsg.to_le_bytes());
    for bound in [p.x, p.x, p.y, p.y] {
        bytes.extend(bound.to_le_bytes());
    }
    bytes.push(WKB_LITTLE_ENDIAN);
    bytes.extend(WKB_POINT.to_le_bytes());
    bytes.extend(p.x.to_le_bytes());
    bytes.extend(p.y.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_are_encoded_as_the_standard_says() {
        let bytes = encode_point(Point::new(654321.5, 5678901.25), 32718);
        assert_eq!(bytes.len(), 61);
        assert_eq!(&bytes[..4], b"GP\0\x02");
        assert_eq!(bytes[4..8], 32718i32.to_le_bytes());
        assert_eq!(bytes[45..53], 654321.5f64.to_le_bytes());
        assert_eq!(bytes[53..61], 5678901.25f64.to_le_bytes());
    }
}
