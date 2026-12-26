//! Grid-construction helpers exposed to Python so that callers without
//! shapely/geopandas (the QGIS plugin) can build the VGA grid and the
//! per-cell obstacle line arrays from raw ring coordinates.
//!
//! Polygons are passed flat: `ring_coords` is an (K, 2) array of vertices of
//! all rings concatenated, `ring_offsets` (R+1) delimits rings, and
//! `ring_polygon` (R) gives the polygon id of each ring (exterior and holes
//! share an id). Rings need not be closed; the closing edge is implied.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use rayon::prelude::*;

struct Rings<'a> {
    coords: ndarray::ArrayView2<'a, f64>,
    offsets: &'a [u32],
    polygon: &'a [u32],
}

impl<'a> Rings<'a> {
    fn n_rings(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
    fn ring(&self, r: usize) -> ndarray::ArrayView2<'_, f64> {
        let (s, e) = (self.offsets[r] as usize, self.offsets[r + 1] as usize);
        self.coords.slice(ndarray::s![s..e, ..])
    }
}

/// Even-odd crossing test of (x, y) against one ring (closing edge implied).
/// Returns (crossings, on_edge): `on_edge` is true when the point lies on one
/// of the ring's segments (within `eps`), where even-odd parity is undefined.
fn crossings(ring: ndarray::ArrayView2<'_, f64>, x: f64, y: f64, eps: f64) -> (u32, bool) {
    let n = ring.nrows();
    if n < 3 {
        return (0, false);
    }
    let mut c = 0u32;
    let mut on_edge = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = (ring[[i, 0]], ring[[i, 1]]);
        let (xj, yj) = (ring[[j, 0]], ring[[j, 1]]);
        // point-to-segment distance
        let (dx, dy) = (xi - xj, yi - yj);
        let len2 = dx * dx + dy * dy;
        let t = if len2 > 0.0 { (((x - xj) * dx + (y - yj) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
        let (px, py) = (xj + t * dx, yj + t * dy);
        if (x - px).abs() <= eps && (y - py).abs() <= eps {
            on_edge = true;
        }
        if (yi > y) != (yj > y) {
            let x_int = xj + (y - yj) * (xi - xj) / (yi - yj);
            if x < x_int {
                c += 1;
            }
        }
        j = i;
    }
    (c, on_edge)
}

/// Boolean mask: which points lie inside the union of the given polygons
/// (even-odd over each polygon's exterior + holes, then OR across polygons).
///
/// Points exactly on a polygon edge (within `edge_eps`) get `on_edge_value`
/// instead of the undefined parity: pass False when testing the study
/// boundary (a cell centre on the boundary line is outside, as depthmapX's
/// flood fill cannot reach it) and True when testing obstacles (a centre on
/// a wall line is blocked).
///
/// Args:
///     x, y: point coordinates (N)
///     ring_coords: (K, 2) vertices of all rings
///     ring_offsets: (R+1) start index of each ring in ring_coords
///     ring_polygon: (R) polygon id per ring
///     on_edge_value: result for points lying on an edge
///     edge_eps: tolerance for "on the edge" in coordinate units
#[pyfunction]
#[pyo3(signature = (x, y, ring_coords, ring_offsets, ring_polygon, on_edge_value=false, edge_eps=1e-9))]
pub fn points_in_polygons<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    ring_coords: PyReadonlyArray2<'_, f64>,
    ring_offsets: PyReadonlyArray1<'_, u32>,
    ring_polygon: PyReadonlyArray1<'_, u32>,
    on_edge_value: bool,
    edge_eps: f64,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let x = x.as_slice()?;
    let y = y.as_slice()?;
    if x.len() != y.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("x and y must have the same length"));
    }
    let rings = Rings {
        coords: ring_coords.as_array(),
        offsets: ring_offsets.as_slice()?,
        polygon: ring_polygon.as_slice()?,
    };
    let n_rings = rings.n_rings();
    if rings.polygon.len() != n_rings {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "ring_polygon must have one entry per ring",
        ));
    }
    let n_poly = rings.polygon.iter().copied().max().map_or(0, |m| m as usize + 1);

    // Per-polygon bounding boxes and ring lists.
    let mut poly_rings: Vec<Vec<usize>> = vec![Vec::new(); n_poly];
    let mut bbox = vec![[f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY]; n_poly];
    for r in 0..n_rings {
        let pid = rings.polygon[r] as usize;
        poly_rings[pid].push(r);
        for row in rings.ring(r).rows() {
            let b = &mut bbox[pid];
            b[0] = b[0].min(row[0]);
            b[1] = b[1].min(row[1]);
            b[2] = b[2].max(row[0]);
            b[3] = b[3].max(row[1]);
        }
    }

    // Coarse bucket grid over the polygons' extent for candidate lookup.
    let (gx0, gy0, gx1, gy1) = bbox.iter().filter(|b| b[0].is_finite()).fold(
        (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        |a, b| (a.0.min(b[0]), a.1.min(b[1]), a.2.max(b[2]), a.3.max(b[3])),
    );
    let mask: Vec<bool> = if !gx0.is_finite() {
        vec![false; x.len()]
    } else {
        let nb = ((n_poly as f64).sqrt().ceil() as usize).clamp(1, 2048);
        let cw = ((gx1 - gx0) / nb as f64).max(1e-9);
        let ch = ((gy1 - gy0) / nb as f64).max(1e-9);
        let bucket = |px: f64, py: f64| -> Option<(usize, usize)> {
            if px < gx0 || px > gx1 || py < gy0 || py > gy1 {
                return None;
            }
            Some((
                (((px - gx0) / cw) as usize).min(nb - 1),
                (((py - gy0) / ch) as usize).min(nb - 1),
            ))
        };
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nb * nb];
        for (pid, b) in bbox.iter().enumerate() {
            if !b[0].is_finite() {
                continue;
            }
            let (bx0, by0) = bucket(b[0], b[1]).unwrap();
            let (bx1, by1) = bucket(b[2], b[3]).unwrap();
            for by in by0..=by1 {
                for bx in bx0..=bx1 {
                    buckets[by * nb + bx].push(pid as u32);
                }
            }
        }
        (0..x.len())
            .into_par_iter()
            .map(|i| {
                let (px, py) = (x[i], y[i]);
                let Some((bx, by)) = bucket(px, py) else { return false };
                let mut inside = false;
                for &pid in &buckets[by * nb + bx] {
                    let b = &bbox[pid as usize];
                    if px < b[0] - edge_eps || px > b[2] + edge_eps || py < b[1] - edge_eps || py > b[3] + edge_eps {
                        continue;
                    }
                    let mut c = 0u32;
                    let mut on_edge = false;
                    for &r in &poly_rings[pid as usize] {
                        let (cr, oe) = crossings(rings.ring(r), px, py, edge_eps);
                        c += cr;
                        on_edge |= oe;
                    }
                    if on_edge {
                        // An edge point decides the whole test: on an obstacle it is
                        // blocked; on the boundary it is outside.
                        return on_edge_value;
                    }
                    if c % 2 == 1 {
                        inside = true;
                    }
                }
                inside
            })
            .collect()
    };
    Ok(mask.into_pyarray_bound(py))
}

/// Cells touched by a segment, matching depthmapX pixelateLineTouching
/// (salalib/spacepix.cpp; see NOTICE.md). Grid coordinates have cell
/// boundaries at integers; (bl_x, bl_y) is the bottom-left cell *centre*.
fn touch_segment(
    x0: f64, y0: f64, x1: f64, y1: f64,
    bl_x: f64, bl_y: f64, cols: i64, rows: i64, spacing: f64,
    out: &mut Vec<(i64, i64)>,
) {
    let tol = 1e-10;
    let half = spacing / 2.0;
    let mut gx0 = (x0 - bl_x + half) / spacing;
    let mut gy0 = (y0 - bl_y + half) / spacing;
    let mut gx1 = (x1 - bl_x + half) / spacing;
    let mut gy1 = (y1 - bl_y + half) / spacing;
    let w = (gx1 - gx0).abs();
    let h = (gy1 - gy0).abs();
    out.clear();
    let mark = |r: i64, c: i64, out: &mut Vec<(i64, i64)>| {
        if r >= 0 && r < rows && c >= 0 && c < cols && !out.contains(&(r, c)) {
            out.push((r, c));
        }
    };
    if w < tol && h < tol {
        mark(gy0.floor() as i64, gx0.floor() as i64, out);
        return;
    }
    if w > h {
        if gx0 > gx1 {
            std::mem::swap(&mut gx0, &mut gx1);
            std::mem::swap(&mut gy0, &mut gy1);
        }
        let grad = (gy1 - gy0) / (gx1 - gx0);
        let cnst = gy0 - grad * gx0;
        let sgn = if gy1 >= gy0 { 1.0 } else { -1.0 };
        let first = (gx0 - tol).floor() as i64;
        let last = (gx1 + tol).floor() as i64;
        for i in first..=last {
            let entry = if i == first { gx0 } else { i as f64 };
            let exit = if i == last { gx1 } else { (i + 1) as f64 };
            let r1 = (entry * grad + cnst - sgn * tol).floor() as i64;
            let r2 = (exit * grad + cnst + sgn * tol).floor() as i64;
            mark(r1, i, out);
            if r1 != r2 {
                mark(r2, i, out);
                if (r2 - r1).abs() == 2 {
                    mark((r1 + r2).div_euclid(2), i, out);
                }
            }
        }
    } else {
        if gy0 > gy1 {
            std::mem::swap(&mut gx0, &mut gx1);
            std::mem::swap(&mut gy0, &mut gy1);
        }
        let grad = (gx1 - gx0) / (gy1 - gy0);
        let cnst = gx0 - grad * gy0;
        let sgn = if gx1 >= gx0 { 1.0 } else { -1.0 };
        let first = (gy0 - tol).floor() as i64;
        let last = (gy1 + tol).floor() as i64;
        for i in first..=last {
            let entry = if i == first { gy0 } else { i as f64 };
            let exit = if i == last { gy1 } else { (i + 1) as f64 };
            let c1 = (entry * grad + cnst - sgn * tol).floor() as i64;
            let c2 = (exit * grad + cnst + sgn * tol).floor() as i64;
            mark(i, c1, out);
            if c1 != c2 {
                mark(i, c2, out);
                if (c2 - c1).abs() == 2 {
                    mark(i, (c1 + c2).div_euclid(2), out);
                }
            }
        }
    }
}

/// Rasterise obstacle ring edges into per-cell segment lists in the CSR layout
/// expected by `build_visibility_graph` (`cell_line_offsets` in units of f64,
/// 4 per segment; `cell_line_coords` = x0, y0, x1, y1 …).
///
/// Args:
///     ring_coords, ring_offsets: rings as for `points_in_polygons`
///     bl_x, bl_y: bottom-left cell centre (from the depthmapX grid origin)
///     cols, rows: cell-grid dimensions
///     spacing: cell size
#[pyfunction]
pub fn rasterize_cell_lines<'py>(
    py: Python<'py>,
    ring_coords: PyReadonlyArray2<'_, f64>,
    ring_offsets: PyReadonlyArray1<'_, u32>,
    bl_x: f64,
    bl_y: f64,
    cols: usize,
    rows: usize,
    spacing: f64,
) -> PyResult<(Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<f64>>)> {
    let coords = ring_coords.as_array();
    let offsets = ring_offsets.as_slice()?;
    let n_rings = offsets.len().saturating_sub(1);

    // Pass 1: (cell, segment) pairs, per ring in parallel.
    let per_ring: Vec<Vec<(u32, [f64; 4])>> = (0..n_rings)
        .into_par_iter()
        .map(|r| {
            let (s, e) = (offsets[r] as usize, offsets[r + 1] as usize);
            let n = e - s;
            let mut pairs = Vec::new();
            let mut cells = Vec::new();
            if n < 2 {
                return pairs;
            }
            for i in 0..n {
                let j = if i + 1 < n { i + 1 } else { 0 }; // closing edge
                let (x0, y0) = (coords[[s + i, 0]], coords[[s + i, 1]]);
                let (x1, y1) = (coords[[s + j, 0]], coords[[s + j, 1]]);
                if i + 1 == n && x0 == x1 && y0 == y1 {
                    continue; // already closed
                }
                touch_segment(x0, y0, x1, y1, bl_x, bl_y, cols as i64, rows as i64, spacing, &mut cells);
                for &(rr, cc) in &cells {
                    pairs.push(((rr as usize * cols + cc as usize) as u32, [x0, y0, x1, y1]));
                }
            }
            pairs
        })
        .collect();

    let n_cells = rows * cols;
    let mut counts = vec![0u32; n_cells + 1];
    for v in &per_ring {
        for (c, _) in v {
            counts[*c as usize + 1] += 4;
        }
    }
    for i in 0..n_cells {
        counts[i + 1] += counts[i];
    }
    let total = counts[n_cells] as usize;
    let mut out = vec![0.0f64; total];
    let mut pos: Vec<u32> = counts[..n_cells].to_vec();
    for v in &per_ring {
        for (c, seg) in v {
            let p = pos[*c as usize] as usize;
            out[p..p + 4].copy_from_slice(seg);
            pos[*c as usize] += 4;
        }
    }
    Ok((counts.into_pyarray_bound(py), out.into_pyarray_bound(py)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crossings_square() {
        let sq = ndarray::arr2(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        assert_eq!(crossings(sq.view(), 0.5, 0.5, 1e-9), (1, false));
        assert_eq!(crossings(sq.view(), 1.5, 0.5, 1e-9).0 % 2, 0);
        assert_eq!(crossings(sq.view(), 0.5, -0.5, 1e-9).0 % 2, 0);
        assert!(crossings(sq.view(), 0.0, 0.5, 1e-9).1, "point on the left edge is on_edge");
        assert!(crossings(sq.view(), 0.5, 1.0, 1e-9).1, "point on the top edge is on_edge");
    }

    #[test]
    fn test_touch_segment_diagonal_and_axis() {
        let mut cells = Vec::new();
        // Horizontal segment across three cells of a 1 m grid with bottom-left centre at (0,0)
        touch_segment(-0.4, 0.0, 2.4, 0.0, 0.0, 0.0, 10, 10, 1.0, &mut cells);
        let mut c: Vec<_> = cells.iter().map(|&(r, col)| (r, col)).collect();
        c.sort();
        assert_eq!(c, vec![(0, 0), (0, 1), (0, 2)]);
        // Diagonal through cells (0,0),(1,1)
        touch_segment(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 10, 10, 1.0, &mut cells);
        assert!(cells.contains(&(0, 0)) && cells.contains(&(1, 1)));
    }
}
