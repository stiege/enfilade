//! Geometric primitives for visibility graph construction.
//!
//! Provides per-cell building line segments (CellLines) and line-segment
//! intersection tests used by the SparkSieve visibility backend.

/// Per-cell building line segments for geometric visibility checking.
///
/// Mirrors depthmapX's blockLines(): building edge segments are assigned to
/// every grid cell they touch (via pixelateLineTouching).  During visibility
/// checks, the actual line geometry is tested for intersection rather than
/// a binary "cell is blocked" flag.
///
/// Data is stored in CSR format:
/// - `offsets[cell_idx]` .. `offsets[cell_idx + 1]` = range in `coords`
/// - `coords` = flat [x0, y0, x1, y1, x0, y0, x1, y1, ...]
/// - cell_idx = row * ncols + col
pub struct CellLines {
    pub offsets: Vec<u32>,
    pub coords: Vec<f64>,
    pub nrows: usize,
    pub ncols: usize,
}

impl CellLines {
    /// Iterate line segments stored in a given cell.
    /// Returns pairs of (x0, y0, x1, y1).
    #[inline]
    pub fn lines_in_cell(&self, row: usize, col: usize) -> &[f64] {
        if row >= self.nrows || col >= self.ncols {
            return &[];
        }
        let idx = row * self.ncols + col;
        let start = self.offsets[idx] as usize;
        let end = self.offsets[idx + 1] as usize;
        &self.coords[start..end]
    }
}

/// Test if two line segments intersect (cross-product test).
///
/// Matches depthmapX `intersect_line()` exactly: both endpoint pairs must
/// satisfy the cross-product inequality (<= tolerance).  Touching counts
/// as intersection.
#[inline]
pub fn intersect_segments(
    ax0: f64, ay0: f64, ax1: f64, ay1: f64,
    bx0: f64, by0: f64, bx1: f64, by1: f64,
    tolerance: f64,
) -> bool {
    // Cross product: is point (px,py) left/right of line (lx0,ly0)→(lx1,ly1)?
    // cross = (ly0-ly1)*(px-lx0) + (lx1-lx0)*(py-ly0)
    let cross_b0_on_a = (ay0 - ay1) * (bx0 - ax0) + (ax1 - ax0) * (by0 - ay0);
    let cross_b1_on_a = (ay0 - ay1) * (bx1 - ax0) + (ax1 - ax0) * (by1 - ay0);
    let cross_a0_on_b = (by0 - by1) * (ax0 - bx0) + (bx1 - bx0) * (ay0 - by0);
    let cross_a1_on_b = (by0 - by1) * (ax1 - bx0) + (bx1 - bx0) * (ay1 - by0);
    cross_b0_on_a * cross_b1_on_a <= tolerance && cross_a0_on_b * cross_a1_on_b <= tolerance
}

/// Bounding-box overlap test (fast reject before intersection).
///
/// Matches depthmapX `intersect_region()`.
#[inline]
pub fn intersect_region_pub(
    ax0: f64, ay0: f64, ax1: f64, ay1: f64,
    bx0: f64, by0: f64, bx1: f64, by1: f64,
    tolerance: f64,
) -> bool {
    let (a_minx, a_maxx) = if ax0 < ax1 { (ax0, ax1) } else { (ax1, ax0) };
    let (a_miny, a_maxy) = if ay0 < ay1 { (ay0, ay1) } else { (ay1, ay0) };
    let (b_minx, b_maxx) = if bx0 < bx1 { (bx0, bx1) } else { (bx1, bx0) };
    let (b_miny, b_maxy) = if by0 < by1 { (by0, by1) } else { (by1, by0) };
    !(a_maxx < b_minx - tolerance || b_maxx < a_minx - tolerance
        || a_maxy < b_miny - tolerance || b_maxy < a_miny - tolerance)
}

#[cfg(test)]
mod tests {
    use super::*;

    // --- intersect_segments tests ---

    #[test]
    fn test_segments_crossing() {
        // X pattern: (0,0)-(10,10) crosses (0,10)-(10,0)
        assert!(intersect_segments(
            0.0, 0.0, 10.0, 10.0,
            0.0, 10.0, 10.0, 0.0,
            1e-10,
        ));
    }

    #[test]
    fn test_segments_parallel() {
        // Parallel horizontal lines
        assert!(!intersect_segments(
            0.0, 0.0, 10.0, 0.0,
            0.0, 5.0, 10.0, 5.0,
            1e-10,
        ));
    }

    #[test]
    fn test_segments_touching_endpoint() {
        // T-junction: (0,5)-(10,5) touches (5,0)-(5,5)
        assert!(intersect_segments(
            0.0, 5.0, 10.0, 5.0,
            5.0, 0.0, 5.0, 5.0,
            1e-10,
        ));
    }

    #[test]
    fn test_segments_non_crossing() {
        // L shape — segments don't cross
        assert!(!intersect_segments(
            0.0, 0.0, 5.0, 0.0,
            10.0, 0.0, 10.0, 5.0,
            1e-10,
        ));
    }
}
