//! Obstacle lines, filed under every cell they pass through.

use crate::geometry::{Cell, CellGrid, Point, Segment};
use crate::polygons::Rings;
use rayon::prelude::*;

const TOLERANCE: f64 = 1e-10; // in cells

pub struct ObstacleLines {
    /// Where each cell's lines start in `lines`, plus the end of the last.
    offsets: Vec<u32>,
    lines: Vec<Segment>,
}

impl ObstacleLines {
    pub fn new(rings: &Rings<'_>, grid: &CellGrid) -> Self {
        let by_ring: Vec<Vec<(usize, Segment)>> =
            (0..rings.len()).into_par_iter().map(|ring| lines_by_cell(rings, ring, grid)).collect();

        let mut offsets = vec![0u32; grid.len() + 1];
        for &(cell, _) in by_ring.iter().flatten() {
            offsets[cell + 1] += 1;
        }
        for cell in 0..grid.len() {
            offsets[cell + 1] += offsets[cell];
        }
        let nowhere = Point::new(0.0, 0.0);
        let mut lines = vec![Segment::new(nowhere, nowhere); offsets[grid.len()] as usize];
        let mut next = offsets.clone();
        for &(cell, line) in by_ring.iter().flatten() {
            lines[next[cell] as usize] = line;
            next[cell] += 1;
        }
        ObstacleLines { offsets, lines }
    }

    /// Lines passing through the cell with this grid index, at their full length.
    #[inline]
    pub fn in_cell(&self, index: usize) -> &[Segment] {
        &self.lines[self.offsets[index] as usize..self.offsets[index + 1] as usize]
    }
}

/// (cell, line) for every cell each side of a ring passes through.
fn lines_by_cell(rings: &Rings<'_>, ring: usize, grid: &CellGrid) -> Vec<(usize, Segment)> {
    let mut found = Vec::new();
    if rings.vertices(ring).count() < 2 {
        return found;
    }
    let sides = rings.sides(ring).count();
    for (i, side) in rings.sides(ring).enumerate() {
        let already_closed = i + 1 == sides && side.a == side.b;
        if !already_closed {
            found.extend(cells_touched(&side, grid).into_iter().map(|cell| (cell, side)));
        }
    }
    found
}

/// Indexes of the cells a line touches, each once. depthmapX pixelateLineTouching().
fn cells_touched(line: &Segment, grid: &CellGrid) -> Vec<usize> {
    let (a, b) = (grid.to_cells(line.a), grid.to_cells(line.b));
    let mut touched = Vec::new();
    let mut touch = |cell: Cell| {
        if let Some(index) = grid.index(cell) {
            if !touched.contains(&index) {
                touched.push(index);
            }
        }
    };
    let (width, height) = ((b.x - a.x).abs(), (b.y - a.y).abs());
    if width < TOLERANCE && height < TOLERANCE {
        touch(Cell { row: a.y.floor() as i64, col: a.x.floor() as i64 });
    } else if width > height {
        walk((a.x, a.y), (b.x, b.y), |col, row| touch(Cell { row, col }));
    } else {
        walk((a.y, a.x), (b.y, b.x), |row, col| touch(Cell { row, col }));
    }
    touched
}

/// Follow a line one cell at a time along the axis it's longest in. Points are (along
/// that axis, across it), and so are the cells passed to `touch`.
fn walk(a: (f64, f64), b: (f64, f64), mut touch: impl FnMut(i64, i64)) {
    let (from, to) = if a.0 > b.0 { (b, a) } else { (a, b) };
    let gradient = (to.1 - from.1) / (to.0 - from.0);
    let start = from.1 - gradient * from.0;
    // Lean outwards by the tolerance, so a line along a cell boundary touches both sides
    let lean = if to.1 >= from.1 { TOLERANCE } else { -TOLERANCE };
    let first = (from.0 - TOLERANCE).floor() as i64;
    let last = (to.0 + TOLERANCE).floor() as i64;
    for along in first..=last {
        let entry = if along == first { from.0 } else { along as f64 };
        let exit = if along == last { to.0 } else { (along + 1) as f64 };
        let across_in = (entry * gradient + start - lean).floor() as i64;
        let across_out = (exit * gradient + start + lean).floor() as i64;
        touch(along, across_in);
        touch(along, across_out);
        if (across_out - across_in).abs() == 2 {
            touch(along, (across_in + across_out).div_euclid(2));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    const GRID: CellGrid = CellGrid { origin: Point::new(0.0, 0.0), spacing: 1.0, rows: 10, cols: 10 };

    fn touched(x0: f64, y0: f64, x1: f64, y1: f64) -> Vec<usize> {
        let mut cells = cells_touched(&Segment::new(Point::new(x0, y0), Point::new(x1, y1)), &GRID);
        cells.sort_unstable();
        cells
    }

    #[test]
    fn lines_touch_the_cells_they_cross() {
        assert_eq!(touched(-0.4, 0.0, 2.4, 0.0), [0, 1, 2]);
        assert_eq!(touched(0.0, 2.4, 0.0, -0.4), [0, 10, 20]);
        assert_eq!(touched(1.2, 1.2, 1.2, 1.2), [11], "a point");
        assert_eq!(touched(-5.0, 0.0, 0.0, 0.0), [0], "cells outside the grid are left out");
    }

    #[test]
    fn a_line_along_a_boundary_touches_both_sides() {
        assert_eq!(touched(0.0, 0.5, 1.0, 0.5), [0, 1, 10, 11]);
    }

    #[test]
    fn a_diagonal_touches_both_ends() {
        let cells = touched(0.0, 0.0, 1.0, 1.0);
        assert!(cells.contains(&0) && cells.contains(&11));
    }

    #[test]
    fn a_ring_is_closed_once() {
        for coords in [
            arr2(&[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 1.0]]), // first vertex repeated
            arr2(&[[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [3.0, 3.0]]),
        ] {
            let rings = Rings::new(coords.view(), &[0, 4], &[0]).unwrap();
            let lines = ObstacleLines::new(&rings, &GRID);
            assert!(!lines.in_cell(22).is_empty(), "the closing side passes through (2, 2)");
            assert!(lines.in_cell(55).is_empty());
        }
    }
}
