//! Points, line segments, rectangles and the cell grid.
//!
//! `Segment::near`, `Segment::crosses` and the grid's cell arithmetic follow
//! depthmapX (genlib/p2dpoly.cpp, salalib/spacepix.cpp; see NOTICE.md), so that
//! edge cases fall the same way.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Point { x, y }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub min: Point,
    pub max: Point,
}

/// Sides of a rectangle a point is beyond, as bits.
mod beyond {
    pub const LEFT: u8 = 1;
    pub const RIGHT: u8 = 2;
    pub const BOTTOM: u8 = 4;
    pub const TOP: u8 = 8;
}

impl Rect {
    /// Holds nothing; grows with `include`.
    pub const EMPTY: Rect = Rect {
        min: Point::new(f64::INFINITY, f64::INFINITY),
        max: Point::new(f64::NEG_INFINITY, f64::NEG_INFINITY),
    };

    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x
    }

    pub fn include(&mut self, p: Point) {
        self.min = Point::new(self.min.x.min(p.x), self.min.y.min(p.y));
        self.max = Point::new(self.max.x.max(p.x), self.max.y.max(p.y));
    }

    /// Whether `p` is inside, or outside by no more than `margin`.
    pub fn contains(&self, p: Point, margin: f64) -> bool {
        p.x >= self.min.x - margin
            && p.x <= self.max.x + margin
            && p.y >= self.min.y - margin
            && p.y <= self.max.y + margin
    }

    fn sides_beyond(&self, p: Point) -> u8 {
        let across = if p.x < self.min.x {
            beyond::LEFT
        } else if p.x > self.max.x {
            beyond::RIGHT
        } else {
            0
        };
        let along = if p.y < self.min.y {
            beyond::BOTTOM
        } else if p.y > self.max.y {
            beyond::TOP
        } else {
            0
        };
        across | along
    }

    /// Where the line through `s` meets the edge named by the highest bit of `sides`.
    fn cut(&self, s: &Segment, sides: u8) -> Point {
        let (dx, dy) = (s.b.x - s.a.x, s.b.y - s.a.y);
        let at_height = |y: f64| Point::new(s.a.x + dx * (y - s.a.y) / dy, y);
        let at_width = |x: f64| Point::new(x, s.a.y + dy * (x - s.a.x) / dx);
        if sides & beyond::TOP != 0 {
            at_height(self.max.y)
        } else if sides & beyond::BOTTOM != 0 {
            at_height(self.min.y)
        } else if sides & beyond::RIGHT != 0 {
            at_width(self.max.x)
        } else {
            at_width(self.min.x)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub a: Point,
    pub b: Point,
}

impl Segment {
    pub const fn new(a: Point, b: Point) -> Self {
        Segment { a, b }
    }

    pub fn length(&self) -> f64 {
        ((self.b.x - self.a.x).powi(2) + (self.b.y - self.a.y).powi(2)).sqrt()
    }

    fn bounds(&self) -> Rect {
        Rect {
            min: Point::new(self.a.x.min(self.b.x), self.a.y.min(self.b.y)),
            max: Point::new(self.a.x.max(self.b.x), self.a.y.max(self.b.y)),
        }
    }

    /// Whether the bounding boxes touch: a quick test to make before `crosses`,
    /// which is only right for segments that pass it. depthmapX intersect_region().
    #[inline]
    pub fn near(&self, other: &Segment, tolerance: f64) -> bool {
        let (s, o) = (self.bounds(), other.bounds());
        !(s.max.x < o.min.x - tolerance
            || o.max.x < s.min.x - tolerance
            || s.max.y < o.min.y - tolerance
            || o.max.y < s.min.y - tolerance)
    }

    /// Whether the segments cross or touch. depthmapX intersect_line().
    #[inline]
    pub fn crosses(&self, other: &Segment, tolerance: f64) -> bool {
        self.side_of(other.a) * self.side_of(other.b) <= tolerance
            && other.side_of(self.a) * other.side_of(self.b) <= tolerance
    }

    /// Positive on one side of the line through the segment, negative on the other.
    #[inline]
    fn side_of(&self, p: Point) -> f64 {
        (self.a.y - self.b.y) * (p.x - self.a.x) + (self.b.x - self.a.x) * (p.y - self.a.y)
    }

    /// The part inside `rect`, if any (Cohen-Sutherland).
    pub fn clipped_to(&self, rect: &Rect) -> Option<Segment> {
        let mut s = *self;
        let (mut a_beyond, mut b_beyond) = (rect.sides_beyond(s.a), rect.sides_beyond(s.b));
        while a_beyond | b_beyond != 0 {
            if a_beyond & b_beyond != 0 {
                return None;
            }
            if a_beyond != 0 {
                s.a = rect.cut(&s, a_beyond);
                a_beyond = rect.sides_beyond(s.a);
            } else {
                s.b = rect.cut(&s, b_beyond);
                b_beyond = rect.sides_beyond(s.b);
            }
        }
        Some(s)
    }
}

/// A row and column of the grid; may be outside it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    pub row: i64,
    pub col: i64,
}

/// Square cells in rows from the bottom left.
#[derive(Clone, Copy, Debug)]
pub struct CellGrid {
    /// Centre of the bottom-left cell.
    pub origin: Point,
    pub spacing: f64,
    pub rows: usize,
    pub cols: usize,
}

impl CellGrid {
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Position in cell units, with cell boundaries at whole numbers.
    pub fn to_cells(self, p: Point) -> Point {
        let half = self.spacing / 2.0;
        Point::new(
            (p.x - self.origin.x + half) / self.spacing,
            (p.y - self.origin.y + half) / self.spacing,
        )
    }

    pub fn cell_at(&self, p: Point) -> Cell {
        let p = self.to_cells(p);
        Cell { row: p.y.floor() as i64, col: p.x.floor() as i64 }
    }

    /// Place of a cell in row-by-row order; None if it's outside the grid.
    #[inline]
    pub fn index(&self, cell: Cell) -> Option<usize> {
        let inside = |i: i64, n: usize| i >= 0 && i < n as i64;
        (inside(cell.row, self.rows) && inside(cell.col, self.cols))
            .then(|| cell.row as usize * self.cols + cell.col as usize)
    }

    /// The cell's square, enlarged by `margin` on every side.
    #[inline]
    pub fn square(&self, cell: Cell, margin: f64) -> Rect {
        let half = self.spacing / 2.0;
        let x = self.origin.x + cell.col as f64 * self.spacing;
        let y = self.origin.y + cell.row as f64 * self.spacing;
        Rect {
            min: Point::new(x - half - margin, y - half - margin),
            max: Point::new(x + half + margin, y + half + margin),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(x0: f64, y0: f64, x1: f64, y1: f64) -> Segment {
        Segment::new(Point::new(x0, y0), Point::new(x1, y1))
    }

    fn meets(a: Segment, b: Segment) -> bool {
        a.near(&b, 1e-10) && a.crosses(&b, 1e-10)
    }

    #[test]
    fn crossing_and_touching_segments_meet() {
        assert!(meets(segment(0.0, 0.0, 10.0, 10.0), segment(0.0, 10.0, 10.0, 0.0)));
        assert!(meets(segment(0.0, 5.0, 10.0, 5.0), segment(5.0, 0.0, 5.0, 5.0)), "T-junction");
    }

    #[test]
    fn parallel_and_separate_segments_do_not_meet() {
        assert!(!meets(segment(0.0, 0.0, 10.0, 0.0), segment(0.0, 5.0, 10.0, 5.0)));
        assert!(!meets(segment(0.0, 0.0, 5.0, 0.0), segment(10.0, 0.0, 10.0, 5.0)));
        assert!(!meets(segment(0.0, 0.0, 1.0, 0.0), segment(2.0, 0.0, 3.0, 0.0)), "in line, but apart");
    }

    #[test]
    fn clipping_keeps_only_the_part_inside() {
        let rect = Rect { min: Point::new(0.0, 0.0), max: Point::new(2.0, 1.0) };
        assert_eq!(segment(-1.0, 0.5, 3.0, 0.5).clipped_to(&rect), Some(segment(0.0, 0.5, 2.0, 0.5)));
        assert_eq!(segment(1.0, -1.0, 1.0, 3.0).clipped_to(&rect), Some(segment(1.0, 0.0, 1.0, 1.0)));
        assert_eq!(segment(0.5, 0.5, 1.0, 0.5).clipped_to(&rect), Some(segment(0.5, 0.5, 1.0, 0.5)));
        assert_eq!(segment(3.0, 0.0, 3.0, 1.0).clipped_to(&rect), None, "all to the right");
        assert_eq!(segment(-1.0, 0.9, 0.2, 2.9).clipped_to(&rect), None, "past the corner");
    }

    #[test]
    fn grid_finds_cells_and_their_squares() {
        let grid = CellGrid { origin: Point::new(100.0, 50.0), spacing: 2.0, rows: 3, cols: 4 };
        let cell = grid.cell_at(Point::new(104.9, 51.1));
        assert_eq!(cell, Cell { row: 1, col: 2 });
        assert_eq!(grid.index(cell), Some(6));
        assert_eq!(grid.square(cell, 0.0), Rect { min: Point::new(103.0, 51.0), max: Point::new(105.0, 53.0) });
        for outside in [Cell { row: -1, col: 0 }, Cell { row: 3, col: 0 }, Cell { row: 0, col: 4 }] {
            assert_eq!(grid.index(outside), None);
        }
    }
}
