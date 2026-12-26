//! One eighth of the view from a cell, and the angles in it that are still open.

use crate::geometry::{Cell, Point, Rect, Segment};
use std::cmp::Ordering;

/// Allowance for rounding in angles.
const ANGLE_TOLERANCE: f64 = 1e-10;
/// Angles closer than this are the same.
const SAME_ANGLE: f64 = 1e-15;
/// Distance in metres within which an obstacle's corner counts as being on the cell's centre.
const ON_CENTRE: f64 = 1e-9;

/// ```text
///   \ 6 | 7 /
///   0 \ | / 1
///   - -   - -
///   2 / | \ 3
///   / 4 | 5 \
/// ```
#[derive(Debug)]
pub struct Octant {
    right: bool,
    up: bool,
    /// Whether it opens sideways (0 to 3) or up and down (4 to 7).
    sideways: bool,
    /// Cells straight ahead lie in two octants, as do cells on the diagonal. One of the two
    /// owns them. For the diagonal, that's the sideways one.
    owns_straight_ahead: bool,
}

const fn octant(right: bool, up: bool, sideways: bool, owns_straight_ahead: bool) -> Octant {
    Octant { right, up, sideways, owns_straight_ahead }
}

impl Octant {
    pub const ALL: [Octant; 8] = [
        octant(false, true, true, true),
        octant(true, true, true, true),
        octant(false, false, true, false),
        octant(true, false, true, false),
        octant(false, false, false, false),
        octant(true, false, false, true),
        octant(false, true, false, true),
        octant(true, true, false, false),
    ];

    /// Angle of a point seen from `centre`, as a slope: 0 is straight ahead, 1 the diagonal.
    /// Points outside the octant give other values.
    #[inline]
    fn slope(&self, p: Point, centre: Point) -> f64 {
        let across = if self.right { p.x - centre.x } else { centre.x - p.x };
        let along = if self.up { p.y - centre.y } else { centre.y - p.y };
        if self.sideways { along / across } else { across / along }
    }

    /// The cell `depth` ahead of `source` and `index` to the side.
    #[inline]
    pub fn cell(&self, source: Cell, depth: i64, index: i64) -> Cell {
        let (x, y) = if self.sideways { (depth, index) } else { (index, depth) };
        Cell {
            row: if self.up { source.row + y } else { source.row - y },
            col: if self.right { source.col + x } else { source.col - x },
        }
    }

    /// Whether this octant, not its neighbour, reports the cell `index` to the side at `depth`.
    #[inline]
    pub fn owns(&self, depth: i64, index: i64) -> bool {
        (index != 0 || self.owns_straight_ahead) && (index != depth || self.sideways)
    }

    /// The part of the cell around `centre` that this octant looks across: a quarter, plus
    /// `margin` over the line straight ahead.
    pub fn part_of_cell(&self, centre: Point, half: f64, margin: f64) -> Rect {
        let (x_margin, y_margin) = if self.sideways { (0.0, margin) } else { (margin, 0.0) };
        let range = |c: f64, positive: bool, margin: f64| {
            if positive { (c - margin, c + half) } else { (c - half, c + margin) }
        };
        let (x, y) = (range(centre.x, self.right, x_margin), range(centre.y, self.up, y_margin));
        Rect { min: Point::new(x.0, y.0), max: Point::new(x.1, y.1) }
    }
}

/// A range of slopes: open if it's a gap, closed if it's a block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub start: f64,
    pub end: f64,
}

impl Range {
    /// Indexes of the cells at `depth` that this gap at least touches.
    #[inline]
    pub fn cells(&self, depth: i64) -> std::ops::RangeInclusive<i64> {
        let depth_f = depth as f64;
        let first = (self.start * (depth_f - 0.5) - 0.5).ceil() as i64;
        let last = (self.end * (depth_f + 0.5) + 0.5).floor() as i64;
        first.max(0)..=last.min(depth)
    }

    /// Whether the centre of the cell `index` to the side at `depth` is in the gap.
    #[inline]
    pub fn shows_centre(&self, depth: i64, index: i64) -> bool {
        index as f64 >= self.start * depth as f64 && index as f64 <= self.end * depth as f64
    }
}

/// What a block did to a gap.
enum Effect {
    /// The block ends before the gap starts: done with the block.
    Before,
    /// Nothing is left of the gap. The block may reach into the next one.
    Closed,
    /// The block reaches past the gap: on to the next one.
    Beyond,
    /// The block is in the middle: here's the part of the gap before it.
    Split(Range),
    /// The gap starts later: done with the block.
    Trimmed,
}

/// The gaps that are still open in an octant, in order.
pub struct Sieve<'a> {
    octant: &'a Octant,
    centre: Point,
    pub gaps: Vec<Range>,
    /// Blocks found since the last `close_gaps`.
    blocks: Vec<Range>,
}

impl<'a> Sieve<'a> {
    pub fn new(octant: &'a Octant, centre: Point) -> Self {
        Sieve { octant, centre, gaps: vec![Range { start: 0.0, end: 1.0 }], blocks: Vec::new() }
    }

    /// Note the angles that obstacle lines block, to be closed by `close_gaps`.
    pub fn block(&mut self, lines: &[Segment]) {
        for line in lines {
            let length = line.length();
            if length < ON_CENTRE {
                continue;
            }
            let a = self.octant.slope(self.off_centre(line.a, line.b, length), self.centre);
            let b = self.octant.slope(self.off_centre(line.b, line.a, length), self.centre);
            if !a.is_nan() && !b.is_nan() {
                self.blocks.push(Range { start: a.min(b) - ANGLE_TOLERANCE, end: a.max(b) + ANGLE_TOLERANCE });
            }
        }
    }

    /// A corner exactly on the centre has no angle (common with drawings on a round grid),
    /// so move it a hair along its line.
    fn off_centre(&self, corner: Point, other: Point, length: f64) -> Point {
        let on_centre = (corner.x - self.centre.x).abs() < ON_CENTRE && (corner.y - self.centre.y).abs() < ON_CENTRE;
        if !on_centre {
            return corner;
        }
        Point::new(
            corner.x + (other.x - corner.x) / length * 1e-6,
            corner.y + (other.y - corner.y) / length * 1e-6,
        )
    }

    /// Take the blocked angles out of the gaps. depthmapX collectgarbage().
    pub fn close_gaps(&mut self) {
        self.blocks.sort_by(by_start_then_widest);
        self.blocks.dedup_by(|a, b| (a.start - b.start).abs() < SAME_ANGLE && (a.end - b.end).abs() < SAME_ANGLE);
        let (mut gap, mut block) = (0, 0);
        while gap < self.gaps.len() && block < self.blocks.len() {
            match cut(&mut self.gaps[gap], &self.blocks[block]) {
                Effect::Before | Effect::Trimmed => block += 1,
                Effect::Beyond => gap += 1,
                Effect::Closed => {
                    self.gaps.remove(gap);
                }
                Effect::Split(earlier) => {
                    self.gaps.insert(gap, earlier);
                    gap += 1;
                    block += 1;
                }
            }
        }
        self.blocks.clear();
    }
}

fn by_start_then_widest(a: &Range, b: &Range) -> Ordering {
    if (a.start - b.start).abs() < SAME_ANGLE {
        b.end.partial_cmp(&a.end).unwrap_or(Ordering::Equal)
    } else {
        a.start.partial_cmp(&b.start).unwrap_or(Ordering::Equal)
    }
}

/// Take one block out of one gap.
fn cut(gap: &mut Range, block: &Range) -> Effect {
    if block.end < gap.start {
        return Effect::Before;
    }
    let in_the_middle = block.start > gap.start && block.end < gap.end;
    if block.start <= gap.start {
        gap.start = gap.start.max(block.end);
    }
    if block.end >= gap.end {
        gap.end = gap.end.min(block.start);
    }
    if gap.end <= gap.start + ANGLE_TOLERANCE {
        Effect::Closed
    } else if block.end > gap.end {
        Effect::Beyond
    } else if in_the_middle {
        let earlier = Range { start: gap.start, end: block.start };
        gap.start = block.end;
        Effect::Split(earlier)
    } else {
        Effect::Trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CENTRE: Point = Point::new(10.0, 10.0);

    fn gaps_after(blocks: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let mut sieve = Sieve::new(&Octant::ALL[1], CENTRE);
        sieve.blocks = blocks.iter().map(|&(start, end)| Range { start, end }).collect();
        sieve.close_gaps();
        sieve.gaps.iter().map(|g| (g.start, g.end)).collect()
    }

    #[test]
    fn slopes_run_from_straight_ahead_to_the_diagonal() {
        let source = Cell { row: 10, col: 10 };
        for octant in &Octant::ALL {
            for (index, slope) in [(0, 0.0), (1, 0.2), (5, 1.0)] {
                let cell = octant.cell(source, 5, index);
                let p = Point::new(cell.col as f64, cell.row as f64);
                assert_eq!(octant.slope(p, CENTRE), slope, "{octant:?}, {index} to the side");
            }
        }
    }

    #[test]
    fn every_surrounding_cell_has_one_owner() {
        let source = Cell { row: 0, col: 0 };
        for depth in 1..4 {
            let mut owned = Vec::new();
            for octant in &Octant::ALL {
                for index in (0..=depth).filter(|&i| octant.owns(depth, i)) {
                    let cell = octant.cell(source, depth, index);
                    owned.push((cell.row, cell.col));
                }
            }
            let found = owned.len();
            owned.sort_unstable();
            owned.dedup();
            assert_eq!((found, owned.len()), (8 * depth as usize, 8 * depth as usize), "ring {depth}");
        }
    }

    #[test]
    fn blocks_trim_split_and_close_gaps() {
        assert_eq!(gaps_after(&[]), [(0.0, 1.0)]);
        assert_eq!(gaps_after(&[(-0.1, 0.3)]), [(0.3, 1.0)]);
        assert_eq!(gaps_after(&[(0.7, 1.2)]), [(0.0, 0.7)]);
        assert_eq!(gaps_after(&[(0.4, 0.6)]), [(0.0, 0.4), (0.6, 1.0)]);
        assert_eq!(gaps_after(&[(0.6, 0.8), (0.2, 0.4)]), [(0.0, 0.2), (0.4, 0.6), (0.8, 1.0)]);
        assert_eq!(gaps_after(&[(0.2, 0.5), (0.4, 0.7)]), [(0.0, 0.2), (0.7, 1.0)], "overlapping");
        assert!(gaps_after(&[(-0.1, 1.1)]).is_empty());
        assert!(gaps_after(&[(-0.1, 0.5), (0.5, 1.1)]).is_empty(), "closed by two");
    }

    #[test]
    fn a_corner_on_the_centre_still_blocks() {
        let mut sieve = Sieve::new(&Octant::ALL[1], CENTRE);
        sieve.block(&[Segment::new(CENTRE, Point::new(12.0, 11.0))]);
        assert_eq!(sieve.blocks.len(), 1);
        assert!((sieve.blocks[0].start - 0.5).abs() < 1e-6);
    }
}
