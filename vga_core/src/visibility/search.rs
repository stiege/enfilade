//! Finds what each cell sees, and builds the graph from it.

use super::obstacles::ObstacleLines;
use super::octant::{Octant, Sieve};
use crate::geometry::{Cell, CellGrid, Point, Rect, Segment};
use crate::graph::{encode, GraphBuilder, VisibilityGraph};
use crate::polygons::Rings;
use ndarray::ArrayView2;
use rayon::prelude::*;
use std::io;
use std::time::Instant;

/// Rounding allowance, as a share of the grid spacing.
const TOLERANCE: f64 = 1e-10;
/// Encoded neighbours to hold in memory before writing them out.
const BATCH_BYTES: usize = 500_000_000;
/// Widest search, in cells, that's worth marking on a bitmap.
const WIDEST_BITMAP: usize = 1024;

const NO_NODE: i32 = -1;

/// Everything about the place that doesn't change from cell to cell.
struct Field {
    nodes: Vec<Point>,
    grid: CellGrid,
    /// The node in each cell of the grid, or NO_NODE.
    node_in_cell: Vec<i32>,
    obstacles: ObstacleLines,
    /// How far a cell sees, in metres and in cells.
    radius: f64,
    max_depth: i64,
    tolerance: f64,
}

impl Field {
    fn new(points: ArrayView2<'_, f64>, obstacles: &Rings<'_>, grid: CellGrid, radius: f64) -> Self {
        let nodes: Vec<Point> = points.rows().into_iter().map(|p| Point::new(p[0], p[1])).collect();
        let mut node_in_cell = vec![NO_NODE; grid.len()];
        for (node, &p) in nodes.iter().enumerate() {
            if let Some(index) = grid.index(grid.cell_at(p)) {
                node_in_cell[index] = node as i32;
            }
        }
        Field {
            nodes,
            node_in_cell,
            obstacles: ObstacleLines::new(obstacles, &grid),
            radius,
            max_depth: (radius / grid.spacing).ceil() as i64,
            tolerance: grid.spacing * TOLERANCE,
            grid,
        }
    }

    /// Nodes that `node` sees, in ascending order.
    fn visible_from(&self, node: usize) -> Vec<i32> {
        let mut search = Search {
            field: self,
            source: self.grid.cell_at(self.nodes[node]),
            centre: self.nodes[node],
            seen: Seen::new(self.max_depth),
            lines: Vec::with_capacity(16),
        };
        for octant in &Octant::ALL {
            search.sweep(octant);
        }
        search.seen.into_nodes(self, search.source)
    }

    /// Nodes to search at a time, so that a batch fits in memory.
    fn batch_size(&self) -> usize {
        let cells_in_view = std::f64::consts::PI * (self.radius / self.grid.spacing).powi(2).min(1e6);
        let bytes_per_node = (cells_in_view * 0.7 * 1.5) as usize + 64;
        (BATCH_BYTES / bytes_per_node).clamp(1000, 100_000)
    }
}

/// The search from one cell.
struct Search<'a> {
    field: &'a Field,
    source: Cell,
    centre: Point,
    seen: Seen,
    /// Obstacle lines in the cell being visited, cut to its square. Kept to save allocating.
    lines: Vec<Segment>,
}

impl Search<'_> {
    fn sweep(&mut self, octant: &Octant) {
        let field = self.field;
        let mut sieve = Sieve::new(octant, self.centre);
        let half = field.grid.spacing / 2.0;
        if let Some(index) = field.grid.index(self.source) {
            self.cut_lines(index, &octant.part_of_cell(self.centre, half, field.tolerance));
            sieve.block(&self.lines);
            sieve.close_gaps();
        }
        let mut depth = 1;
        while !sieve.gaps.is_empty() && depth <= field.max_depth && self.visit_ring(octant, &mut sieve, depth) {
            sieve.close_gaps();
            depth += 1;
        }
    }

    /// Visit the cells at `depth` that show through the gaps. Returns whether any are on the grid.
    fn visit_ring(&mut self, octant: &Octant, sieve: &mut Sieve<'_>, depth: i64) -> bool {
        let mut any = false;
        let mut first = 0; // a cell that shows through two gaps is visited for both, but never an earlier one
        for g in 0..sieve.gaps.len() {
            let gap = sieve.gaps[g];
            let cells = gap.cells(depth);
            for index in first.max(*cells.start())..=*cells.end() {
                first = index;
                let cell = octant.cell(self.source, depth, index);
                if let Some(place) = self.field.grid.index(cell) {
                    any = true;
                    self.cut_lines(place, &self.field.grid.square(cell, self.field.tolerance));
                    if octant.owns(depth, index) && gap.shows_centre(depth, index) {
                        self.look_at(cell, place);
                    }
                    sieve.block(&self.lines);
                }
            }
        }
        any
    }

    /// Cut a cell's obstacle lines to `rect`. At full length they'd block far too much.
    fn cut_lines(&mut self, index: usize, rect: &Rect) {
        self.lines.clear();
        self.lines.extend(self.field.obstacles.in_cell(index).iter().filter_map(|line| line.clipped_to(rect)));
    }

    /// Mark the cell as seen, unless it's empty, too far or behind one of its own lines.
    /// depthmapX testblock().
    fn look_at(&mut self, cell: Cell, index: usize) {
        let node = self.field.node_in_cell[index];
        if node == NO_NODE {
            return;
        }
        let sightline = Segment::new(self.centre, self.field.nodes[node as usize]);
        let (dx, dy) = (sightline.b.x - sightline.a.x, sightline.b.y - sightline.a.y);
        let too_far = dx * dx + dy * dy > self.field.radius * self.field.radius;
        let tolerance = self.field.tolerance;
        let blocked = |line: &Segment| sightline.near(line, tolerance) && sightline.crosses(line, tolerance);
        if !too_far && !self.lines.iter().any(blocked) {
            self.seen.mark(self.source, cell, node);
        }
    }
}

/// The nodes seen so far. Marking them on a bitmap of the surrounding cells gives them back
/// in order without sorting, which is much faster, but takes too much memory for a wide search.
enum Seen {
    Bitmap { reach: i64, side: usize, bits: Vec<u64> },
    List(Vec<i32>),
}

impl Seen {
    fn new(reach: i64) -> Self {
        let side = 2 * reach as usize + 1;
        if side <= WIDEST_BITMAP {
            Seen::Bitmap { reach, side, bits: vec![0; (side * side).div_ceil(64)] }
        } else {
            Seen::List(Vec::new())
        }
    }

    #[inline]
    fn mark(&mut self, source: Cell, cell: Cell, node: i32) {
        match self {
            Seen::Bitmap { reach, side, bits } => {
                let row = (cell.row - source.row + *reach) as usize;
                let col = (cell.col - source.col + *reach) as usize;
                let bit = row * *side + col;
                bits[bit / 64] |= 1 << (bit % 64);
            }
            Seen::List(nodes) => nodes.push(node),
        }
    }

    fn into_nodes(self, field: &Field, source: Cell) -> Vec<i32> {
        let mut nodes = match self {
            Seen::Bitmap { reach, side, bits } => set_bits(&bits)
                .map(|bit| Cell {
                    row: source.row + (bit / side) as i64 - reach,
                    col: source.col + (bit % side) as i64 - reach,
                })
                .filter_map(|cell| field.grid.index(cell).map(|index| field.node_in_cell[index]))
                .collect(),
            Seen::List(nodes) => nodes,
        };
        // Already in order if the nodes are numbered row by row
        if !nodes.is_sorted() {
            nodes.sort_unstable();
        }
        nodes.dedup();
        nodes
    }
}

fn set_bits(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(i, &word)| {
        std::iter::successors(Some(word), |w| Some(w & w.wrapping_sub(1)))
            .take_while(|&w| w != 0)
            .map(move |w| i * 64 + w.trailing_zeros() as usize)
    })
}

/// Work out which points see each other, up to `radius` metres apart.
pub fn build_graph(
    points: ArrayView2<'_, f64>,
    obstacles: &Rings<'_>,
    grid: CellGrid,
    radius: f64,
) -> io::Result<VisibilityGraph> {
    let started = Instant::now();
    let field = Field::new(points, obstacles, grid, radius);
    let n = field.nodes.len();
    let mut builder = GraphBuilder::new(n)?;
    let batch = field.batch_size();
    for start in (0..n).step_by(batch) {
        let end = (start + batch).min(n);
        let found: Vec<(Vec<u8>, Vec<i32>)> = (start..end)
            .into_par_iter()
            .map(|node| {
                let neighbors = field.visible_from(node);
                (encode(&neighbors), neighbors)
            })
            .collect();
        for (encoded, neighbors) in &found {
            builder.push(encoded, neighbors)?;
        }
        eprintln!(
            "    [visibility] {end}/{n} cells, {:.1} GB, {:.0} s",
            builder.bytes_written() as f64 / 1e9,
            started.elapsed().as_secs_f64()
        );
    }
    builder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{arr2, Array2};

    /// Points on a 1 m grid from (0, 0), row by row.
    fn points(cols: usize, rows: usize) -> Array2<f64> {
        Array2::from_shape_fn((rows * cols, 2), |(i, axis)| if axis == 0 { i % cols } else { i / cols } as f64)
    }

    fn graph(cols: usize, rows: usize, wall: Option<[[f64; 2]; 4]>, radius: f64) -> VisibilityGraph {
        let coords = arr2(&wall.unwrap_or_default());
        let (offsets, polygon): (&[u32], &[u32]) = if wall.is_some() { (&[0, 4], &[0]) } else { (&[0], &[]) };
        let obstacles = Rings::new(coords.view(), offsets, polygon).unwrap();
        let grid = CellGrid { origin: Point::new(0.0, 0.0), spacing: 1.0, rows, cols };
        build_graph(points(cols, rows).view(), &obstacles, grid, radius).unwrap()
    }

    #[test]
    fn in_the_open_everything_within_the_radius_is_seen() {
        let (cols, rows, radius) = (12, 9, 4.0);
        let graph = graph(cols, rows, None, radius);
        let place = |i: usize| ((i % cols) as f64, (i / cols) as f64);
        for a in 0..cols * rows {
            let near = |&b: &usize| (place(a).0 - place(b).0).hypot(place(a).1 - place(b).1) <= radius;
            let expected: Vec<usize> = (0..cols * rows).filter(|&b| b != a).filter(near).collect();
            assert_eq!(graph.neighbors(a).collect::<Vec<_>>(), expected, "from {a}");
        }
    }

    #[test]
    fn a_wall_hides_what_is_behind_it() {
        // Between columns 4 and 5, from below the grid up to row 5
        let wall = [[4.4, -1.0], [4.6, -1.0], [4.6, 5.5], [4.4, 5.5]];
        let graph = graph(10, 10, Some(wall), 20.0);
        let sees = |a: (usize, usize), b: (usize, usize)| graph.neighbors(a.1 * 10 + a.0).any(|n| n == b.1 * 10 + b.0);
        assert!(!sees((3, 2), (6, 2)), "straight through the wall");
        assert!(sees((3, 8), (6, 8)), "over the top of it");
        assert!(sees((3, 2), (3, 9)), "along it");
        for a in 0..100 {
            assert!(graph.neighbors(a).all(|b| graph.neighbors(b).any(|c| c == a)), "sight goes both ways");
        }
    }

    #[test]
    fn a_wide_search_finds_the_same_without_the_bitmap() {
        let wall = Some([[4.4, -1.0], [4.6, -1.0], [4.6, 5.5], [4.4, 5.5]]);
        let (narrow, wide) = (graph(10, 10, wall, 500.0), graph(10, 10, wall, 600.0));
        assert!(matches!(Seen::new(500), Seen::Bitmap { .. }) && matches!(Seen::new(600), Seen::List(_)));
        assert_eq!(narrow.encoded(), wide.encoded());
    }

    #[test]
    fn set_bits_in_order() {
        assert_eq!(set_bits(&[0b1010, 0, 1 | 1 << 63]).collect::<Vec<_>>(), [1, 3, 128, 191]);
    }
}
