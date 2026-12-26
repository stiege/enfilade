//! SparkSieve visibility graph construction — port of depthmapX's sparkSieve2.
//!
//! Per source cell, 8 octants expand outward depth-by-depth maintaining angular
//! gaps in tan-space [0,1]. Only cells within gaps are visited. Obstacle lines
//! narrow gaps. When gaps close, the octant terminates. Work ∝ visible cells,
//! not search area.
//!
//! Derived from depthmapX (GPL-3.0-or-later), rewritten in Rust and modified by
//! Alex Hodge, 2026:
//!   salalib/sparksieve2.cpp  (sparkSieve2 class)
//!   salalib/pointdata.cpp    (sparkPixel2, sieve2)
//! Copyright (C) 2000-2010 University College London, Alasdair Turner
//! Copyright (C) 2011-2026 Tasos Varoudis
//! See NOTICE.md.

use crate::geometry::{self, CellLines};
use crate::compressed_csr::{self, CompressedCsr, GraphData};
use rayon::prelude::*;
use std::io::{BufWriter, Write};

#[cfg(target_os = "macos")]
fn rss_mb() -> f64 {
    let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
    let n = unsafe {
        libc::proc_pidinfo(
            std::process::id() as libc::c_int,
            libc::PROC_PIDTASKINFO,
            0,
            &mut info as *mut _ as *mut libc::c_void,
            size,
        )
    };
    assert_eq!(n, size, "proc_pidinfo(PROC_PIDTASKINFO) failed");
    info.pti_resident_size as f64 / 1e6
}

#[cfg(not(target_os = "macos"))]
fn rss_mb() -> f64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map(|pages| pages as f64 * 4096.0 / 1e6)
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// Core data structures
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Gap {
    start: f64,
    end: f64,
}

#[derive(Clone, Debug)]
struct Block {
    start: f64,
    end: f64,
}

impl Block {
    fn new(a: f64, b: f64) -> Self {
        if a < b {
            Block { start: a - 1e-10, end: b + 1e-10 }
        } else {
            Block { start: b - 1e-10, end: a + 1e-10 }
        }
    }
}

/// Per-octant angular sieve maintaining gaps in [0,1] tan-space.
struct OctantSieve {
    gaps: Vec<Gap>,
    blocks: Vec<Block>,
}

impl OctantSieve {
    fn new() -> Self {
        OctantSieve {
            gaps: vec![Gap { start: 0.0, end: 1.0 }],
            blocks: Vec::new(),
        }
    }

    fn has_gaps(&self) -> bool {
        !self.gaps.is_empty()
    }

    /// Accumulate obstacle line angular blocks for the current depth ring.
    /// Lines are in world coordinates [x0,y0,x1,y1,...] packed flat.
    fn block_lines(&mut self, lines: &[f64], cx: f64, cy: f64, q: u8) {
        let mut i = 0;
        while i + 3 < lines.len() {
            let (mut x0, mut y0, mut x1, mut y1) = (lines[i], lines[i + 1], lines[i + 2], lines[i + 3]);
            i += 4;
            // An obstacle vertex exactly on the cell centre (common with CAD
            // coordinates on a round grid) makes tanify 0/0 = NaN. Nudge that
            // endpoint a hair along the segment; drop degenerate segments.
            let eps = 1e-9;
            let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
            if len < eps {
                continue;
            }
            if (x0 - cx).abs() < eps && (y0 - cy).abs() < eps {
                x0 += (x1 - x0) / len * 1e-6;
                y0 += (y1 - y0) / len * 1e-6;
            }
            if (x1 - cx).abs() < eps && (y1 - cy).abs() < eps {
                x1 += (x0 - x1) / len * 1e-6;
                y1 += (y0 - y1) / len * 1e-6;
            }
            let a = tanify(x0, y0, cx, cy, q);
            let b = tanify(x1, y1, cx, cy, q);
            if a.is_nan() || b.is_nan() {
                continue;
            }
            self.blocks.push(Block::new(a, b));
        }
    }

    /// Sort + dedup blocks, then merge them into gaps (shrink/split/remove).
    /// Matches depthmapX sparkSieve2::collectgarbage() exactly.
    fn collect_garbage(&mut self) {
        // Sort blocks by (start, -end) — same as depthmapX operator<
        self.blocks.sort_by(|a, b| {
            if (a.start - b.start).abs() < 1e-15 {
                // equal start → wider block first (larger end is "less")
                b.end.partial_cmp(&a.end).unwrap_or(std::cmp::Ordering::Equal)
            } else {
                a.start.partial_cmp(&b.start).unwrap_or(std::cmp::Ordering::Equal)
            }
        });
        // Dedup exact matches
        self.blocks.dedup_by(|a, b| {
            (a.start - b.start).abs() < 1e-15 && (a.end - b.end).abs() < 1e-15
        });

        let mut gap_idx = 0;
        let mut block_idx = 0;

        while block_idx < self.blocks.len() && gap_idx < self.gaps.len() {
            let block = &self.blocks[block_idx];

            if block.end < self.gaps[gap_idx].start {
                block_idx += 1;
                continue;
            }

            let mut create = true;

            if block.start <= self.gaps[gap_idx].start {
                create = false;
                if block.end > self.gaps[gap_idx].start {
                    self.gaps[gap_idx].start = block.end;
                }
            }

            if block.end >= self.gaps[gap_idx].end {
                create = false;
                if block.start < self.gaps[gap_idx].end {
                    self.gaps[gap_idx].end = block.start;
                }
            }

            if self.gaps[gap_idx].end <= self.gaps[gap_idx].start + 1e-10 {
                self.gaps.remove(gap_idx);
                continue; // stay with this block
            } else if block.end > self.gaps[gap_idx].end {
                gap_idx += 1;
                continue; // stay with this block
            } else if create {
                // Split: insert new gap before current, adjust current
                let new_gap = Gap {
                    start: self.gaps[gap_idx].start,
                    end: block.start,
                };
                self.gaps[gap_idx].start = block.end;
                self.gaps.insert(gap_idx, new_gap);
                gap_idx += 1; // skip past the newly inserted gap
            }

            block_idx += 1;
        }

        self.blocks.clear();
    }
}

// ---------------------------------------------------------------------------
// Octant coordinate transforms — exact port of depthmapX sparkSieve2::tanify
// ---------------------------------------------------------------------------
//
// Quadrant layout (depthmapX convention):
//        \ 6 | 7 /
//        0 \ | / 1
//        - -   - -
//        2 / | \ 3
//        / 4 | 5 \
//
// Returns minor/major axis ratio in [0,1] for points in the correct octant.
// For points outside the octant the value may be outside [0,1] — that's fine,
// the Block::new min/max clamp handles it.

#[inline]
fn tanify(px: f64, py: f64, cx: f64, cy: f64, q: u8) -> f64 {
    match q {
        0 => (py - cy) / (cx - px),
        1 => (py - cy) / (px - cx),
        2 => (cy - py) / (cx - px),
        3 => (cy - py) / (px - cx),
        4 => (cx - px) / (cy - py),
        5 => (px - cx) / (cy - py),
        6 => (cx - px) / (py - cy),
        7 => (px - cx) / (py - cy),
        _ => -1.0,
    }
}

// ---------------------------------------------------------------------------
// Cell-to-node lookup
// ---------------------------------------------------------------------------

/// Build a 2-D grid → node index lookup.
/// Returns a flat array of size nrows×ncols where each entry is either the
/// node index for that cell or -1 if the cell is empty.
pub fn build_cell_to_node(
    coords: &ndarray::ArrayView2<f64>,
    grid_origin_x: f64,
    grid_origin_y: f64,
    spacing: f64,
    nrows: usize,
    ncols: usize,
    n: usize,
) -> Vec<i32> {
    let half = spacing / 2.0;
    let mut cell_to_node = vec![-1i32; nrows * ncols];
    for i in 0..n {
        let x = coords[(i, 0)];
        let y = coords[(i, 1)];
        let col = ((x - grid_origin_x + half) / spacing).floor() as i64;
        let row = ((y - grid_origin_y + half) / spacing).floor() as i64;
        if row >= 0 && row < nrows as i64 && col >= 0 && col < ncols as i64 {
            cell_to_node[row as usize * ncols + col as usize] = i as i32;
        }
    }
    cell_to_node
}

// ---------------------------------------------------------------------------
// testblock — check if visibility line is blocked by any line segment
// ---------------------------------------------------------------------------

/// Check if the line from centre to point is blocked by any of the given
/// obstacle line segments. Matches depthmapX sparkSieve2::testblock().
#[inline]
fn testblock(
    cx: f64, cy: f64,
    px: f64, py: f64,
    lines: &[f64],
    tolerance: f64,
    max_dist: f64,
) -> bool {
    // Distance check (max_dist < 0 means infinite)
    if max_dist >= 0.0 {
        let dx = px - cx;
        let dy = py - cy;
        if dx * dx + dy * dy > max_dist * max_dist {
            return true;
        }
    }

    let mut i = 0;
    while i + 3 < lines.len() {
        let (lx0, ly0, lx1, ly1) = (lines[i], lines[i + 1], lines[i + 2], lines[i + 3]);
        if geometry::intersect_region_pub(cx, cy, px, py, lx0, ly0, lx1, ly1, tolerance)
            && geometry::intersect_segments(cx, cy, px, py, lx0, ly0, lx1, ly1, tolerance)
        {
            return true;
        }
        i += 4;
    }
    false
}

// ---------------------------------------------------------------------------
// Viewport cropping — port of depthmapX regionate() + per-octant crop
// ---------------------------------------------------------------------------

/// Crop lines to a viewport region, keeping only the segments that overlap.
/// Lines are [x0,y0,x1,y1,...] packed flat.
/// Writes into a caller-owned buffer (cleared first): SparkSieve calls this for every
/// visited cell, and reusing one buffer per source node avoids an allocation and its
/// regrowth per cell.
fn crop_lines_to_viewport_into(
    lines: &[f64],
    vp_min_x: f64, vp_min_y: f64,
    vp_max_x: f64, vp_max_y: f64,
    result: &mut Vec<f64>,
) {
    result.clear();
    let mut i = 0;
    while i + 3 < lines.len() {
        let (x0, y0, x1, y1) = (lines[i], lines[i + 1], lines[i + 2], lines[i + 3]);
        // Cohen-Sutherland style crop
        if let Some((cx0, cy0, cx1, cy1)) = clip_line_to_rect(
            x0, y0, x1, y1, vp_min_x, vp_min_y, vp_max_x, vp_max_y,
        ) {
            result.extend_from_slice(&[cx0, cy0, cx1, cy1]);
        }
        i += 4;
    }
}

/// Cohen-Sutherland line clipping to rectangle.
fn clip_line_to_rect(
    mut x0: f64, mut y0: f64, mut x1: f64, mut y1: f64,
    xmin: f64, ymin: f64, xmax: f64, ymax: f64,
) -> Option<(f64, f64, f64, f64)> {
    const INSIDE: u8 = 0;
    const LEFT: u8 = 1;
    const RIGHT: u8 = 2;
    const BOTTOM: u8 = 4;
    const TOP: u8 = 8;

    let outcode = |x: f64, y: f64| -> u8 {
        let mut code = INSIDE;
        if x < xmin { code |= LEFT; }
        else if x > xmax { code |= RIGHT; }
        if y < ymin { code |= BOTTOM; }
        else if y > ymax { code |= TOP; }
        code
    };

    let mut code0 = outcode(x0, y0);
    let mut code1 = outcode(x1, y1);

    loop {
        if (code0 | code1) == 0 {
            return Some((x0, y0, x1, y1));
        }
        if (code0 & code1) != 0 {
            return None;
        }
        let code_out = if code0 != 0 { code0 } else { code1 };
        let (mut x, mut y) = (0.0, 0.0);
        let dx = x1 - x0;
        let dy = y1 - y0;
        if code_out & TOP != 0 {
            x = x0 + dx * (ymax - y0) / dy;
            y = ymax;
        } else if code_out & BOTTOM != 0 {
            x = x0 + dx * (ymin - y0) / dy;
            y = ymin;
        } else if code_out & RIGHT != 0 {
            y = y0 + dy * (xmax - x0) / dx;
            x = xmax;
        } else if code_out & LEFT != 0 {
            y = y0 + dy * (xmin - x0) / dx;
            x = xmin;
        }
        if code_out == code0 {
            x0 = x;
            y0 = y;
            code0 = outcode(x0, y0);
        } else {
            x1 = x;
            y1 = y;
            code1 = outcode(x1, y1);
        }
    }
}

// ---------------------------------------------------------------------------
// Per-source-node sieve — port of depthmapX sieve2() + sparkPixel2()
// ---------------------------------------------------------------------------

/// Find all visible neighbors of a source node using the sparkSieve algorithm.
///
/// For each of 8 octants, expands outward depth-by-depth, maintaining angular
/// gaps. Only cells within gaps are visited. Returns sorted neighbor node indices.
fn sparksieve_neighbors(
    source_idx: usize,
    source_row: i32,
    source_col: i32,
    coords: &ndarray::ArrayView2<f64>,
    cell_lines: &CellLines,
    cell_to_node: &[i32],
    grid_origin_x: f64,
    grid_origin_y: f64,
    spacing: f64,
    nrows: usize,
    ncols: usize,
    max_depth: i32,
    tolerance: f64,
    max_dist: f64,
) -> Vec<i32> {
    let cx = coords[(source_idx, 0)];
    let cy = coords[(source_idx, 1)];
    let half = spacing / 2.0;
    let border = spacing * 1e-10;

    let mut neighbors = Vec::new();

    // Every neighbour lies within max_depth cells of the source on each axis, so with a
    // bounded radius mark them in a (2D+1)^2 bitmap and read it back in row-major cell
    // order at the end: deduplicated for free, and sorted whenever node ids increase with
    // cell index (true for grids built row by row; checked below). This replaces a
    // sort_unstable + dedup of ~800 ids per node.
    let use_window = max_depth > 0 && (2 * max_depth + 1) <= 1024;
    let side = if use_window { (2 * max_depth + 1) as usize } else { 0 };
    let mut window: Vec<u64> = vec![0u64; (side * side + 63) / 64];
    // Cropped lines of the cell being visited; reused for every cell of this source node.
    let mut cropped_lines: Vec<f64> = Vec::with_capacity(64);

    for q in 0u8..8 {
        let mut sieve = OctantSieve::new();

        // Depth-0: block source cell's own lines cropped to octant half-viewport
        // Port of depthmapX sparkPixel2 viewport0 logic
        let cell_min_x = cx - half;
        let cell_min_y = cy - half;
        let cell_max_x = cx + half;
        let cell_max_y = cy + half;

        let (vp_min_x, vp_min_y, vp_max_x, vp_max_y) = match q {
            0 => (cell_min_x, cy - border, cx, cell_max_y),
            1 => (cx, cy - border, cell_max_x, cell_max_y),
            2 => (cell_min_x, cell_min_y, cx, cy + border),
            3 => (cx, cell_min_y, cell_max_x, cy + border),
            4 => (cell_min_x, cell_min_y, cx + border, cy),
            5 => (cx - border, cell_min_y, cell_max_x, cy),
            6 => (cell_min_x, cy, cx + border, cell_max_y),
            7 => (cx - border, cy, cell_max_x, cell_max_y),
            _ => unreachable!(),
        };

        // Get lines in source cell and crop to viewport
        let src_lines = cell_lines.lines_in_cell(source_row as usize, source_col as usize);
        crop_lines_to_viewport_into(src_lines, vp_min_x, vp_min_y, vp_max_x, vp_max_y, &mut cropped_lines);
        if !cropped_lines.is_empty() {
            sieve.block_lines(&cropped_lines, cx, cy, q);
            sieve.collect_garbage();
        }

        // Expand outward depth-by-depth
        let mut depth = 1i32;
        while sieve.has_gaps() && (max_depth <= 0 || depth <= max_depth) {
            let mut has_cells = false;
            let mut firstind = 0i32;

            // Iterate gaps (snapshot indices since we don't modify gaps in this loop)
            let gap_count = sieve.gaps.len();
            for gi in 0..gap_count {
                let gap_start = sieve.gaps[gi].start;
                let gap_end = sieve.gaps[gi].end;

                let ind_lo = (gap_start * (depth as f64 - 0.5) - 0.5).ceil() as i32;
                let ind_hi = (gap_end * (depth as f64 + 0.5) + 0.5).floor() as i32;

                for ind in ind_lo..=ind_hi {
                    if ind < firstind {
                        continue;
                    }
                    if ind > depth {
                        break;
                    }
                    firstind = ind;

                    // Map (ind, depth, q) → (row, col) using depthmapX sign conventions
                    let x = if q >= 4 { ind } else { depth };
                    let y = if q >= 4 { depth } else { ind };

                    let here_col = if q % 2 == 1 {
                        source_col + x
                    } else {
                        source_col - x
                    };
                    let here_row = if q <= 1 || q >= 6 {
                        source_row + y
                    } else {
                        source_row - y
                    };

                    // Bounds check
                    if here_row < 0 || here_row >= nrows as i32
                        || here_col < 0 || here_col >= ncols as i32
                    {
                        continue;
                    }

                    has_cells = true;

                    let here_cell_idx = here_row as usize * ncols + here_col as usize;
                    let raw_lines = cell_lines.lines_in_cell(here_row as usize, here_col as usize);

                    // Crop lines to cell bounding box (matches depthmapX blockLines→crop).
                    // Without this, full building edges create overly wide angular
                    // blocks in the sieve, prematurely closing gaps.
                    let here_cell_cx = grid_origin_x + here_col as f64 * spacing;
                    let here_cell_cy = grid_origin_y + here_row as f64 * spacing;
                    crop_lines_to_viewport_into(
                        raw_lines,
                        here_cell_cx - half - border,
                        here_cell_cy - half - border,
                        here_cell_cx + half + border,
                        here_cell_cy + half + border,
                        &mut cropped_lines,
                    );

                    // Centre-gap check: is this cell within the angular gap at this depth?
                    let centregap = (ind as f64) >= (gap_start * depth as f64)
                        && (ind as f64) <= (gap_end * depth as f64);

                    let node_idx = cell_to_node[here_cell_idx];

                    if centregap && node_idx >= 0 {
                        // Dedup: axis (ind=0) only for q∈{0,1,5,6}; diagonal (ind=depth) only for q<4
                        let axis_ok = ind != 0 || q == 0 || q == 1 || q == 5 || q == 6;
                        let diag_ok = ind != depth || q < 4;

                        if axis_ok && diag_ok {
                            // Testblock: check if visibility line is blocked
                            let here_x = coords[(node_idx as usize, 0)];
                            let here_y = coords[(node_idx as usize, 1)];
                            if !testblock(cx, cy, here_x, here_y, &cropped_lines, tolerance, max_dist) {
                                if use_window {
                                    let wr = (here_row - source_row + max_depth) as usize;
                                    let wc = (here_col - source_col + max_depth) as usize;
                                    let bit = wr * side + wc;
                                    window[bit >> 6] |= 1u64 << (bit & 63);
                                } else {
                                    neighbors.push(node_idx);
                                }
                            }
                        }
                    }

                    // Block ALL visited cells' lines (regardless of centregap or fill)
                    if !cropped_lines.is_empty() {
                        sieve.block_lines(&cropped_lines, cx, cy, q);
                    }
                }
            }

            sieve.collect_garbage();

            if !has_cells {
                break;
            }

            depth += 1;
        }
    }

    if use_window {
        for (w, &word) in window.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let bit = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let row = source_row + (bit / side) as i32 - max_depth;
                let col = source_col + (bit % side) as i32 - max_depth;
                neighbors.push(cell_to_node[row as usize * ncols + col as usize]);
            }
        }
        if !neighbors.is_sorted() {
            neighbors.sort_unstable();
        }
    } else {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    // Remove self if present
    let self_idx = source_idx as i32;
    neighbors.retain(|&x| x != self_idx);
    neighbors
}

// ---------------------------------------------------------------------------
// CSR builder — same streaming mmap pattern as visibility.rs
// ---------------------------------------------------------------------------

/// Build a compressed CSR visibility graph using the sparkSieve algorithm.
///
/// Matches depthmapX's spark sieve: per source cell, 8 octants expand outward
/// depth-by-depth maintaining angular gaps. No GridHash needed — octant
/// expansion IS the spatial index.
pub fn build_visibility_csr_sparksieve(
    coords: &ndarray::ArrayView2<f64>,
    cell_lines: &CellLines,
    cell_to_node: &[i32],
    grid_origin_x: f64,
    grid_origin_y: f64,
    spacing: f64,
    radius: f64,
    n: usize,
) -> CompressedCsr {
    let nrows = cell_lines.nrows;
    let ncols = cell_lines.ncols;
    let half = spacing / 2.0;

    // max_depth: how many grid steps can fit in the radius
    let max_depth = if radius < 0.0 {
        -1 // unlimited
    } else {
        (radius / spacing).ceil() as i32
    };
    let max_dist = if radius < 0.0 { -1.0 } else { radius };
    let tolerance = spacing * 1e-10;

    eprintln!("    [rust/sparksieve] Building visibility graph ({} nodes, max_depth={})...",
        n, max_depth);

    // Precompute source cell (row, col) for each node
    let node_cells: Vec<(i32, i32)> = (0..n).map(|i| {
        let x = coords[(i, 0)];
        let y = coords[(i, 1)];
        let col = ((x - grid_origin_x + half) / spacing).floor() as i32;
        let row = ((y - grid_origin_y + half) / spacing).floor() as i32;
        (row, col)
    }).collect();

    // Batch processing
    let est_deg = std::f64::consts::PI * (radius.abs() / spacing).powi(2).min(1e6) * 0.7;
    let est_bytes_per_node = (est_deg * 1.5) as usize + 64;
    let batch_size = (500_000_000 / est_bytes_per_node.max(1)).clamp(1000, 100_000);
    eprintln!("    [rust/sparksieve] est_deg={:.0}, batch_size={}", est_deg, batch_size);

    let mut byte_offsets = Vec::with_capacity(n + 1);
    let mut degrees = Vec::with_capacity(n);
    let mut n_edges = 0usize;
    let mut written = 0u64;
    byte_offsets.push(0u64);
    let t_start = std::time::Instant::now();

    // Union-Find
    let mut uf_parent: Vec<u32> = (0..n as u32).collect();
    let mut uf_rank = vec![0u8; n];

    #[inline]
    fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }

    #[inline]
    fn uf_union(parent: &mut [u32], rank: &mut [u8], a: u32, b: u32) {
        let ra = uf_find(parent, a);
        let rb = uf_find(parent, b);
        if ra != rb {
            match rank[ra as usize].cmp(&rank[rb as usize]) {
                std::cmp::Ordering::Less => parent[ra as usize] = rb,
                std::cmp::Ordering::Greater => parent[rb as usize] = ra,
                std::cmp::Ordering::Equal => {
                    parent[rb as usize] = ra;
                    rank[ra as usize] += 1;
                }
            }
        }
    }

    let tmp_file = tempfile::tempfile().expect("failed to create temp file for graph data");
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, tmp_file);

    for batch_start in (0..n).step_by(batch_size) {
        let batch_end = (batch_start + batch_size).min(n);

        let batch_chunks: Vec<(Vec<u8>, u32, Vec<i32>)> = (batch_start..batch_end)
            .into_par_iter()
            .map(|i| {
                let (row, col) = node_cells[i];
                let mut nbs = sparksieve_neighbors(
                    i, row, col, coords, cell_lines, cell_to_node,
                    grid_origin_x, grid_origin_y, spacing,
                    nrows, ncols, max_depth, tolerance, max_dist,
                );
                let (bytes, deg) = compressed_csr::encode_neighbor_list(&mut nbs);
                (bytes, deg, nbs)
            })
            .collect();

        for (idx, (bytes, deg, neighbours)) in batch_chunks.into_iter().enumerate() {
            let node = (batch_start + idx) as u32;
            for &nb in &neighbours {
                uf_union(&mut uf_parent, &mut uf_rank, node, nb as u32);
            }
            n_edges += deg as usize;
            degrees.push(deg);
            writer.write_all(&bytes).expect("failed to write graph data");
            written += bytes.len() as u64;
            byte_offsets.push(written);
        }

        let elapsed = t_start.elapsed().as_secs_f64();
        let rate = batch_end as f64 / elapsed;
        let eta = (n - batch_end) as f64 / rate;
        eprintln!(
            "    [rust/sparksieve] {}/{} ({:.0}%) {:.1}GB {:.0}MB RSS | {:.0} nodes/s, ETA {:.0}s",
            batch_end, n, batch_end as f64 / n as f64 * 100.0,
            written as f64 / 1e9, rss_mb(), rate, eta,
        );
    }

    // Flatten Union-Find
    let mut comp_id = vec![u32::MAX; n];
    let mut comp_sizes: Vec<usize> = Vec::new();
    let mut next_id = 0u32;
    for i in 0..n {
        let root = uf_find(&mut uf_parent, i as u32);
        if comp_id[root as usize] == u32::MAX {
            comp_id[root as usize] = next_id;
            comp_sizes.push(0);
            next_id += 1;
        }
        comp_id[i] = comp_id[root as usize];
        comp_sizes[comp_id[i] as usize] += 1;
    }
    eprintln!("    [rust/sparksieve] Found {} components (largest: {})",
        comp_sizes.len(), comp_sizes.iter().max().unwrap_or(&0));

    let tmp_file = writer.into_inner().expect("failed to flush graph data");
    let data = if written == 0 {
        GraphData::InMemory(Vec::new())
    } else {
        let mmap = unsafe { memmap2::Mmap::map(&tmp_file) }
            .expect("failed to mmap graph data");
        GraphData::Mapped(mmap)
    };

    let total_elapsed = t_start.elapsed().as_secs_f64();
    eprintln!(
        "    [rust/sparksieve] Done: {} nodes, {} edges, {:.1} GB in {:.1}s ({:.0} nodes/s)",
        n, n_edges / 2, written as f64 / 1e9, total_elapsed, n as f64 / total_elapsed,
    );

    CompressedCsr {
        byte_offsets,
        data,
        degrees,
        n_nodes: n,
        n_edges,
        comp_id,
        comp_sizes,
        inv_permutation: None,
        hilbert_time: 0.0,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_tanify_all_octants() {
        // Centre at (10,10). Test a point in each octant.
        let cx = 10.0;
        let cy = 10.0;

        // Q0: point to the left, slightly above → tan = (py-cy)/(cx-px) = 1/5 = 0.2
        let t0 = tanify(5.0, 11.0, cx, cy, 0);
        assert!((t0 - 0.2).abs() < 1e-10, "q0: got {}", t0);

        // Q1: point to the right, slightly above → tan = (py-cy)/(px-cx) = 1/5 = 0.2
        let t1 = tanify(15.0, 11.0, cx, cy, 1);
        assert!((t1 - 0.2).abs() < 1e-10, "q1: got {}", t1);

        // Q2: point to the left, slightly below → tan = (cy-py)/(cx-px) = 1/5 = 0.2
        let t2 = tanify(5.0, 9.0, cx, cy, 2);
        assert!((t2 - 0.2).abs() < 1e-10, "q2: got {}", t2);

        // Q3: point to the right, slightly below → tan = (cy-py)/(px-cx) = 1/5 = 0.2
        let t3 = tanify(15.0, 9.0, cx, cy, 3);
        assert!((t3 - 0.2).abs() < 1e-10, "q3: got {}", t3);

        // Q4: point below, slightly left → tan = (cx-px)/(cy-py) = 1/5 = 0.2
        let t4 = tanify(9.0, 5.0, cx, cy, 4);
        assert!((t4 - 0.2).abs() < 1e-10, "q4: got {}", t4);

        // Q5: point below, slightly right → tan = (px-cx)/(cy-py) = 1/5 = 0.2
        let t5 = tanify(11.0, 5.0, cx, cy, 5);
        assert!((t5 - 0.2).abs() < 1e-10, "q5: got {}", t5);

        // Q6: point above, slightly left → tan = (cx-px)/(py-cy) = 1/5 = 0.2
        let t6 = tanify(9.0, 15.0, cx, cy, 6);
        assert!((t6 - 0.2).abs() < 1e-10, "q6: got {}", t6);

        // Q7: point above, slightly right → tan = (px-cx)/(py-cy) = 1/5 = 0.2
        let t7 = tanify(11.0, 15.0, cx, cy, 7);
        assert!((t7 - 0.2).abs() < 1e-10, "q7: got {}", t7);
    }

    #[test]
    fn test_gap_block_narrow() {
        let mut sieve = OctantSieve::new();
        // Block covering [0.2, 0.4] should narrow the gap
        sieve.blocks.push(Block { start: 0.2, end: 0.4 });
        sieve.collect_garbage();
        assert_eq!(sieve.gaps.len(), 2);
        assert!((sieve.gaps[0].start - 0.0).abs() < 1e-10);
        assert!((sieve.gaps[0].end - 0.2).abs() < 1e-10);
        assert!((sieve.gaps[1].start - 0.4).abs() < 1e-10);
        assert!((sieve.gaps[1].end - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_gap_block_split() {
        let mut sieve = OctantSieve::new();
        // Block in the interior splits the single gap into two
        sieve.blocks.push(Block { start: 0.3, end: 0.7 });
        sieve.collect_garbage();
        assert_eq!(sieve.gaps.len(), 2);
    }

    #[test]
    fn test_gap_full_coverage() {
        let mut sieve = OctantSieve::new();
        // Block spanning entire range removes all gaps
        sieve.blocks.push(Block { start: -0.1, end: 1.1 });
        sieve.collect_garbage();
        assert!(sieve.gaps.is_empty());
    }

    #[test]
    fn test_collect_garbage_multi() {
        let mut sieve = OctantSieve::new();
        // Multiple blocks that together cover the entire range
        sieve.blocks.push(Block { start: -0.1, end: 0.3 });
        sieve.blocks.push(Block { start: 0.25, end: 0.6 });
        sieve.blocks.push(Block { start: 0.55, end: 1.1 });
        sieve.collect_garbage();
        assert!(sieve.gaps.is_empty(), "gaps should be empty after full coverage");
    }

    #[test]
    fn test_testblock_unblocked() {
        // No lines → not blocked
        assert!(!testblock(0.0, 0.0, 10.0, 10.0, &[], 1e-10, -1.0));
    }

    #[test]
    fn test_testblock_blocked() {
        // Line crossing the visibility line
        let lines = [5.0, 0.0, 5.0, 20.0]; // vertical line at x=5
        assert!(testblock(0.0, 10.0, 10.0, 10.0, &lines, 1e-10, -1.0));
    }

    #[test]
    fn test_dedup_axis_diagonal() {
        // Axis cells (ind=0) only for q∈{0,1,5,6}
        // Diagonal cells (ind=depth) only for q<4
        // These are tested implicitly via sparksieve_neighbors, but we verify
        // the logic conditions here.
        let axis_octants = [0u8, 1, 5, 6];
        let non_axis_octants = [2u8, 3, 4, 7];
        for &q in &axis_octants {
            assert!(0 != 0 || q == 0 || q == 1 || q == 5 || q == 6);
        }
        for &q in &non_axis_octants {
            assert!(!(0 != 0 || q == 0 || q == 1 || q == 5 || q == 6));
        }
        // Diagonal: ind==depth only for q<4
        for q in 0..4u8 {
            assert!(5 != 5 || q < 4);
        }
        for q in 4..8u8 {
            assert!(!(5 != 5 || q < 4));
        }
    }

    fn empty_cell_lines(nrows: usize, ncols: usize) -> CellLines {
        CellLines {
            offsets: vec![0u32; nrows * ncols + 1],
            coords: vec![],
            nrows,
            ncols,
        }
    }

    /// Helper: compute grid origin and dimensions from coordinates.
    fn grid_dims(coords: &Array2<f64>, spacing: f64) -> (f64, f64, usize, usize) {
        let n = coords.nrows();
        let mut min_x = f64::MAX;
        let mut min_y = f64::MAX;
        let mut max_x = f64::MIN;
        let mut max_y = f64::MIN;
        for i in 0..n {
            let x = coords[(i, 0)];
            let y = coords[(i, 1)];
            if x < min_x { min_x = x; }
            if y < min_y { min_y = y; }
            if x > max_x { max_x = x; }
            if y > max_y { max_y = y; }
        }
        let half = spacing / 2.0;
        let origin_x = min_x - half;
        let origin_y = min_y - half;
        // With this origin, cell col = floor((x - origin_x + half) / spacing)
        // = floor((x - min_x)/spacing + 1). So max col = floor((max_x-min_x)/spacing) + 1.
        let ncols = ((max_x - min_x) / spacing).round() as usize + 2;
        let nrows = ((max_y - min_y) / spacing).round() as usize + 2;
        (origin_x, origin_y, nrows, ncols)
    }

    #[test]
    fn test_open_field() {
        // 5×5 grid, spacing=10, no obstacles → full connectivity within radius
        let spacing = 10.0;
        let n = 25;
        let mut coords = Array2::<f64>::zeros((n, 2));
        for r in 0..5 {
            for c in 0..5 {
                let i = r * 5 + c;
                coords[(i, 0)] = c as f64 * spacing;
                coords[(i, 1)] = r as f64 * spacing;
            }
        }
        let (origin_x, origin_y, nrows, ncols) = grid_dims(&coords, spacing);
        let cl = empty_cell_lines(nrows, ncols);
        let cell_to_node = build_cell_to_node(&coords.view(), origin_x, origin_y, spacing, nrows, ncols, n);

        // Verify all nodes are in the cell_to_node lookup
        let found = cell_to_node.iter().filter(|&&v| v >= 0).count();
        assert_eq!(found, n, "expected {} nodes in cell_to_node, found {}", n, found);

        let csr = build_visibility_csr_sparksieve(
            &coords.view(), &cl, &cell_to_node,
            origin_x, origin_y, spacing, 100.0, n,
        );

        // Centre node (2,2) = index 12 should see all 24 other nodes
        assert_eq!(csr.degree(12), 24, "centre node degree={} expected 24", csr.degree(12));

        // Corner node (0,0) = index 0 should see all 24 other nodes too (radius=100 covers everything)
        assert_eq!(csr.degree(0), 24, "corner node degree={} expected 24", csr.degree(0));
    }

    #[test]
    fn test_wall_blocks() {
        // 3×3 grid with a vertical wall blocking the right column
        let spacing = 10.0;
        let n = 9;
        let mut coords = Array2::<f64>::zeros((n, 2));
        for r in 0..3 {
            for c in 0..3 {
                let i = r * 3 + c;
                coords[(i, 0)] = c as f64 * spacing;
                coords[(i, 1)] = r as f64 * spacing;
            }
        }
        let (origin_x, origin_y, nrows, ncols) = grid_dims(&coords, spacing);
        let half = spacing / 2.0;
        let n_cells = nrows * ncols;
        let mut per_cell_lines: Vec<Vec<f64>> = vec![Vec::new(); n_cells];

        // Wall at x=15 (between nodes at x=10 and x=20), full height.
        // This wall should block visibility from column 0 to column 2.
        // Rasterize: wall at x=15. Cell col for x=15: floor((15 - origin_x + half) / spacing)
        let wall_x = 15.0;
        let wall_col = ((wall_x - origin_x + half) / spacing).floor() as usize;

        // Wall segment spans all y
        let wall = [wall_x, -10.0, wall_x, 40.0];
        for r in 0..nrows {
            let idx = r * ncols + wall_col;
            if idx < n_cells {
                per_cell_lines[idx].extend_from_slice(&wall);
            }
        }

        // Build CellLines CSR
        let mut offsets = vec![0u32; n_cells + 1];
        let mut all_coords: Vec<f64> = Vec::new();
        for i in 0..n_cells {
            offsets[i + 1] = offsets[i] + per_cell_lines[i].len() as u32;
            all_coords.extend_from_slice(&per_cell_lines[i]);
        }

        let cl = CellLines { offsets, coords: all_coords, nrows, ncols };
        let cell_to_node = build_cell_to_node(&coords.view(), origin_x, origin_y, spacing, nrows, ncols, n);

        let csr = build_visibility_csr_sparksieve(
            &coords.view(), &cl, &cell_to_node,
            origin_x, origin_y, spacing, 100.0, n,
        );

        // Node 0 (x=0,y=0) should NOT see nodes in column 2 (x=20): nodes 2,5,8
        let n0: Vec<usize> = csr.neighbors(0).collect();
        assert!(!n0.contains(&2), "Node 0 should NOT see node 2 through wall, got {:?}", n0);
        assert!(!n0.contains(&5), "Node 0 should NOT see node 5 through wall");
        assert!(!n0.contains(&8), "Node 0 should NOT see node 8 through wall");

        // Node 0 should see nodes in same column and middle column
        assert!(n0.contains(&3), "Node 0 should see node 3 (same column, above)");
    }

    #[test]
    fn test_open_field_full_visibility() {
        // 3×3 open-field grid: every node should see all 8 others
        let spacing = 10.0;
        let n = 9;
        let mut coords = Array2::<f64>::zeros((n, 2));
        for r in 0..3 {
            for c in 0..3 {
                let i = r * 3 + c;
                coords[(i, 0)] = c as f64 * spacing;
                coords[(i, 1)] = r as f64 * spacing;
            }
        }
        let (origin_x, origin_y, nrows, ncols) = grid_dims(&coords, spacing);
        let cl = empty_cell_lines(nrows, ncols);
        let cell_to_node = build_cell_to_node(&coords.view(), origin_x, origin_y, spacing, nrows, ncols, n);

        let csr = build_visibility_csr_sparksieve(
            &coords.view(), &cl, &cell_to_node,
            origin_x, origin_y, spacing, 50.0, n,
        );

        for node in 0..n {
            let deg = csr.degree(node);
            assert_eq!(
                deg, 8,
                "Node {} should see all 8 others in open 3×3 grid, got degree={}",
                node, deg,
            );
        }
    }

    #[test]
    fn test_open_field_symmetry() {
        // 4×4 open-field grid: visibility graph must be symmetric
        let spacing = 10.0;
        let n = 16;
        let mut coords = Array2::<f64>::zeros((n, 2));
        for r in 0..4 {
            for c in 0..4 {
                let i = r * 4 + c;
                coords[(i, 0)] = c as f64 * spacing;
                coords[(i, 1)] = r as f64 * spacing;
            }
        }
        let (origin_x, origin_y, nrows, ncols) = grid_dims(&coords, spacing);
        let cl = empty_cell_lines(nrows, ncols);
        let cell_to_node = build_cell_to_node(&coords.view(), origin_x, origin_y, spacing, nrows, ncols, n);

        let csr = build_visibility_csr_sparksieve(
            &coords.view(), &cl, &cell_to_node,
            origin_x, origin_y, spacing, 100.0, n,
        );

        // Every edge (u, v) must have a corresponding (v, u)
        for u in 0..n {
            for v in csr.neighbors(u) {
                let v_neighbors: Vec<usize> = csr.neighbors(v).collect();
                assert!(
                    v_neighbors.contains(&u),
                    "Edge ({}, {}) exists but ({}, {}) doesn't — graph is asymmetric",
                    u, v, v, u,
                );
            }
        }
    }
}
