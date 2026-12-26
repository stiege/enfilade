//! Which points are inside a set of polygons, for laying out the grid.

use crate::geometry::{Point, Rect, Segment};
use ndarray::ArrayView2;
use rayon::prelude::*;

/// Most buckets along each side of the lookup grid.
const MAX_BUCKETS: usize = 2048;

/// Polygons as flat arrays. A polygon can have several rings: its outline and its holes.
/// Rings don't need to repeat their first vertex at the end.
pub struct Rings<'a> {
    coords: ArrayView2<'a, f64>,
    offsets: &'a [u32],
    polygon: &'a [u32],
}

impl<'a> Rings<'a> {
    /// `coords` holds every ring's vertices in turn, `offsets` where each ring starts (plus
    /// the end of the last), and `polygon` which polygon each ring belongs to.
    pub fn new(coords: ArrayView2<'a, f64>, offsets: &'a [u32], polygon: &'a [u32]) -> Result<Self, String> {
        if offsets.len() != polygon.len() + 1 {
            return Err(format!("{} rings need {} offsets, not {}", polygon.len(), polygon.len() + 1, offsets.len()));
        }
        if coords.ncols() != 2 || offsets[polygon.len()] as usize > coords.nrows() {
            return Err("ring offsets run past the (K, 2) array of vertices".into());
        }
        Ok(Rings { coords, offsets, polygon })
    }

    pub fn len(&self) -> usize {
        self.polygon.len()
    }

    pub fn vertices(&self, ring: usize) -> impl Iterator<Item = Point> + use<'_, 'a> {
        (self.offsets[ring] as usize..self.offsets[ring + 1] as usize).map(|i| self.vertex(i))
    }

    fn vertex(&self, i: usize) -> Point {
        Point::new(self.coords[[i, 0]], self.coords[[i, 1]])
    }

    /// The ring's sides in order, the last one closing it.
    pub fn sides(&self, ring: usize) -> impl Iterator<Item = Segment> + use<'_, 'a> {
        let (start, end) = (self.offsets[ring] as usize, self.offsets[ring + 1] as usize);
        (start..end).map(move |i| {
            let next = if i + 1 < end { i + 1 } else { start };
            Segment::new(self.vertex(i), self.vertex(next))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    Inside,
    Outside,
    OnEdge,
}

struct Polygon {
    rings: Vec<usize>,
    bounds: Rect,
}

/// Finds which polygons are near a point without trying them all.
pub struct PolygonIndex<'a> {
    rings: &'a Rings<'a>,
    polygons: Vec<Polygon>,
    extent: Rect,
    /// Buckets along each side of `extent`, and the size of one.
    side: usize,
    bucket: Point,
    /// Polygons whose bounds touch each bucket.
    buckets: Vec<Vec<u32>>,
}

impl<'a> PolygonIndex<'a> {
    pub fn new(rings: &'a Rings<'a>) -> Self {
        let polygons = group_rings(rings);
        let mut extent = Rect::EMPTY;
        for polygon in polygons.iter().filter(|p| !p.bounds.is_empty()) {
            extent.include(polygon.bounds.min);
            extent.include(polygon.bounds.max);
        }
        let side = ((polygons.len() as f64).sqrt().ceil() as usize).clamp(1, MAX_BUCKETS);
        let bucket = Point::new(
            ((extent.max.x - extent.min.x) / side as f64).max(1e-9),
            ((extent.max.y - extent.min.y) / side as f64).max(1e-9),
        );
        let mut index = PolygonIndex { rings, polygons, extent, side, bucket, buckets: vec![Vec::new(); side * side] };
        index.fill_buckets();
        index
    }

    fn fill_buckets(&mut self) {
        for (id, polygon) in self.polygons.iter().enumerate().filter(|(_, p)| !p.bounds.is_empty()) {
            let (first, last) = (self.bucket_at(polygon.bounds.min), self.bucket_at(polygon.bounds.max));
            for row in first.1..=last.1 {
                for col in first.0..=last.0 {
                    self.buckets[row * self.side + col].push(id as u32);
                }
            }
        }
    }

    /// (column, row) of the bucket holding a point within the extent.
    fn bucket_at(&self, p: Point) -> (usize, usize) {
        let along = |v: f64, start: f64, size: f64| (((v - start) / size) as usize).min(self.side - 1);
        (along(p.x, self.extent.min.x, self.bucket.x), along(p.y, self.extent.min.y, self.bucket.y))
    }

    /// Where a point is relative to all the polygons together. Being on the edge of any
    /// polygon, to within `tolerance`, counts as `OnEdge` even if another one contains it.
    pub fn place(&self, p: Point, tolerance: f64) -> Place {
        if !self.extent.contains(p, 0.0) {
            return Place::Outside;
        }
        let (col, row) = self.bucket_at(p);
        let mut place = Place::Outside;
        for &id in &self.buckets[row * self.side + col] {
            let polygon = &self.polygons[id as usize];
            if !polygon.bounds.contains(p, tolerance) {
                continue;
            }
            match self.place_in(polygon, p, tolerance) {
                Place::OnEdge => return Place::OnEdge,
                Place::Inside => place = Place::Inside,
                Place::Outside => {}
            }
        }
        place
    }

    fn place_in(&self, polygon: &Polygon, p: Point, tolerance: f64) -> Place {
        let mut inside = false;
        for &ring in &polygon.rings {
            for side in self.rings.sides(ring) {
                if is_on(p, &side, tolerance) {
                    return Place::OnEdge;
                }
                inside ^= is_left_of(p, &side);
            }
        }
        if inside { Place::Inside } else { Place::Outside }
    }

    /// For each point, whether it's inside a polygon; `on_edge` is the answer for points on an edge.
    pub fn contains_all(&self, points: ArrayView2<'_, f64>, on_edge: bool, tolerance: f64) -> Vec<bool> {
        (0..points.nrows())
            .into_par_iter()
            .map(|i| match self.place(Point::new(points[[i, 0]], points[[i, 1]]), tolerance) {
                Place::Inside => true,
                Place::Outside => false,
                Place::OnEdge => on_edge,
            })
            .collect()
    }
}

/// Collect each polygon's rings. Rings with fewer than three vertices enclose nothing and are left out.
fn group_rings(rings: &Rings<'_>) -> Vec<Polygon> {
    let count = rings.polygon.iter().max().map_or(0, |&last| last as usize + 1);
    let mut polygons: Vec<Polygon> =
        (0..count).map(|_| Polygon { rings: Vec::new(), bounds: Rect::EMPTY }).collect();
    for ring in 0..rings.len() {
        let polygon = &mut polygons[rings.polygon[ring] as usize];
        if rings.vertices(ring).count() >= 3 {
            polygon.rings.push(ring);
        }
        rings.vertices(ring).for_each(|p| polygon.bounds.include(p));
    }
    polygons
}

fn is_on(p: Point, side: &Segment, tolerance: f64) -> bool {
    let (a, b) = (side.a, side.b);
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let length_squared = dx * dx + dy * dy;
    let along = if length_squared > 0.0 {
        (((p.x - a.x) * dx + (p.y - a.y) * dy) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let nearest = Point::new(a.x + along * dx, a.y + along * dy);
    (p.x - nearest.x).abs() <= tolerance && (p.y - nearest.y).abs() <= tolerance
}

/// Whether a ray from `p` to the right crosses the side. An odd number of crossings means inside.
fn is_left_of(p: Point, side: &Segment) -> bool {
    let (a, b) = (side.a, side.b);
    (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    #[test]
    fn inside_outside_edge_and_hole() {
        let coords = arr2(&[
            [0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], // outline
            [4.0, 4.0], [6.0, 4.0], [6.0, 6.0], [4.0, 6.0], // hole
            [20.0, 0.0], [30.0, 0.0], [25.0, 10.0], // another polygon
        ]);
        let rings = Rings::new(coords.view(), &[0, 4, 8, 11], &[0, 0, 1]).unwrap();
        let index = PolygonIndex::new(&rings);
        for (x, y, place) in [
            (2.0, 2.0, Place::Inside),
            (5.0, 5.0, Place::Outside), // in the hole
            (0.0, 5.0, Place::OnEdge),
            (5.0, 10.0, Place::OnEdge),
            (4.0, 5.0, Place::OnEdge), // edge of the hole
            (15.0, 5.0, Place::Outside),
            (25.0, 5.0, Place::Inside),
            (21.0, 9.0, Place::Outside), // in the triangle's bounds only
            (-1.0, 5.0, Place::Outside),
        ] {
            assert_eq!(index.place(Point::new(x, y), 1e-9), place, "({x}, {y})");
        }
    }

    #[test]
    fn no_polygons_contain_nothing() {
        let coords = ndarray::Array2::zeros((0, 2));
        let rings = Rings::new(coords.view(), &[0], &[]).unwrap();
        assert_eq!(PolygonIndex::new(&rings).place(Point::new(0.0, 0.0), 1e-9), Place::Outside);
    }

    #[test]
    fn mismatched_arrays_are_refused() {
        let coords = ndarray::Array2::zeros((3, 2));
        assert!(Rings::new(coords.view(), &[0, 3], &[0, 1]).is_err());
        assert!(Rings::new(coords.view(), &[0, 4], &[0]).is_err());
    }
}
