//! Canonical contour normalization.

use super::{Contour, Orientation, Polygon, Vec2};

impl Contour {
    /// Returns the canonical counter-clockwise form of this contour.
    ///
    /// Normalization removes a repeated closing point, consecutive duplicate
    /// vertices and collinear interior vertices, reverses a clockwise ring,
    /// and rotates the ring so it starts at its lexicographically smallest
    /// vertex (smallest `x`, then `y`). It returns `None` when fewer than three
    /// vertices remain or the signed area is zero.
    pub fn normalized(&self) -> Option<Self> {
        normalized_points(&self.0, false).map(Self)
    }
}

impl Polygon {
    /// Returns the canonical form of the polygon: counter-clockwise outer
    /// contour, clockwise holes, each in [`Contour::normalized`] vertex form.
    ///
    /// Returns `None` when any contour collapses to zero area.
    pub fn normalized(&self) -> Option<Self> {
        let outer = self.outer.normalized()?;
        let holes = self
            .holes
            .iter()
            .map(|hole| normalized_points(&hole.0, true).map(Contour))
            .collect::<Option<Vec<_>>>()?;
        Some(Self { outer, holes })
    }
}

/// Removes duplicates and collinear interior vertices, then imposes the
/// requested winding and starting vertex. `clockwise` is false for CCW.
fn normalized_points(points: &[Vec2], clockwise: bool) -> Option<Vec<Vec2>> {
    let mut points = dedup(points);
    loop {
        let count = points.len();
        if count < 3 {
            break;
        }
        let mut kept = Vec::with_capacity(count);
        let mut removed = false;
        for i in 0..count {
            let previous = points[(i + count - 1) % count];
            let current = points[i];
            let next = points[(i + 1) % count];
            if Orientation::orient2d(previous, current, next) == Orientation::Collinear
                && between(previous, next, current)
            {
                removed = true;
                continue;
            }
            kept.push(current);
        }
        if !removed {
            break;
        }
        points = dedup(&kept);
    }

    if points.len() < 3 {
        return None;
    }

    let area2 = Contour(points.clone()).signed_area2();
    if area2 == 0 {
        return None;
    }
    if (area2 > 0) == clockwise {
        points.reverse();
    }

    let start = points
        .iter()
        .enumerate()
        .min_by_key(|(_, point)| (point.x, point.y))
        .map(|(index, _)| index)?;
    points.rotate_left(start);
    Some(points)
}

/// Collapses consecutive duplicates and a repeated closing vertex.
fn dedup(points: &[Vec2]) -> Vec<Vec2> {
    let mut out = Vec::with_capacity(points.len());
    for &point in points {
        if out.last() != Some(&point) {
            out.push(point);
        }
    }
    while out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Whether `point` lies in the closed bounding box of `a` and `b`.
///
/// Together with a collinearity test this means `point` lies on the segment
/// `a -- b`.
fn between(a: Vec2, b: Vec2, point: Vec2) -> bool {
    point.x >= a.x.min(b.x)
        && point.x <= a.x.max(b.x)
        && point.y >= a.y.min(b.y)
        && point.y <= a.y.max(b.y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Scalar;

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn normalization_produces_the_canonical_ring() {
        let messy = Contour(vec![
            v(0, 0),
            v(0, 2),
            v(0, 4),
            v(0, 4),
            v(2, 4),
            v(4, 4),
            v(4, 2),
            v(4, 0),
            v(2, 0),
            v(0, 0),
        ]);
        let normalized = messy.normalized().unwrap();
        assert_eq!(
            normalized,
            Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(0, 4)])
        );
        assert_eq!(normalized, normalized.normalized().unwrap());
        assert_eq!(normalized.signed_area2(), 32);
        assert_eq!(normalized.orientation(), Orientation::CounterClockwise);

        let clockwise = Contour(vec![v(0, 0), v(0, 4), v(4, 4), v(4, 0)]);
        assert_eq!(clockwise.normalized().unwrap(), normalized);

        assert_eq!(Contour(vec![v(0, 0), v(1, 0), v(2, 0)]).normalized(), None);
        assert_eq!(Contour(vec![v(0, 0), v(1, 0)]).normalized(), None);
        assert_eq!(Contour::default().normalized(), None);

        let outer = Contour(vec![v(4, 0), v(4, 4), v(0, 4), v(0, 0)]);
        let hole = Contour(vec![v(1, 1), v(3, 1), v(3, 3), v(1, 3)]);
        let polygon = Polygon::new(outer, vec![hole]);
        let normalized = polygon.normalized().unwrap();
        assert_eq!(
            normalized.outer,
            Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(0, 4)])
        );
        assert_eq!(
            normalized.holes[0],
            Contour(vec![v(1, 1), v(1, 3), v(3, 3), v(3, 1)])
        );
        assert_eq!(normalized.holes[0].orientation(), Orientation::Clockwise);

        let degenerate_hole = Polygon::new(
            normalized.outer.clone(),
            vec![Contour(vec![v(1, 1), v(2, 2)])],
        );
        assert_eq!(degenerate_hole.normalized(), None);
    }
}
