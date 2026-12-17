//! Canonical contour normalization.

use super::{orient2d, Contour, Orientation, Polygon, Vec2};

impl Contour {
    /// Returns the canonical counter-clockwise form of this contour.
    ///
    /// Normalization removes a repeated closing point, consecutive duplicate
    /// vertices and collinear interior vertices, reverses a clockwise ring,
    /// and rotates the ring so it starts at its lexicographically smallest
    /// vertex (smallest `x`, then `y`). It returns `None` when fewer than three
    /// vertices remain or the signed area is zero.
    #[must_use]
    pub fn normalized(&self) -> Option<Self> {
        normalized_points(&self.0, false).map(Self)
    }
}

impl Polygon {
    /// Returns the canonical form of the polygon: counter-clockwise outer
    /// contour, clockwise holes, each in [`Contour::normalized`] vertex form.
    ///
    /// Returns `None` when any contour collapses to zero area.
    #[must_use]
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
            if orient2d(previous, current, next) == Orientation::Collinear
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
