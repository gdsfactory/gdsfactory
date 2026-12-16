//! A single filled polygon. Islands inside a hole are separate polygons.
//! Keep the DBU runs contiguous, including the closing point of each contour.
//! An ordinary box has no hole table and no allocation for exact samples.

#[derive(Clone, PartialEq, Debug)]
pub struct Contours {
    xy: Vec<i32>,
    // Scalar offsets into xy, excluding the exterior at zero.
    holes: Vec<usize>,
    exact: Option<Vec<[f64; 2]>>,
}

/// Borrowed view of one closed contour in database units.
#[derive(Clone, Copy, Debug)]
pub struct Contour<'a> {
    pub xy: &'a [i32],
    pub exact: Option<&'a [[f64; 2]]>,
}

impl Contour<'_> {
    pub fn points(&self) -> &[[i32; 2]] {
        self.xy.as_chunks::<2>().0
    }

    pub fn coordinates(&self) -> impl Iterator<Item = [f64; 2]> + '_ {
        self.points()
            .iter()
            .enumerate()
            .map(|(i, p)| self.exact.map_or_else(|| p.map(f64::from), |v| v[i]))
    }

    /// Signed double area in grid units, including a possible implicit close.
    pub fn twice_area(&self) -> i128 {
        let pts = self.points();
        let mut sum = 0i128;
        for pair in pts.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            sum +=
                i128::from(i64::from(a[0]) * i64::from(b[1]) - i64::from(a[1]) * i64::from(b[0]));
        }
        if let (Some(first), Some(last)) = (pts.first(), pts.last()) {
            sum += i128::from(
                i64::from(last[0]) * i64::from(first[1]) - i64::from(last[1]) * i64::from(first[0]),
            );
        }
        sum
    }
}

impl From<Vec<i32>> for Contours {
    fn from(xy: Vec<i32>) -> Self {
        Self {
            xy,
            holes: Vec::new(),
            exact: None,
        }
    }
}

impl Contours {
    /// Construct one authored polygon in unrounded DBU. Validate all rings
    /// before exposing a geometry, so an invalid hole cannot leave a solid.
    pub fn checked(rings: Vec<Vec<[f64; 2]>>) -> Result<Self, String> {
        use geo::{
            orient::Direction, Area, BoundingRect, Contains, Intersects, Orient, Validation,
        };
        use rstar::{primitives::GeomWithData, RTree, AABB};
        let mut polygons = Vec::new();
        for (index, points) in rings.into_iter().enumerate() {
            if points.len() < 3
                || points.iter().flatten().any(|x| {
                    !x.is_finite()
                        || x.round() < f64::from(i32::MIN)
                        || x.round() > f64::from(i32::MAX)
                })
            {
                return Err(format!(
                    "invalid polygon contour {index}: need three finite vertices in range"
                ));
            }
            let shape = geo::Polygon::new(geo::LineString::from(points), vec![]);
            if shape.unsigned_area() == 0. || !shape.is_valid() {
                return Err(format!(
                    "invalid polygon contour {index}: degenerate or self-intersecting"
                ));
            }
            polygons.push(shape);
        }
        let mut polygons = polygons.into_iter();
        let shell = polygons.next().ok_or("missing polygon exterior")?;
        let mut holes: Vec<geo::Polygon<f64>> = Vec::new();
        // A plate can have tens of thousands of disjoint openings. Only
        // compare polygons with intersecting (including touching) envelopes.
        let mut index = RTree::<GeomWithData<rstar::primitives::Rectangle<[f64; 2]>, usize>>::new();
        for (i, hole) in polygons.enumerate() {
            let bounds = hole.bounding_rect().expect("validated ring");
            let envelope = AABB::from_corners(
                [bounds.min().x, bounds.min().y],
                [bounds.max().x, bounds.max().y],
            );
            let candidate = GeomWithData::new(rstar::primitives::Rectangle::from_aabb(envelope), i);
            let overlaps = index
                .locate_in_envelope_intersecting(envelope)
                .any(|other| holes[other.data].intersects(&hole));
            index.insert(candidate);
            if !shell.contains(&hole) || shell.exterior().intersects(hole.exterior()) || overlaps {
                return Err(format!("invalid polygon contour {}: holes must lie strictly inside the exterior and be disjoint",i+1));
            }
            holes.push(hole);
        }
        let shape = geo::Polygon::new(
            shell.into_inner().0,
            holes.into_iter().map(|h| h.into_inner().0).collect(),
        )
        .orient(Direction::Default);
        Ok(Self::from_overlay(shape, true))
    }

    pub fn hole_count(&self) -> usize {
        self.holes.len()
    }

    pub fn exterior(&self) -> Contour<'_> {
        self.contour(0)
    }

    pub fn contours(&self) -> impl ExactSizeIterator<Item = Contour<'_>> {
        (0..self.holes.len() + 1).map(|i| self.contour(i))
    }

    pub fn holes(&self) -> impl ExactSizeIterator<Item = Contour<'_>> {
        self.contours().skip(1)
    }

    /// Every physical edge, including the closing segment of each ring.
    pub fn real_edges(&self) -> impl Iterator<Item = ([i32; 2], [i32; 2])> + '_ {
        self.contours().flat_map(|r| {
            let points = r.xy.as_chunks::<2>().0;
            points.windows(2).map(|p| (p[0], p[1]))
        })
    }

    fn contour(&self, index: usize) -> Contour<'_> {
        let start = if index == 0 { 0 } else { self.holes[index - 1] };
        let end = self.holes.get(index).copied().unwrap_or(self.xy.len());
        let xy = &self.xy[start..end];
        let exact = self.exact.as_ref().map(|v| &v[start / 2..end / 2]);
        Contour { xy, exact }
    }

    /// Pack already resolved contours, exterior first. Geometric validity is
    /// checked at authoring or overlay time, not on every cache read.
    pub fn from_contours<'a>(mut rings: impl Iterator<Item = Contour<'a>>) -> Option<Self> {
        let first = rings.next()?;
        let mut result = Self::from(Vec::new());
        for (i, ring) in std::iter::once(first).chain(rings).enumerate() {
            if ring.xy.len() % 2 != 0 {
                return None;
            }
            if i > 0 {
                result.holes.push(result.xy.len());
            }
            if let Some(points) = ring.exact {
                if !Self::matches(ring.xy, points) {
                    return None;
                }
                let exact = result.exact.get_or_insert_with(|| {
                    result
                        .xy
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| p.map(f64::from))
                        .collect()
                });
                exact.extend_from_slice(points);
            } else if let Some(exact) = &mut result.exact {
                exact.extend(ring.points().iter().map(|p| p.map(f64::from)));
            }
            result.xy.extend_from_slice(ring.xy);
        }
        Some(result)
    }

    fn matches(xy: &[i32], points: &[[f64; 2]]) -> bool {
        points.len() * 2 == xy.len()
            && points
                .iter()
                .flatten()
                .zip(xy)
                .all(|(v, x)| v.round() == f64::from(*x))
    }

    pub fn set_exact(&mut self, exact: Option<Vec<[f64; 2]>>) {
        self.exact = exact.filter(|v| Self::matches(&self.xy, v));
    }

    pub(crate) fn from_overlay(p: geo::Polygon<f64>, keep_exact: bool) -> Self {
        let (outer, holes) = p.into_inner();
        let mut result = Self::from(Vec::new());
        result.holes.reserve(holes.len());
        let mut precise = Vec::new();
        for (i, run) in std::iter::once(outer).chain(holes).enumerate() {
            if i > 0 {
                result.holes.push(result.xy.len())
            }
            for p in run.0 {
                result.xy.extend([p.x.round() as i32, p.y.round() as i32]);
                if keep_exact {
                    precise.push([p.x, p.y]);
                }
            }
        }
        if precise
            .iter()
            .flatten()
            .any(|x| (x.round() - x).abs() >= 1e-6)
        {
            result.exact = Some(precise)
        }
        result
    }

    pub fn has_exact(&self) -> bool {
        self.exact.is_some()
    }

    /// An edit invalidates the unrounded coordinates. Never expose a mutable
    /// vector that could change the start of another contour.
    pub fn exterior_mut(&mut self) -> &mut [i32] {
        self.exact = None;
        let end = self.holes.first().copied().unwrap_or(self.xy.len());
        &mut self.xy[..end]
    }

    pub fn transform(&self, mut apply: impl FnMut([f64; 2]) -> [f64; 2]) -> Self {
        let mut placed = Vec::with_capacity(self.xy.len() / 2);
        for r in self.contours() {
            placed.extend(r.coordinates().map(&mut apply));
        }
        let xy = placed.iter().flatten().map(|x| x.round() as i32).collect();
        let off_grid = placed
            .iter()
            .flatten()
            .any(|v| (v - v.round()).abs() >= 1e-6);
        Self {
            xy,
            holes: self.holes.clone(),
            exact: off_grid.then_some(placed),
        }
    }

    pub fn twice_area(&self) -> i128 {
        self.exterior().twice_area().abs()
            - self
                .contours()
                .skip(1)
                .map(|r| r.twice_area().abs())
                .sum::<i128>()
    }
}
