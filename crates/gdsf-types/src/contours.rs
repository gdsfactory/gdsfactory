//! A single filled polygon. Islands inside a hole are separate polygons.
//! Keep the DBU runs contiguous, including the closing point of each contour.
//! An ordinary box has no hole table and no allocation for exact samples.

pub(crate) mod validate;

const INLINE_COORDS: usize = 10;

#[derive(Clone, Debug)]
enum Coords {
    Inline { len: u8, xy: [i32; INLINE_COORDS] },
    Heap(Vec<i32>),
}

impl Coords {
    #[inline]
    fn as_slice(&self) -> &[i32] {
        match self {
            Self::Inline { len, xy } => &xy[..usize::from(*len)],
            Self::Heap(xy) => xy,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [i32] {
        match self {
            Self::Inline { len, xy } => &mut xy[..usize::from(*len)],
            Self::Heap(xy) => xy,
        }
    }

    fn from_vec(xy: Vec<i32>) -> Self {
        if xy.len() <= INLINE_COORDS {
            let len = xy.len() as u8;
            let mut inline = [0i32; INLINE_COORDS];
            inline[..xy.len()].copy_from_slice(&xy);
            Self::Inline { len, xy: inline }
        } else {
            Self::Heap(xy)
        }
    }

    fn from_slice(xy: &[i32]) -> Self {
        if xy.len() <= INLINE_COORDS {
            let len = xy.len() as u8;
            let mut inline = [0i32; INLINE_COORDS];
            inline[..xy.len()].copy_from_slice(xy);
            Self::Inline { len, xy: inline }
        } else {
            Self::Heap(xy.to_vec())
        }
    }
}

#[derive(Clone, Debug)]
pub struct Contours {
    xy: Coords,
    holes: Box<[usize]>,
    exact: Option<Box<[[f64; 2]]>>,
}

impl PartialEq for Contours {
    fn eq(&self, other: &Self) -> bool {
        self.xy.as_slice() == other.xy.as_slice()
            && self.holes == other.holes
            && self.exact_vec() == other.exact_vec()
    }
}

/// Borrowed view of one closed contour in database units.
#[derive(Clone, Copy, Debug)]
pub struct Contour<'a> {
    pub xy: &'a [i32],
    pub exact: Option<&'a [[f64; 2]]>,
}

impl Contour<'_> {
    #[inline]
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
            xy: Coords::from_vec(xy),
            holes: Vec::new().into_boxed_slice(),
            exact: None,
        }
    }
}

#[cfg(not(target_family = "wasm"))]
#[cold]
#[inline(never)]
fn inline_len_overflow() -> ! {
    panic!("inline contour length exceeds capacity");
}

impl Contours {
    fn from_parts(xy: Vec<i32>, holes: Vec<usize>, exact: Option<Vec<[f64; 2]>>) -> Self {
        Self {
            xy: Coords::from_vec(xy),
            holes: holes.into_boxed_slice(),
            exact: exact.map(Vec::into_boxed_slice),
        }
    }

    #[inline]
    fn exact_vec(&self) -> Option<&[[f64; 2]]> {
        self.exact.as_deref()
    }

    /// Construct a fill from already closed database-unit coordinates.
    pub(crate) fn from_xy_slice(xy: &[i32]) -> Self {
        Self {
            xy: Coords::from_slice(xy),
            holes: Vec::new().into_boxed_slice(),
            exact: None,
        }
    }

    /// Move decoded inline coordinates into place without a second copy.
    #[cfg(not(target_family = "wasm"))]
    #[inline(always)]
    pub(crate) fn from_inline_xy(xy: [i32; INLINE_COORDS], len: usize) -> Self {
        if len > INLINE_COORDS {
            inline_len_overflow();
        }
        Self {
            xy: Coords::Inline { len: len as u8, xy },
            holes: Vec::new().into_boxed_slice(),
            exact: None,
        }
    }

    /// Construct one authored polygon in unrounded DBU. Validate all rings
    /// before exposing a geometry, so an invalid hole cannot leave a solid.
    pub fn checked(mut rings: Vec<Vec<[f64; 2]>>) -> Result<Self, String> {
        validate::check(&mut rings)?;
        Ok(Self::from_float(rings))
    }

    #[inline]
    pub fn hole_count(&self) -> usize {
        self.holes.len()
    }

    #[inline]
    pub fn exterior(&self) -> Contour<'_> {
        self.contour(0)
    }

    #[inline]
    pub fn contours(&self) -> impl ExactSizeIterator<Item = Contour<'_>> {
        (0..self.holes.len() + 1).map(|i| self.contour(i))
    }

    #[inline]
    pub fn holes(&self) -> impl ExactSizeIterator<Item = Contour<'_>> {
        (1..self.holes.len() + 1).map(|i| self.contour(i))
    }

    /// Every physical edge, including the closing segment of each ring.
    pub fn real_edges(&self) -> impl Iterator<Item = ([i32; 2], [i32; 2])> + '_ {
        self.contours().flat_map(|r| {
            let points = r.xy.as_chunks::<2>().0;
            points.windows(2).map(|p| (p[0], p[1]))
        })
    }

    #[inline]
    fn contour(&self, index: usize) -> Contour<'_> {
        let holes = &self.holes[..];
        let all = self.xy.as_slice();
        let start = if index == 0 { 0 } else { holes[index - 1] };
        let end = holes.get(index).copied().unwrap_or(all.len());
        let xy = &all[start..end];
        let exact = self.exact_vec().map(|v| &v[start / 2..end / 2]);
        Contour { xy, exact }
    }

    /// Pack already resolved contours, exterior first. Geometric validity is
    /// checked at authoring or overlay time, not on every cache read.
    pub fn from_contours<'a>(mut rings: impl Iterator<Item = Contour<'a>>) -> Option<Self> {
        let first = rings.next()?;
        let mut xy = Vec::new();
        let mut holes = Vec::new();
        let mut exact: Option<Vec<[f64; 2]>> = None;
        for (i, ring) in std::iter::once(first).chain(rings).enumerate() {
            if ring.xy.len() % 2 != 0 {
                return None;
            }
            if i > 0 {
                holes.push(xy.len());
            }
            if let Some(points) = ring.exact {
                if !Self::matches(ring.xy, points) {
                    return None;
                }
                let exact = exact.get_or_insert_with(|| {
                    xy.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| p.map(f64::from))
                        .collect()
                });
                exact.extend_from_slice(points);
            } else if let Some(exact) = &mut exact {
                exact.extend(ring.points().iter().map(|p| p.map(f64::from)));
            }
            xy.extend_from_slice(ring.xy);
        }
        Some(Self::from_parts(xy, holes, exact))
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
        let xy = self.xy.as_slice();
        self.exact = exact
            .filter(|v| Self::matches(xy, v))
            .map(Vec::into_boxed_slice);
    }

    /// Build a trusted overlay result. Backends omit the closing point,
    /// whereas native contours store it once.
    pub(crate) fn from_grid(
        rings: impl IntoIterator<Item = impl IntoIterator<Item = [i32; 2]>>,
    ) -> Self {
        let mut xy = Vec::new();
        let mut holes = Vec::new();
        for ring in rings {
            let start = xy.len();
            xy.extend(ring.into_iter().flatten());
            if xy.len() == start {
                continue;
            }
            if start != 0 {
                holes.push(start);
            }
            if xy[start..start + 2] != xy[xy.len() - 2..] {
                xy.extend_from_within(start..start + 2);
            }
        }
        Self::from_parts(xy, holes, None)
    }

    pub(crate) fn from_float(rings: Vec<Vec<[f64; 2]>>) -> Self {
        let mut precise = Vec::new();
        let mut result = Self::from_grid(rings.into_iter().map(|mut ring| {
            // Two distinct exact vertices can share a DBU. Close before
            // rounding so the sparse exact array stays aligned with xy.
            if ring.first() != ring.last() {
                ring.push(ring[0]);
            }
            precise.extend_from_slice(&ring);
            ring.into_iter().map(|p| p.map(|x| x.round() as i32))
        }));
        if precise
            .iter()
            .flatten()
            .any(|x| (x.round() - x).abs() >= 1e-6)
        {
            result.exact = Some(precise.into_boxed_slice());
        }
        result
    }

    pub fn has_exact(&self) -> bool {
        self.exact_vec().is_some()
    }

    /// An edit invalidates the unrounded coordinates. Never expose a mutable
    /// vector that could change the start of another contour.
    pub fn exterior_mut(&mut self) -> &mut [i32] {
        let end = self
            .holes
            .first()
            .copied()
            .unwrap_or_else(|| self.xy.as_slice().len());
        self.exact = None;
        &mut self.xy.as_mut_slice()[..end]
    }

    pub fn transform(&self, mut apply: impl FnMut([f64; 2]) -> [f64; 2]) -> Self {
        let source = self.xy.as_slice();
        let points = source.as_chunks::<2>().0;
        if self.holes.is_empty() && self.exact.is_none() && source.len() == INLINE_COORDS {
            let points: &[[i32; 2]; 5] = points.try_into().unwrap();
            let mut inline = [0i32; INLINE_COORDS];
            let mut placed = [[0.0f64; 2]; 5];
            // Accumulate in a byte to keep the per-point check branchless.
            let mut off_grid = 0_u8;
            for (index, &point) in points.iter().enumerate() {
                let value = apply([f64::from(point[0]), f64::from(point[1])]);
                let [rx, ry] = [value[0].round(), value[1].round()];
                inline[index * 2] = rx as i32;
                inline[index * 2 + 1] = ry as i32;
                let off_x = (value[0] - rx).abs() >= 1e-6;
                let off_y = (value[1] - ry).abs() >= 1e-6;
                off_grid |= u8::from(off_x | off_y);
                placed[index] = value;
            }
            let exact: Option<Box<[[f64; 2]]>> = if off_grid != 0 {
                Some(Box::new(placed))
            } else {
                None
            };
            return Self {
                xy: Coords::Inline {
                    len: INLINE_COORDS as u8,
                    xy: inline,
                },
                holes: Vec::new().into_boxed_slice(),
                exact,
            };
        }
        let mut xy = Vec::with_capacity(source.len());
        let source_exact = self.exact_vec();
        let mut placed = Vec::with_capacity(points.len());
        for (index, &point) in points.iter().enumerate() {
            let source = match source_exact {
                Some(values) => values[index],
                None => [f64::from(point[0]), f64::from(point[1])],
            };
            placed.push(apply(source));
        }
        for value in &placed {
            xy.push(value[0].round() as i32);
            xy.push(value[1].round() as i32);
        }
        let off_grid = placed
            .iter()
            .flatten()
            .any(|v| (v - v.round()).abs() >= 1e-6);
        let exact = off_grid.then_some(placed);
        Self::from_parts(xy, self.holes.to_vec(), exact)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_points_survive_clone_and_rebuild() {
        let shell = vec![[0.0, 0.0], [10.4, 0.0], [10.4, 5.0], [0.0, 5.0]];
        let hole = vec![[1.0, 1.0], [1.25, 1.0], [1.25, 2.0], [1.0, 2.0]];
        let mut g = Contours::from_float(vec![shell, hole]);
        assert_eq!(g.hole_count(), 1);
        assert!(g.has_exact());
        let exterior = g.exterior().exact.unwrap();
        assert_eq!(exterior.len(), 5);
        assert_eq!(exterior[0], [0.0, 0.0]);
        assert_eq!(exterior[1], [10.4, 0.0]);
        assert_eq!(exterior[4], [0.0, 0.0]);
        let hole = g.holes().next().unwrap().exact.unwrap();
        assert_eq!(hole.len(), 5);
        assert_eq!(hole[1], [1.25, 1.0]);

        let clone = g.clone();
        assert_eq!(clone, g);
        g.set_exact(None);
        assert!(!g.has_exact());
        assert_eq!(g.exterior().exact, None);
        assert!(clone.has_exact());
        assert_eq!(clone.holes().next().unwrap().exact.unwrap()[1], [1.25, 1.0]);

        let rebuilt = Contours::from_contours(clone.contours()).unwrap();
        assert_eq!(rebuilt, clone);
    }

    #[test]
    fn transform_keeps_exact_points_on_inline_and_exact_sources() {
        let square =
            Contours::from_float(vec![vec![[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]]);
        assert!(!square.has_exact());
        let shifted = square.transform(|p| [p[0] + 0.25, p[1] + 0.75]);
        assert_eq!(shifted.exterior().xy, &[0, 1, 4, 1, 4, 4, 0, 4, 0, 1]);
        let exact = shifted.exterior().exact.unwrap();
        assert_eq!(exact.len(), 5);
        assert_eq!(exact[1], [4.25, 0.75]);
        assert_eq!(exact[4], [0.25, 0.75]);
        let same = shifted.transform(|p| p);
        assert_eq!(same, shifted);

        let frame = Contours::from_float(vec![
            vec![[0.0, 0.0], [8.4, 0.0], [8.4, 6.0], [0.0, 6.0]],
            vec![[1.2, 1.2], [3.2, 1.2], [3.2, 3.2], [1.2, 3.2]],
        ]);
        let moved = frame.transform(|p| [p[0] + 0.125, p[1] - 0.25]);
        let exterior = moved.exterior().exact.unwrap();
        assert_eq!(exterior.len(), 5);
        assert_eq!(exterior[1], [8.4 + 0.125, -0.25]);
        let hole = moved.holes().next().unwrap();
        assert_eq!(hole.xy, &[1, 1, 3, 1, 3, 3, 1, 3, 1, 1]);
        let hole_exact = hole.exact.unwrap();
        assert_eq!(hole_exact.len(), 5);
        assert_eq!(hole_exact[1], [3.2 + 0.125, 1.2 - 0.25]);
    }

    #[test]
    fn set_exact_validates_and_participates_in_equality() {
        let xy = vec![0, 0, 10, 0, 10, 5, 0, 5, 0, 0];
        let mut g = Contours::from(xy.clone());
        assert_eq!(g.exterior().exact, None);
        let points = vec![[0.0, 0.0], [10.4, 0.0], [10.4, 5.0], [0.0, 5.0], [0.0, 0.0]];
        g.set_exact(Some(points.clone()));
        assert!(g.has_exact());
        assert_eq!(g.exterior().exact, Some(points.as_slice()));

        let mut other = Contours::from(xy);
        assert_ne!(other, g);
        other.set_exact(Some(points.clone()));
        assert_eq!(other, g);
        let mut shifted = points;
        shifted[1] = [10.3, 0.0];
        other.set_exact(Some(shifted));
        assert_ne!(other, g, "exact samples are part of equality");
        assert_eq!(other.exterior().exact.unwrap()[1], [10.3, 0.0]);

        g.set_exact(Some(vec![
            [0.0, 0.0],
            [11.0, 0.0],
            [10.0, 5.0],
            [0.0, 5.0],
            [0.0, 0.0],
        ]));
        assert_eq!(g.exterior().exact, None, "points must round to xy");
        g.set_exact(Some(vec![[0.0, 0.0], [10.4, 0.0]]));
        assert_eq!(g.exterior().exact, None, "length must match xy");
        g.set_exact(Some(vec![
            [0.0, 0.0],
            [10.4, 0.0],
            [10.4, 5.0],
            [0.0, 5.0],
            [0.0, 0.0],
        ]));
        assert!(g.has_exact());
        g.set_exact(None);
        assert!(!g.has_exact());
        assert_eq!(g.exterior().exact, None);
    }
}
