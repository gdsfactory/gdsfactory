//! A single filled polygon. Islands inside a hole are separate polygons.
//! Keep the DBU runs contiguous, including the closing point of each contour.
//! An ordinary box has no hole table and no allocation for exact samples.

pub(crate) mod validate;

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
            xy,
            holes: Vec::new(),
            exact: None,
        }
    }
}

impl Contours {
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

    /// Build a trusted overlay result. Backends omit the closing point,
    /// whereas native contours store it once.
    pub(crate) fn from_grid(
        rings: impl IntoIterator<Item = impl IntoIterator<Item = [i32; 2]>>,
    ) -> Self {
        let mut result = Self::from(Vec::new());
        for ring in rings {
            let start = result.xy.len();
            result.xy.extend(ring.into_iter().flatten());
            if result.xy.len() == start {
                continue;
            }
            if start != 0 {
                result.holes.push(start);
            }
            if result.xy[start..start + 2] != result.xy[result.xy.len() - 2..] {
                result.xy.extend_from_within(start..start + 2);
            }
        }
        result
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
            result.exact = Some(precise);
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
        let mut xy = Vec::<i32>::with_capacity(self.xy.len());
        let points = self.xy.as_chunks::<2>().0;
        // Kept separate so the fixed five-point array unrolls and uses a smaller stack buffer.
        if self.exact.is_none() && self.holes.is_empty() && self.xy.len() == 10 {
            let points: &[[i32; 2]; 5] = points.try_into().unwrap();
            let mut placed = [std::mem::MaybeUninit::<[f64; 2]>::uninit(); 5];
            let mut off_grid = false;
            let dst = xy.as_mut_ptr();
            for (index, &point) in points.iter().enumerate() {
                let value = apply([f64::from(point[0]), f64::from(point[1])]);
                let [rx, ry] = [value[0].round(), value[1].round()];
                // SAFETY: `xy` reserves two slots for every point and the loop
                // writes each slot once before `set_len` exposes them.
                unsafe {
                    dst.add(index * 2).write(rx as i32);
                    dst.add(index * 2 + 1).write(ry as i32);
                }
                if (value[0] - rx).abs() >= 1e-6 || (value[1] - ry).abs() >= 1e-6 {
                    off_grid = true;
                }
                placed[index].write(value);
            }
            // SAFETY: every slot up to ten was initialized above.
            unsafe { xy.set_len(10) };
            let exact = off_grid.then(|| {
                // SAFETY: the loop above initialized all five entries.
                unsafe {
                    std::slice::from_raw_parts(placed.as_ptr().cast::<[f64; 2]>(), 5).to_vec()
                }
            });
            return Self {
                xy,
                holes: Vec::new(),
                exact,
            };
        }
        if self.exact.is_none() && points.len() <= 16 {
            let mut placed = [std::mem::MaybeUninit::<[f64; 2]>::uninit(); 16];
            let mut off_grid = false;
            let dst = xy.as_mut_ptr();
            for (index, &point) in points.iter().enumerate() {
                let value = apply([f64::from(point[0]), f64::from(point[1])]);
                let [rx, ry] = [value[0].round(), value[1].round()];
                // SAFETY: `xy` reserves two slots for every point and the loop
                // writes each slot once before `set_len` exposes them.
                unsafe {
                    dst.add(index * 2).write(rx as i32);
                    dst.add(index * 2 + 1).write(ry as i32);
                }
                if (value[0] - rx).abs() >= 1e-6 || (value[1] - ry).abs() >= 1e-6 {
                    off_grid = true;
                }
                placed[index].write(value);
            }
            // SAFETY: every slot up to `points.len() * 2` was initialized above.
            unsafe { xy.set_len(points.len() * 2) };
            let exact = off_grid.then(|| {
                // SAFETY: the loop above initialized every entry before `points.len()`.
                unsafe {
                    std::slice::from_raw_parts(placed.as_ptr().cast::<[f64; 2]>(), points.len())
                        .to_vec()
                }
            });
            return Self {
                xy,
                holes: self.holes.clone(),
                exact,
            };
        }
        let mut placed = Vec::with_capacity(points.len());
        let source_exact = self.exact.as_deref();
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
