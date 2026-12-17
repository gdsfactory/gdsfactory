//! Stroking a [`Path`](crate::Path) into boundary polygons.
//!
//! GDS stores a wire as a `PATH` element: a centreline, a width in database
//! units and an end style (`pathtype`). The geometry of such an element is the
//! **stroked** region around the centreline, and every consumer that asks for a
//! component's polygons, area or bounds must see that region — not the bare
//! spine. This module is that single stroke, so the boolean engine, the Python
//! accessors and the bounding boxes all agree with KLayout (the oracle).
//!
//! The rules (GDSII pathtype, KLayout's interpretation):
//!
//! - `0` (and `None`): flush ends, no extension;
//! - `1`: round ends, a semicircular cap of the half-width at each end;
//! - `2`: square ends, each end extended by the half-width;
//! - `4`: custom ends, the start/end extended by `bgn_extn`/`end_extn` dbu;
//! - anything else: treated as `0`.
//!
//! Interior vertices are stroked with a clamped **miter** join: the offset
//! lines meet at their intersection while the mitre stays within twice the
//! half-width (KLayout's default clamp), else the corner is bevelled. A path
//! with fewer than two distinct points, or a non-positive width, has no area
//! and strokes to nothing.

use crate::model::{Boundary, Path};

/// How far a miter may reach from the vertex, as a multiple of the half-width,
/// before the join is bevelled instead. KLayout's default clamp.
const MITER_LIMIT: f64 = 2.0;

/// The angular resolution of a round cap: one segment per 11.25°, so a full
/// circle is 32 segments. Fine enough for the sizes a layout uses, and fixed so
/// a rewritten file is byte-stable.
const ARC_STEP_DEGREES: f64 = 11.25;

impl Path {
    /// The boundary polygons covering this path's stroked width: the region a
    /// KLayout region op reports for the `PATH`. Empty for a path with fewer
    /// than two distinct points or a non-positive width.
    ///
    /// The stroke stays in storage as a `Path`; this only derives the geometry,
    /// so export, render and `paths()` are unchanged.
    #[must_use]
    pub fn stroked_boundaries(&self) -> Vec<Boundary> {
        let xy = self.stroke_ring();
        if xy.len() < 6 {
            return Vec::new();
        }
        vec![Boundary {
            elflags: None,
            plex: None,
            layer: self.layer,
            datatype: self.datatype,
            geometry: xy.into(),
            props: Vec::new(),
        }]
    }

    /// The bounding box of this path's **stroked** width: the same region
    /// [`Self::stroked_boundaries`] covers, rounded outward, so a consumer that
    /// only needs bounds does not build the polygons. Empty for a path with
    /// fewer than two distinct points or a non-positive width.
    #[must_use]
    pub fn stroked_bbox(&self) -> crate::Bbox {
        let mut stack = [[0.0, 0.0]; 8];
        let mut heap = Vec::new();
        let Some(setup) = self.stroke_setup(&mut stack, &mut heap) else {
            return crate::Bbox::EMPTY;
        };
        let mut bbox = crate::Bbox::EMPTY;
        let (left_start, left_end) =
            offset_chain(setup.centre, setup.directions, setup.half, 1.0, |point| {
                bbox.include_f(point);
            });
        let (right_start, right_end) =
            offset_chain(setup.centre, setup.directions, setup.half, -1.0, |point| {
                bbox.include_f(point);
            });
        if setup.round_caps {
            let last = setup.centre.len() - 1;
            visit_arc(
                setup.centre[last],
                setup.half,
                left_end,
                right_end,
                setup.directions[last - 1],
                |point| bbox.include_f(point),
            );
            visit_arc(
                setup.centre[0],
                setup.half,
                right_start,
                left_start,
                [-setup.directions[0][0], -setup.directions[0][1]],
                |point| bbox.include_f(point),
            );
        }
        bbox
    }

    /// The closed, rounded outline as flat xy coordinates. Empty for a path
    /// with fewer than two distinct points or a non-positive width.
    fn stroke_ring(&self) -> Vec<i32> {
        let mut stack = [[0.0, 0.0]; 8];
        let mut heap = Vec::new();
        let Some(setup) = self.stroke_setup(&mut stack, &mut heap) else {
            return Vec::new();
        };
        let cap_points = if setup.round_caps {
            (360.0 / ARC_STEP_DEGREES).ceil() as usize
        } else {
            0
        };
        let mut xy = Vec::with_capacity((setup.centre.len() * 2 + cap_points + 1) * 2);
        let (left_start, left_end) =
            offset_chain(setup.centre, setup.directions, setup.half, 1.0, |point| {
                append_rounded(&mut xy, point);
            });
        let mut right = Vec::with_capacity(setup.centre.len() * 2);
        let (right_start, right_end) =
            offset_chain(setup.centre, setup.directions, setup.half, -1.0, |point| {
                right.push([round_to_i32(point[0]), round_to_i32(point[1])]);
            });
        let last = setup.centre.len() - 1;
        if setup.round_caps {
            visit_arc(
                setup.centre[last],
                setup.half,
                left_end,
                right_end,
                setup.directions[last - 1],
                |point| append_rounded(&mut xy, point),
            );
        }
        for &[x, y] in right.iter().rev() {
            xy.push(x);
            xy.push(y);
        }
        if setup.round_caps {
            visit_arc(
                setup.centre[0],
                setup.half,
                right_start,
                left_start,
                [-setup.directions[0][0], -setup.directions[0][1]],
                |point| append_rounded(&mut xy, point),
            );
        }
        xy.extend_from_within(..2);
        xy
    }

    /// The deduplicated centreline, segment directions and cap style shared by
    /// the outline and bounds. `None` for a path with fewer than two distinct
    /// points or a non-positive width.
    fn stroke_setup<'a>(
        &self,
        stack: &'a mut [[f64; 2]; 8],
        heap: &'a mut Vec<[f64; 2]>,
    ) -> Option<StrokeSetup<'a>> {
        let width = self.width.unwrap_or(0);
        if width <= 0 {
            return None;
        }
        let point_count = self.xy.len() / 2;
        // Keep common 2-4 vertex paths off the heap.
        let scratch: &'a mut [[f64; 2]] = if point_count <= 4 {
            stack
        } else {
            heap.resize(2 * point_count, [0.0, 0.0]);
            heap
        };
        let (centre_buf, direction_buf) = scratch.split_at_mut(point_count);
        let mut count = 0;
        for pair in self.xy.as_chunks::<2>().0 {
            let point = [f64::from(pair[0]), f64::from(pair[1])];
            if count == 0 || centre_buf[count - 1] != point {
                centre_buf[count] = point;
                count += 1;
            }
        }
        if count < 2 {
            return None;
        }

        let half = f64::from(width) / 2.0;
        let (start_extension, end_extension, round_caps) = match self.pathtype.unwrap_or(0) {
            1 => (0.0, 0.0, true),
            2 => (half, half, false),
            4 => (
                f64::from(self.bgn_extn.unwrap_or(0)),
                f64::from(self.end_extn.unwrap_or(0)),
                false,
            ),
            _ => (0.0, 0.0, false),
        };

        let last = count - 1;
        for index in 0..last {
            direction_buf[index] = normalize(subtract(centre_buf[index + 1], centre_buf[index]));
        }
        if start_extension != 0.0 {
            centre_buf[0] = translate(centre_buf[0], direction_buf[0], -start_extension);
        }
        if end_extension != 0.0 {
            centre_buf[last] = translate(centre_buf[last], direction_buf[last - 1], end_extension);
        }

        Some(StrokeSetup {
            centre: &centre_buf[..count],
            directions: &direction_buf[..last],
            half,
            round_caps,
        })
    }
}

struct StrokeSetup<'a> {
    centre: &'a [[f64; 2]],
    directions: &'a [[f64; 2]],
    half: f64,
    round_caps: bool,
}

/// One side of the stroke: the offset segment endpoints joined at every
/// interior vertex. `side` is `+1` for the left of travel, `-1` for the right.
/// Returns the first and last points of the chain.
fn offset_chain(
    points: &[[f64; 2]],
    directions: &[[f64; 2]],
    half: f64,
    side: f64,
    mut visit: impl FnMut([f64; 2]),
) -> ([f64; 2], [f64; 2]) {
    let normal = |index: usize| [-directions[index][1] * side, directions[index][0] * side];
    let start = normal(0);
    let first = translate(points[0], start, half);
    visit(first);
    let mut last = first;
    for index in 0..points.len() - 1 {
        let here = normal(index);
        let end = translate(points[index + 1], here, half);
        if index + 1 < points.len() - 1 {
            let next = normal(index + 1);
            let next_start = translate(points[index + 1], next, half);
            if distance(end, next_start) < 1e-9 {
                visit(end);
                last = end;
            } else {
                match miter(
                    points[index + 1],
                    directions[index],
                    end,
                    directions[index + 1],
                    next_start,
                    half,
                ) {
                    Some(point) => {
                        visit(point);
                        last = point;
                    }
                    None => {
                        visit(end);
                        visit(next_start);
                        last = next_start;
                    }
                }
            }
        } else {
            visit(end);
            last = end;
        }
    }
    (first, last)
}

/// The intersection of the two offset lines, or `None` when they are parallel
/// or the mitre would reach past [`MITER_LIMIT`] half-widths from the vertex.
fn miter(
    vertex: [f64; 2],
    direction0: [f64; 2],
    point0: [f64; 2],
    direction1: [f64; 2],
    point1: [f64; 2],
    half: f64,
) -> Option<[f64; 2]> {
    let cross = direction0[0] * direction1[1] - direction0[1] * direction1[0];
    if cross.abs() < 1e-9 {
        return None;
    }
    let between = subtract(point1, point0);
    let t = (between[0] * direction1[1] - between[1] * direction1[0]) / cross;
    let point = translate(point0, direction0, t);
    if distance(point, vertex) > MITER_LIMIT * half {
        None
    } else {
        Some(point)
    }
}

/// Visits the interior points of the arc about `centre` from `from` to `to`
/// that passes through `outward` (all on radius `radius`). The endpoints are
/// left to the ring's own edges.
fn visit_arc(
    centre: [f64; 2],
    radius: f64,
    from: [f64; 2],
    to: [f64; 2],
    outward: [f64; 2],
    mut visit: impl FnMut([f64; 2]),
) {
    let angle0 = (from[1] - centre[1]).atan2(from[0] - centre[0]);
    let angle1 = (to[1] - centre[1]).atan2(to[0] - centre[0]);
    let through = outward[1].atan2(outward[0]);
    let full = std::f64::consts::TAU;
    let counter_clockwise = wrap(angle1 - angle0, full);
    let to_through = wrap(through - angle0, full);
    let (sweep, sign) = if to_through <= counter_clockwise {
        (counter_clockwise, 1.0)
    } else {
        (full - counter_clockwise, -1.0)
    };
    let steps = (sweep.to_degrees() / ARC_STEP_DEGREES).ceil().max(1.0) as usize;
    for step in 1..steps {
        let angle = angle0 + sign * sweep * step as f64 / steps as f64;
        visit([
            centre[0] + radius * angle.cos(),
            centre[1] + radius * angle.sin(),
        ]);
    }
}

fn translate(point: [f64; 2], direction: [f64; 2], distance: f64) -> [f64; 2] {
    [
        point[0] + direction[0] * distance,
        point[1] + direction[1] * distance,
    ]
}

fn subtract(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn normalize(vector: [f64; 2]) -> [f64; 2] {
    let length = (vector[0] * vector[0] + vector[1] * vector[1]).sqrt();
    if length == 0.0 {
        [0.0, 0.0]
    } else {
        [vector[0] / length, vector[1] / length]
    }
}

fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let delta = subtract(a, b);
    (delta[0] * delta[0] + delta[1] * delta[1]).sqrt()
}

/// `value` brought into `[0, period)`.
fn wrap(value: f64, period: f64) -> f64 {
    let mut value = value % period;
    if value < 0.0 {
        value += period;
    }
    value
}

fn round_to_i32(value: f64) -> i32 {
    value.round() as i32
}

fn append_rounded(xy: &mut Vec<i32>, point: [f64; 2]) {
    xy.push(round_to_i32(point[0]));
    xy.push(round_to_i32(point[1]));
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo::algorithm::bool_ops::BooleanOps;
    use geo::{Area, Coord, LineString, MultiPolygon, Polygon};

    /// A path with the given end style and points, width `width` dbu.
    fn path(pathtype: i16, width: i32, points: &[[i32; 2]]) -> Path {
        Path {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            pathtype: Some(pathtype),
            width: Some(width),
            bgn_extn: None,
            end_extn: None,
            xy: points.iter().flatten().copied().collect(),
            props: Vec::new(),
        }
    }

    /// The signed area of the stroked polygons, in dbu².
    fn area(path: &Path) -> i64 {
        path.stroked_boundaries()
            .iter()
            .map(|boundary| {
                let points = boundary.geometry.exterior().xy.as_chunks::<2>().0;
                let count = points.len();
                let mut twice: i64 = 0;
                for index in 0..count {
                    let (x1, y1) = (i64::from(points[index][0]), i64::from(points[index][1]));
                    let (x2, y2) = (
                        i64::from(points[(index + 1) % count][0]),
                        i64::from(points[(index + 1) % count][1]),
                    );
                    twice += x1 * y2 - x2 * y1;
                }
                twice.abs() / 2
            })
            .sum()
    }

    /// The bbox of the stroked polygons.
    fn bbox(path: &Path) -> crate::Bbox {
        let mut bbox = crate::Bbox::EMPTY;
        for boundary in path.stroked_boundaries() {
            for point in boundary.geometry.exterior().xy.as_chunks::<2>().0 {
                bbox.include(*point);
            }
        }
        bbox
    }

    fn polygon(ring: &[[i32; 2]]) -> Polygon<f64> {
        let mut coords: Vec<Coord<f64>> = ring
            .iter()
            .map(|point| Coord {
                x: f64::from(point[0]),
                y: f64::from(point[1]),
            })
            .collect();
        if coords.len() > 1 && coords.first() != coords.last() {
            coords.push(coords[0]);
        }
        Polygon::new(LineString::new(coords), Vec::new())
    }

    /// True when the symmetric difference of the stroked path and `expected` is
    /// empty: the two cover the same region.
    fn same_region(path: &Path, expected: &[[i32; 2]]) -> bool {
        let actual = MultiPolygon::new(
            path.stroked_boundaries()
                .iter()
                .map(|boundary| {
                    let mut ring: Vec<[i32; 2]> =
                        boundary.geometry.exterior().xy.as_chunks::<2>().0.to_vec();
                    if ring.len() > 1 && ring.first() == ring.last() {
                        ring.pop();
                    }
                    polygon(&ring)
                })
                .collect(),
        );
        let xor = actual.xor(&MultiPolygon::new(vec![polygon(expected)]));
        xor.unsigned_area() < 1.0
    }

    #[test]
    fn flush_straight_path_is_a_rectangle() {
        let path = path(0, 1000, &[[0, 0], [4000, 0]]);
        assert_eq!(area(&path), 4000 * 1000);
        assert_eq!(bbox(&path).min, [0, -500]);
        assert_eq!(bbox(&path).max, [4000, 500]);
        assert!(same_region(
            &path,
            &[[0, -500], [4000, -500], [4000, 500], [0, 500]]
        ));
    }

    #[test]
    fn none_pathtype_is_flush() {
        let mut path = path(0, 1000, &[[0, 0], [4000, 0]]);
        path.pathtype = None;
        assert_eq!(area(&path), 4000 * 1000);
        assert!(same_region(
            &path,
            &[[0, -500], [4000, -500], [4000, 500], [0, 500]]
        ));
    }

    #[test]
    fn square_ends_extend_by_half_width() {
        let path = path(2, 1000, &[[0, 0], [4000, 0]]);
        assert_eq!(area(&path), 5000 * 1000);
        assert_eq!(bbox(&path).min, [-500, -500]);
        assert_eq!(bbox(&path).max, [4500, 500]);
        assert!(same_region(
            &path,
            &[[-500, -500], [4500, -500], [4500, 500], [-500, 500]]
        ));
    }

    #[test]
    fn custom_ends_use_the_extensions() {
        let mut path = path(4, 1000, &[[0, 0], [4000, 0]]);
        path.bgn_extn = Some(2000);
        path.end_extn = Some(100);
        assert_eq!(area(&path), 6100 * 1000);
        assert_eq!(bbox(&path).min, [-2000, -500]);
        assert_eq!(bbox(&path).max, [4100, 500]);
        assert!(same_region(
            &path,
            &[[-2000, -500], [4100, -500], [4100, 500], [-2000, 500]]
        ));
    }

    #[test]
    fn round_ends_cap_with_a_semicircle() {
        let path = path(1, 1000, &[[0, 0], [4000, 0]]);
        // Rectangle plus one full circle of radius 500 (two half-caps), within
        // the 32-gon's rounding.
        let rectangle = 4000.0 * 1000.0;
        let circle = std::f64::consts::PI * 500.0f64.powi(2);
        let area = area(&path) as f64;
        assert!(
            (area - (rectangle + circle)).abs() / (rectangle + circle) < 0.01,
            "{area} against {}",
            rectangle + circle
        );
        assert_eq!(
            bbox(&path).min,
            [-500, -500],
            "the cap's extremes are exact"
        );
        assert_eq!(bbox(&path).max, [4500, 500]);
    }

    #[test]
    fn a_join_mitres_the_corner() {
        // An L: right then up. The inner corner is mitred at (3500, 500), the
        // outer one at (4500, -500), so the two 4x1 strokes share nothing and
        // the mitre adds the outer square.
        let path = path(0, 1000, &[[0, 0], [4000, 0], [4000, 4000]]);
        assert_eq!(area(&path), 8_000_000);
        assert!(same_region(
            &path,
            &[
                [0, 500],
                [3500, 500],
                [3500, 4000],
                [4500, 4000],
                [4500, -500],
                [0, -500],
            ]
        ));
    }

    #[test]
    fn a_diagonal_path_has_the_expected_area() {
        let path = path(0, 1000, &[[0, 0], [3000, 4000]]);
        // Length 5000 times width 1000.
        assert!(same_region(
            &path,
            &[[-400, 300], [2600, 4300], [3400, 3700], [400, -300]]
        ));
        assert_eq!(area(&path), 5000 * 1000);
    }

    #[test]
    fn degenerate_paths_stroke_to_nothing() {
        for path in [
            path(0, 1000, &[[0, 0]]),
            path(0, 1000, &[[0, 0], [0, 0]]),
            path(0, 0, &[[0, 0], [4000, 0]]),
            path(0, -1000, &[[0, 0], [4000, 0]]),
        ] {
            assert!(path.stroked_boundaries().is_empty());
        }
    }
}
