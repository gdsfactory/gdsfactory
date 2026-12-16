//! Project filled polygons onto interfaces that require one point list per
//! output shape. A bridge is traversed twice: it encodes a hole but is not a
//! physical edge. Keep this conversion separate from the region operations.

mod rectangles;

use super::{positive, positive_exact, round, Ring};
use geo::{LineString, MultiPolygon};

type Walk<T> = Vec<[T; 2]>;

/// Round the overlay result before choosing bridges on the database grid.
pub(super) fn grid(multi: MultiPolygon<f64>) -> Vec<Ring> {
    checked_grid(multi).expect("cannot represent polygon as grid walks")
}

pub(super) fn checked_grid(multi: MultiPolygon<f64>) -> Result<Vec<Ring>, &'static str> {
    project(multi, round, link_holes)
}

/// Project in the current frame without snapping (a parent may still move it).
pub(super) fn exact(multi: MultiPolygon<f64>) -> Vec<Walk<f64>> {
    project(multi, std::convert::identity, |shell, holes| {
        link_holes_exact(shell, holes)
    })
    .expect("cannot represent polygon as exact walks")
}

fn project<T: Copy + Into<f64>>(
    multi: MultiPolygon<f64>,
    convert: impl Fn(f64) -> T,
    link: impl Fn(&Walk<T>, &[Walk<T>]) -> Option<Walk<T>>,
) -> Result<Vec<Walk<T>>, &'static str> {
    let open = |LineString(mut coords): LineString<f64>| {
        if coords.len() > 1 && coords.first() == coords.last() {
            coords.pop();
        }
        coords
            .into_iter()
            .map(|p| [convert(p.x), convert(p.y)])
            .collect::<Walk<T>>()
    };
    let mut walks = Vec::with_capacity(multi.0.len());
    for polygon in multi {
        let (shell, holes) = polygon.into_inner();
        let exterior = open(shell);
        // Preserve the start point and winding of an ordinary polygon.
        if holes.is_empty() {
            walks.push(exterior);
            continue;
        }
        let holes: Vec<_> = holes
            .into_iter()
            .map(open)
            .filter(|h| h.len() >= 3)
            .collect();
        #[cfg(feature = "projection-trace")]
        super::PROJECTIONS.with(|count| count.set(count.get() + 1));
        if let Some(linked) = link(&exterior, &holes) {
            walks.push(linked);
        } else {
            triangulate(exterior, &holes, &convert, &mut walks)?;
        }
    }
    Ok(walks)
}

/// Earcut needs a flat array of xy pairs and the starting vertex of each
/// interior. Grid vertices here have already been snapped by the caller.
pub(super) fn triangulate<T: Copy + Into<f64>>(
    exterior: Walk<T>,
    holes: &[Walk<T>],
    convert: impl Fn(f64) -> T,
    walks: &mut Vec<Walk<T>>,
) -> Result<(), &'static str> {
    let mut vertices = Vec::new();
    let mut starts = Vec::with_capacity(holes.len());
    for (index, ring) in std::iter::once(&exterior).chain(holes).enumerate() {
        if index != 0 {
            starts.push(vertices.len() / 2);
        }
        for &[x, y] in ring {
            vertices.extend([x.into(), y.into()]);
        }
    }
    match earcutr::earcut(&vertices, &starts, 2) {
        Ok(indices) if !indices.is_empty() && indices.len() % 3 == 0 => {
            for triangle in indices.as_chunks::<3>().0 {
                walks.push(
                    triangle
                        .iter()
                        .map(|&i| [convert(vertices[2 * i]), convert(vertices[2 * i + 1])])
                        .collect(),
                );
            }
        }
        _ => return Err("hole decomposition failed"),
    }
    Ok(())
}

/// Bridges every hole into its exterior with a zero-width slit, as gdstk's
/// `link_holes`: one walk per polygon instead of a
/// triangle per three vertices. `None` when no bridge is found, so the caller
/// triangulates.
fn link_holes(exterior: &Ring, holes: &[Ring]) -> Option<Ring> {
    let contour = positive(exterior);
    if holes.len() > 1 {
        if let Some(linked) = rectangles::link(&contour, holes) {
            return Some(linked);
        }
    }
    link_holes_general(contour, holes)
}

/// When the horizontal ray lands between grid points, moving that hit to
/// an integer would bend a real edge. Instead join a visible vertex on the
/// already assembled contour. All as-yet unlinked holes start to the right.
fn visible_vertex(contour: &Ring, start: [i32; 2]) -> Option<usize> {
    let side = |a: [i32; 2], b: [i32; 2], c: [i32; 2]| {
        let diff = |x: i32, y: i32| i128::from(x) - i128::from(y);
        diff(b[0], a[0]) * diff(c[1], a[1]) - diff(b[1], a[1]) * diff(c[0], a[0])
    };
    let mut candidates: Vec<_> = contour
        .iter()
        .enumerate()
        .filter(|(_, p)| p[0] < start[0])
        .collect();
    candidates.sort_by_key(|(_, p)| {
        let dx = i128::from(start[0]) - i128::from(p[0]);
        let dy = i128::from(start[1]) - i128::from(p[1]);
        dx * dx + dy * dy
    });
    candidates.into_iter().find_map(|(index, &end)| {
        contour
            .iter()
            .zip(contour.iter().cycle().skip(1))
            .all(|(&a, &b)| {
                if a == end || b == end {
                    // No overlap along an incident edge.
                    return side(start, end, if a == end { b } else { a }) != 0;
                }
                let same_side = |u: i128, v: i128| u.signum() != 0 && u.signum() == v.signum();
                same_side(side(start, end, a), side(start, end, b))
                    || same_side(side(a, b, start), side(a, b, end))
            })
            .then_some((index + 1) % contour.len())
    })
}

fn link_holes_general(mut contour: Ring, holes: &[Ring]) -> Option<Ring> {
    if contour.len() < 3 {
        return None;
    }
    let mut holes: Vec<Ring> = holes.iter().map(negative).collect();
    // gdstk links holes from their minimum point, first to last.
    holes.sort_by_key(|hole| hole.iter().min().copied());

    for hole in holes {
        let (min_index, hole_min) = hole.iter().enumerate().min_by_key(|&(_, point)| *point)?;
        let hole_min = *hole_min;
        // The bridge leaves the contour on the edge just left of the hole's
        // minimum point, at the closest x on that edge.
        let n = contour.len();
        let mut closest: Option<usize> = None;
        let mut hit = (0i128, 1i128);
        for index in 0..n {
            let prev = contour[(index + n - 1) % n];
            let next = contour[index];
            let (py, ny) = (prev[1], next[1]);
            let hy = hole_min[1];
            if (ny <= hy && hy < py) || (py < hy && hy <= ny) {
                let dy = i128::from(py) - i128::from(ny);
                let denominator = dy.abs();
                let numerator = i128::from(next[0]) * denominator
                    + (i128::from(prev[0]) - i128::from(next[0]))
                        * (i128::from(hy) - i128::from(ny))
                        * dy.signum();
                if (numerator * hit.1 > hit.0 * denominator || closest.is_none())
                    && numerator <= i128::from(hole_min[0]) * denominator
                {
                    hit = (numerator, denominator);
                    closest = Some(index);
                }
            } else if py == hy
                && ny == hy
                && ((next[0] <= hole_min[0] && hole_min[0] <= prev[0])
                    || (prev[0] <= hole_min[0] && hole_min[0] <= next[0]))
            {
                // A horizontal edge at the hole's height spans it.
                hit = (i128::from(hole_min[0]), 1);
                closest = Some(index);
                break;
            }
        }
        let index = closest?;
        let (index, p_new) = if hit.0 % hit.1 == 0 {
            (index, [(hit.0 / hit.1) as i32, hole_min[1]])
        } else {
            let index = visible_vertex(&contour, hole_min)?;
            (index, contour[(index + n - 1) % n])
        };
        let p_closest = contour[(index + n - 1) % n];
        let rotated: Vec<[i32; 2]> = hole[min_index..]
            .iter()
            .chain(hole[..min_index].iter())
            .copied()
            .collect();
        let mut insert: Vec<[i32; 2]> = Vec::with_capacity(rotated.len() + 3);
        if p_new != p_closest {
            insert.push(p_new);
        }
        insert.extend_from_slice(&rotated);
        insert.push(hole_min);
        insert.push(p_new);
        contour.splice(index..index, insert);
    }
    Some(contour)
}

/// `ring` wound clockwise (negative area): a hole, for the bridge traversal.
fn negative(ring: &Ring) -> Ring {
    let mut reversed = positive(ring);
    reversed.reverse();
    reversed
}

fn negative_exact(ring: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut reversed = positive_exact(ring);
    reversed.reverse();
    reversed
}

fn link_holes_exact(exterior: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> Option<Vec<[f64; 2]>> {
    let mut contour = positive_exact(exterior);
    if holes.len() > 1 {
        if let Some(linked) = rectangles::link(&contour, holes) {
            return Some(linked);
        }
    }
    if contour.len() < 3 {
        return None;
    }
    let cmp_pt = |a: &[f64; 2], b: &[f64; 2]| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1]));
    let mut holes: Vec<Vec<[f64; 2]>> = holes.iter().map(|h| negative_exact(h)).collect();
    holes.sort_by(|a, b| {
        let ma = a.iter().min_by(|x, y| cmp_pt(x, y));
        let mb = b.iter().min_by(|x, y| cmp_pt(x, y));
        match (ma, mb) {
            (Some(pa), Some(pb)) => cmp_pt(pa, pb),
            _ => std::cmp::Ordering::Equal,
        }
    });

    for hole in holes {
        let (min_index, &hole_min) = hole
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| cmp_pt(a, b))?;
        let n = contour.len();
        let mut closest: Option<usize> = None;
        let mut xnew = 0.0f64;
        for index in 0..n {
            let prev = contour[(index + n - 1) % n];
            let next = contour[index];
            let (py, ny) = (prev[1], next[1]);
            let hy = hole_min[1];
            if (ny <= hy && hy < py) || (py < hy && hy <= ny) {
                let x = next[0] + (prev[0] - next[0]) * (hy - ny) / (py - ny);
                if (closest.is_none() || x > xnew) && x <= hole_min[0] {
                    xnew = x;
                    closest = Some(index);
                }
            } else if py == hy
                && ny == hy
                && ((next[0] <= hole_min[0] && hole_min[0] <= prev[0])
                    || (prev[0] <= hole_min[0] && hole_min[0] <= next[0]))
            {
                xnew = hole_min[0];
                closest = Some(index);
                break;
            }
        }
        let index = closest?;
        let p_closest = contour[(index + n - 1) % n];
        let p_new = [xnew, hole_min[1]];
        let rotated: Vec<[f64; 2]> = hole[min_index..]
            .iter()
            .chain(hole[..min_index].iter())
            .copied()
            .collect();
        let mut insert: Vec<[f64; 2]> = Vec::with_capacity(rotated.len() + 3);
        if p_new != p_closest {
            insert.push(p_new);
        }
        insert.extend_from_slice(&rotated);
        insert.push(hole_min);
        insert.push(p_new);
        contour.splice(index..index, insert);
    }
    Some(contour)
}

#[cfg(test)]
mod tests {
    use super::*;
    use geo::Polygon;

    #[test]
    fn a_sloped_edge_is_not_rounded_to_create_a_bridge() {
        let shell = vec![[0, 0], [100, 0], [100, 100], [17, 100]];
        let hole = vec![[30, 17], [60, 17], [60, 60], [30, 60]];
        let ring = link_holes(&shell, std::slice::from_ref(&hole)).unwrap();
        assert!(ring.iter().all(|p| shell.contains(p) || hole.contains(p)));
        use geo::BooleanOps;
        let expected =
            super::super::as_region(&[shell]).difference(&super::super::as_region(&[hole]));
        assert!(super::super::as_region(&[ring]).xor(&expected).0.is_empty());
    }

    #[test]
    fn a_refused_bridge_decomposes_the_frame_but_not_the_opening() {
        let frame = Polygon::new(
            LineString::from(vec![(0., 0.), (10., 0.), (10., 10.), (0., 10.)]),
            vec![LineString::from(vec![
                (2., 2.),
                (2., 8.),
                (8., 8.),
                (8., 2.),
            ])],
        );
        let source = MultiPolygon::new(vec![frame]);
        // Force the fallback without depending on a particular bridge heuristic.
        let triangles = project(source.clone(), round, |_, _| None).unwrap();
        assert_eq!(triangles.len(), 8);
        assert!(triangles.iter().all(|ring| ring.len() == 3));
        use geo::BooleanOps;
        assert!(super::super::as_region(&triangles)
            .xor(&source)
            .0
            .is_empty());
    }

    #[test]
    fn projection_keeps_plain_order_and_bridges_only_the_owner() {
        // The island inside the void is an independent, clockwise polygon.
        // Keep its first vertex and winding, not just the filled area.
        let contour = |points: &[(i32, i32)]| {
            LineString::from(
                points
                    .iter()
                    .map(|&(x, y)| (f64::from(x) + 0.25, f64::from(y) - 0.125))
                    .collect::<Vec<_>>(),
            )
        };
        let frame = Polygon::new(
            contour(&[(0, 0), (10, 0), (10, 10), (0, 10)]),
            vec![contour(&[(2, 2), (8, 2), (8, 8), (2, 8)])],
        );
        let island = Polygon::new(contour(&[(6, 6), (6, 4), (4, 4), (4, 6)]), vec![]);
        let input = MultiPolygon::new(vec![frame, island]);
        let expected = vec![
            vec![
                [0, 2],
                [2, 2],
                [2, 8],
                [8, 8],
                [8, 2],
                [2, 2],
                [0, 2],
                [0, 0],
                [10, 0],
                [10, 10],
                [0, 10],
            ],
            vec![[6, 6], [6, 4], [4, 4], [4, 6]],
        ];
        assert_eq!(grid(input.clone()), expected);
        let expected_exact: Vec<Vec<_>> = expected
            .iter()
            .map(|ring| {
                ring.iter()
                    .map(|&[x, y]| [f64::from(x) + 0.25, f64::from(y) - 0.125])
                    .collect()
            })
            .collect();
        assert_eq!(exact(input), expected_exact);
    }
}
