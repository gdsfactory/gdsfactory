//! Polyline simplification.
//!
//! Ramer–Douglas–Peucker on an `f64` polyline, as gdsfactory's
//! `extrude(simplify=…)` does through shapely's `LineString.simplify`: the
//! endpoints stay, and the point farthest from the chord between a sub-path's
//! ends decides whether that sub-path splits, with the perpendicular distance
//! to the line through the ends.
//!

/// The points of `polyline` kept by Douglas-Peucker at `tolerance`, endpoints
/// always included. A tolerance of zero, a line of fewer than three points, or
/// fewer than three distinct points is returned unchanged.
#[must_use]
pub fn simplify(polyline: &[[f64; 2]], tolerance: f64) -> Vec<[f64; 2]> {
    if polyline.len() < 3 || tolerance <= 0.0 {
        return polyline.to_vec();
    }
    let mut keep = vec![false; polyline.len()];
    keep[0] = true;
    keep[polyline.len() - 1] = true;
    let mut stack = vec![(0usize, polyline.len() - 1)];
    while let Some((first, last)) = stack.pop() {
        if last <= first + 1 {
            continue;
        }
        let a = polyline[first];
        let b = polyline[last];
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let length = dx.hypot(dy);
        let mut furthest = first;
        let mut distance = 0.0f64;
        for (index, point) in polyline.iter().enumerate().take(last).skip(first + 1) {
            let offset = if length == 0.0 {
                (point[0] - a[0]).hypot(point[1] - a[1])
            } else {
                ((point[0] - a[0]) * dy - (point[1] - a[1]) * dx).abs() / length
            };
            if offset > distance {
                distance = offset;
                furthest = index;
            }
        }
        if distance > tolerance {
            keep[furthest] = true;
            stack.push((first, furthest));
            stack.push((furthest, last));
        }
    }
    polyline
        .iter()
        .zip(&keep)
        .filter(|(_, &kept)| kept)
        .map(|(point, _)| *point)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_straight_line_keeps_its_ends() {
        let points = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        assert_eq!(simplify(&points, 0.05), vec![[0.0, 0.0], [3.0, 0.0]]);
    }

    #[test]
    fn a_deviation_beyond_the_tolerance_is_kept() {
        let points = [[0.0, 0.0], [1.0, 0.1], [2.0, 0.0]];
        assert_eq!(simplify(&points, 0.05), points.to_vec());
        assert_eq!(simplify(&points, 0.2), vec![[0.0, 0.0], [2.0, 0.0]]);
    }

    #[test]
    fn endpoints_survive_and_short_inputs_pass_through() {
        let points = [
            [0.0, 0.0],
            [0.1, 0.01],
            [0.2, 0.0],
            [0.3, 0.0],
            [0.4, 0.001],
        ];
        let kept = simplify(&points, 0.05);
        assert_eq!(kept.first(), Some(&[0.0, 0.0]));
        assert_eq!(kept.last(), Some(&[0.4, 0.001]));
        assert_eq!(simplify(&points[..2], 0.05), points[..2].to_vec());
        assert_eq!(simplify(&points, 0.0), points.to_vec());
    }
}
