//! Reserved cardinal approaches and shared centerline geometry.

use serde::{Deserialize, Serialize};

/// An outward direction from a junction into one incident edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cardinal {
    North,
    East,
    South,
    West,
}

impl Cardinal {
    pub const ALL: [Self; 4] = [Self::North, Self::East, Self::South, Self::West];

    pub fn angle(self) -> f64 {
        match self {
            Self::North => 90.,
            Self::East => 0.,
            Self::South => 270.,
            Self::West => 180.,
        }
    }

    pub fn vector(self) -> [i32; 2] {
        match self {
            Self::North => [0, 1],
            Self::East => [1, 0],
            Self::South => [0, -1],
            Self::West => [-1, 0],
        }
    }

    /// A nonzero cardinal ray; diagonals and zero-length legs have no access direction.
    pub fn between(a: [i32; 2], b: [i32; 2]) -> Option<Self> {
        match (b[0].cmp(&a[0]), b[1].cmp(&a[1])) {
            (std::cmp::Ordering::Equal, std::cmp::Ordering::Greater) => Some(Self::North),
            (std::cmp::Ordering::Greater, std::cmp::Ordering::Equal) => Some(Self::East),
            (std::cmp::Ordering::Equal, std::cmp::Ordering::Less) => Some(Self::South),
            (std::cmp::Ordering::Less, std::cmp::Ordering::Equal) => Some(Self::West),
            _ => None,
        }
    }

    pub fn from_angle(angle: f64) -> Option<Self> {
        Self::ALL.into_iter().find(|direction| {
            let difference = (angle - direction.angle()).rem_euclid(360.);
            difference.min(360. - difference) < 1e-6
        })
    }
}

pub fn approaches(spine: &[[i32; 2]], from: Option<Cardinal>, to: Option<Cardinal>) -> bool {
    spine.len() >= 2
        && from.is_none_or(|direction| Cardinal::between(spine[0], spine[1]) == Some(direction))
        && to.is_none_or(|direction| {
            Cardinal::between(spine[spine.len() - 1], spine[spine.len() - 2]) == Some(direction)
        })
}

/// Short deterministic local connection. Signed endpoint rays survive simplification.
/// All authored interior points are handled by the caller, outside this repair.
fn connection(
    a: [i32; 2],
    b: [i32; 2],
    from: Option<Cardinal>,
    to: Option<Cardinal>,
) -> Option<Vec<[i32; 2]>> {
    let span = (i64::from(a[0]) - i64::from(b[0]))
        .abs()
        .max((i64::from(a[1]) - i64::from(b[1])).abs());
    let step = (span / 4).max(1).min(i64::from(i32::MAX)) as i32;
    let offset = |at: [i32; 2], direction: Option<Cardinal>| -> Option<[i32; 2]> {
        let v = direction.map_or([0, 0], Cardinal::vector);
        Some([
            at[0].checked_add(v[0] * step)?,
            at[1].checked_add(v[1] * step)?,
        ])
    };
    let (start, end) = (offset(a, from)?, offset(b, to)?);
    let mut middles = vec![vec![], vec![[end[0], start[1]]], vec![[start[0], end[1]]]];
    for axis in 0..2 {
        for lane in [
            start[axis].min(end[axis]).checked_sub(step),
            start[axis].max(end[axis]).checked_add(step),
        ]
        .into_iter()
        .flatten()
        {
            let (mut p, mut q) = (start, end);
            p[axis] = lane;
            q[axis] = lane;
            middles.push(vec![p, q]);
        }
    }
    let mut candidates = Vec::new();
    for middle in middles {
        let path = crate::routing::simplify_spine(&[vec![a, start], middle, vec![end, b]].concat());
        if approaches(&path, from, to)
            && path
                .windows(2)
                .all(|pair| Cardinal::between(pair[0], pair[1]).is_some())
            && simple(&path)
        {
            candidates.push(path);
        }
    }
    candidates.sort_by(|a, b| {
        length(a)
            .total_cmp(&length(b))
            .then(a.len().cmp(&b.len()))
            .then(a.cmp(b))
    });
    candidates.into_iter().next()
}

pub fn length(spine: &[[i32; 2]]) -> f64 {
    spine
        .windows(2)
        .map(|p| {
            (f64::from(p[1][0]) - f64::from(p[0][0])).hypot(f64::from(p[1][1]) - f64::from(p[0][1]))
        })
        .sum()
}

/// Preserve the old path if valid; otherwise repair only connections to authored interiors.
pub fn repair(
    original: Vec<[i32; 2]>,
    from: [i32; 2],
    to: [i32; 2],
    interiors: &[[i32; 2]],
    from_direction: Option<Cardinal>,
    to_direction: Option<Cardinal>,
) -> Option<Vec<[i32; 2]>> {
    if approaches(&original, from_direction, to_direction) {
        return Some(original);
    }
    if interiors.is_empty() {
        return connection(from, to, from_direction, to_direction);
    }
    let mut path = if from_direction.is_some() {
        connection(from, interiors[0], from_direction, None)?
    } else {
        vec![from, interiors[0]]
    };
    path.extend_from_slice(&interiors[1..]);
    let end = if to_direction.is_some() {
        connection(*interiors.last()?, to, None, to_direction)?
    } else {
        vec![*interiors.last()?, to]
    };
    path.extend_from_slice(&end[1..]);
    let path = crate::routing::simplify_spine(&path);
    approaches(&path, from_direction, to_direction).then_some(path)
}

/// Exact rational coordinates, normalized so segment-boundary hits deduplicate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Crossing(pub [(i128, i128); 2]);

impl Crossing {
    pub fn at(point: [i32; 2]) -> Self {
        Self(point.map(|v| (i128::from(v), 1)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Contact {
    Point(Crossing),
    Overlap,
}

/// Centerline intersection, including diagonals; no floating point epsilon or box counting.
pub fn contact(a: [i32; 2], b: [i32; 2], c: [i32; 2], d: [i32; 2]) -> Option<Contact> {
    let sub = |a: [i32; 2], b: [i32; 2]| {
        [
            i128::from(a[0]) - i128::from(b[0]),
            i128::from(a[1]) - i128::from(b[1]),
        ]
    };
    let cross = |a: [i128; 2], b: [i128; 2]| a[0] * b[1] - a[1] * b[0];
    let (r, s, q) = (sub(b, a), sub(d, c), sub(c, a));
    if a == b {
        return (cross(sub(a, c), s) == 0
            && (0..2)
                .all(|axis| (c[axis].min(d[axis])..=c[axis].max(d[axis])).contains(&a[axis])))
        .then_some(Contact::Point(Crossing::at(a)));
    }
    if c == d {
        return contact(c, d, a, b);
    }
    let denom = cross(r, s);
    if denom == 0 {
        if cross(q, r) != 0 {
            return None;
        }
        let axis = usize::from(r[0] == 0);
        let low = a[axis].min(b[axis]).max(c[axis].min(d[axis]));
        let high = a[axis].max(b[axis]).min(c[axis].max(d[axis]));
        if low > high {
            return None;
        }
        if low < high {
            return Some(Contact::Overlap);
        }
        return [a, b, c, d]
            .into_iter()
            .find(|p| p[axis] == low)
            .map(|p| Contact::Point(Crossing::at(p)));
    }
    let (t, u) = (cross(q, s), cross(q, r));
    let within = |n: i128| {
        if denom > 0 {
            (0..=denom).contains(&n)
        } else {
            (denom..=0).contains(&n)
        }
    };
    if !within(t) || !within(u) {
        return None;
    }
    let rational = |mut n: i128, mut d: i128| {
        if d < 0 {
            n = -n;
            d = -d;
        }
        let (mut a, mut b) = (n.abs(), d);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        (n / a, d / a)
    };
    Some(Contact::Point(Crossing([0, 1].map(|axis| {
        rational(i128::from(a[axis]) * denom + r[axis] * t, denom)
    }))))
}

pub fn simple(spine: &[[i32; 2]]) -> bool {
    for (i, a) in spine.windows(2).enumerate() {
        for (j, b) in spine.windows(2).enumerate().skip(i + 1) {
            match contact(a[0], a[1], b[0], b[1]) {
                None => {}
                Some(Contact::Point(_)) if j == i + 1 => {}
                _ => return false,
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intersections_are_exact_and_distinguish_overlap_and_point_contacts() {
        assert_eq!(
            contact([0, 0], [3, 3], [0, 1], [3, 0]),
            Some(Contact::Point(Crossing([(3, 4), (3, 4)])))
        );
        assert_eq!(
            contact([0, 0], [10, 0], [5, 0], [20, 0]),
            Some(Contact::Overlap)
        );
        assert_eq!(
            contact([0, 0], [10, 0], [10, 0], [20, 0]),
            Some(Contact::Point(Crossing::at([10, 0])))
        );
        assert_eq!(contact([0, 0], [0, 0], [2, -1], [2, 1]), None);
        assert_eq!(
            contact([0, 0], [0, 0], [-1, 0], [1, 0]),
            Some(Contact::Point(Crossing::at([0, 0])))
        );
        assert_eq!(
            contact([i32::MIN, 0], [i32::MAX, 0], [0, i32::MIN], [0, i32::MAX]),
            Some(Contact::Point(Crossing::at([0, 0])))
        );
    }

    #[test]
    fn local_repair_respects_signed_rays_even_when_the_other_end_moves_behind_them() {
        for direction in Cardinal::ALL {
            let end = [100, 50];
            let original = vec![[0, 0], end];
            let path =
                repair(original, [0, 0], end, &[], Some(direction), Some(direction)).unwrap();
            assert!(approaches(&path, Some(direction), Some(direction)));
            assert!(simple(&path));
        }
    }
}
