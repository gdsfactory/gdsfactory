//! Bridge a rectangular plate with disjoint rectangular holes in O(h log h).
//! The general linker repeatedly scans and splices the growing contour. Here
//! every leftward ray lands on the plate or the right edge of a hole, so
//! we can plan the bridges first and emit the identical contour in one pass.

use std::collections::BTreeSet;

struct Rect<T> {
    left: T,
    bottom: T,
    right: T,
    top: T,
}

fn rectangle<T: Copy + PartialOrd>(ring: &[[T; 2]]) -> Option<Rect<T>> {
    let [a, b, c, d] = ring else { return None };
    if !((a[0] == b[0] && b[1] == c[1] && c[0] == d[0] && d[1] == a[1])
        || (a[1] == b[1] && b[0] == c[0] && c[1] == d[1] && d[0] == a[0]))
    {
        return None;
    }
    let bounds = |x, y| if x < y { (x, y) } else { (y, x) };
    let (left, right) = bounds(a[0], c[0]);
    let (bottom, top) = bounds(a[1], c[1]);
    (left < right && bottom < top).then_some(Rect {
        left,
        bottom,
        right,
        top,
    })
}

/// `exterior` already has positive winding. Fall back to the general
/// linker on contacts, overlaps, or a non-rectangular contour.
pub(super) fn link<T: Copy + PartialOrd + Into<f64>>(
    exterior: &[[T; 2]],
    holes: &[Vec<[T; 2]>],
) -> Option<Vec<[T; 2]>> {
    let plate = rectangle(exterior)?;
    let mut rects = holes
        .iter()
        .map(|h| rectangle(h))
        .collect::<Option<Vec<_>>>()?;
    // Use indices in x order as keys, including for floating-point vertices.
    rects.sort_unstable_by(|a, b| a.right.into().total_cmp(&b.right.into()));
    let mut events = Vec::with_capacity(2 * rects.len());
    for (id, r) in rects.iter().enumerate() {
        if !(plate.left < r.left
            && r.right < plate.right
            && plate.bottom < r.bottom
            && r.top < plate.top)
        {
            return None;
        }
        events.push((r.bottom, false, id));
        events.push((r.top, true, id));
    }
    // At equal y, visit lower corners left to right before retiring upper
    // corners. A contact must not silently turn into a zero-length bridge.
    events.sort_unstable_by(|a, b| {
        a.0.into()
            .total_cmp(&b.0.into())
            .then(a.1.cmp(&b.1))
            .then(a.2.cmp(&b.2))
    });
    let root = rects.len();
    let mut children = vec![Vec::new(); root + 1];
    let mut active = BTreeSet::<usize>::new();
    for (_, end, id) in events {
        if end {
            active.remove(&id);
            continue;
        }
        let r = &rects[id];
        if let Some(&next) = active.range(id..).next() {
            if rects[next].left <= r.right {
                return None;
            }
        }
        let parent = active.range(..id).next_back().copied().unwrap_or(root);
        if parent != root && (rects[parent].right >= r.left || rects[parent].top == r.bottom) {
            return None;
        }
        children[parent].push(id);
        active.insert(id);
    }

    // The plate's left edge and every hole's right edge run downwards.
    // Pop children in descending y. A long row forms a deep chain, so
    // use an explicit stack rather than recursive calls.
    let split = exterior
        .iter()
        .position(|p| *p == [plate.left, plate.bottom])?;
    let mut path = Vec::with_capacity(4 + 7 * root);
    path.extend_from_slice(&exterior[..split]);
    let mut stack: Vec<_> = children[root]
        .iter()
        .map(|&i| (i, plate.left, false))
        .collect();
    while let Some((id, x, returning)) = stack.pop() {
        let r = &rects[id];
        if returning {
            // Preserve the repeated corner where a return bridge ends
            // exactly on the original edge's endpoint.
            path.extend([[r.right, r.bottom], [r.left, r.bottom], [x, r.bottom]]);
        } else {
            path.extend([
                [x, r.bottom],
                [r.left, r.bottom],
                [r.left, r.top],
                [r.right, r.top],
            ]);
            stack.push((id, x, true));
            stack.extend(children[id].iter().map(|&i| (i, r.right, false)));
        }
    }
    path.extend_from_slice(&exterior[split..]);
    Some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, u: i32, v: i32) -> Vec<[i32; 2]> {
        vec![[x, y], [u, y], [u, v], [x, v]]
    }

    #[test]
    fn sweep_emits_the_same_contour_as_the_general_linker() {
        let mut plate = rect(-20, -10, 60, 90);
        // Two holes attach at different heights to the right edge of
        // the tall hole. Two more attach in a chain at the same height.
        let mut holes = vec![
            rect(-12, -1, -8, 50),
            rect(1, 5, 12, 10),
            rect(3, 32, 22, 40),
            rect(30, 5, 36, 8),
            rect(39, 5, 51, 14),
            rect(10, 55, 12, 75),
        ];
        for i in 0..4 {
            plate.rotate_left(1);
            holes.reverse();
            holes[i].reverse();
            let linked = link(&plate, &holes).unwrap();
            assert_eq!(
                linked,
                super::super::link_holes_general(plate.clone(), &holes).unwrap()
            );

            let scale = |r: &Vec<[i32; 2]>| {
                r.iter()
                    .map(|p| p.map(|n| f64::from(n) / 8.))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                link(&scale(&plate), &holes.iter().map(scale).collect::<Vec<_>>()).unwrap(),
                scale(&linked)
            );
        }
    }

    #[test]
    fn staggered_perforations_preserve_bridge_order() {
        let plate = rect(0, 0, 200, 200);
        for phase in 0..24 {
            let mut holes = Vec::new();
            for x in 0..8 {
                for row in 0..6 {
                    let y = 1 + row * 30 + (x * (phase + 1) + row * 3) % 9;
                    holes.push(rect(1 + x * 20, y, 14 + x * 20, y + 12));
                }
            }
            assert_eq!(
                link(&plate, &holes).unwrap(),
                super::super::link_holes_general(plate.clone(), &holes).unwrap()
            );
        }
    }

    #[test]
    fn other_topologies_fall_back() {
        let plate = rect(0, 0, 10, 10);
        let a = rect(1, 1, 6, 6);
        for b in [
            rect(3, 2, 8, 7),
            rect(6, 3, 8, 4),
            rect(7, 0, 8, 9),
            vec![[7, 2], [8, 2], [8, 4]],
        ] {
            assert!(link(&plate, &[a.clone(), b]).is_none());
        }
    }

    #[test]
    fn a_long_chain_does_not_use_the_call_stack() {
        let n = 10_000;
        let holes: Vec<_> = (0..n).map(|i| rect(3 * i + 1, 1, 3 * i + 2, 2)).collect();
        let plate = rect(0, 0, n * 3, 3);
        let path = link(&plate, &holes).unwrap();
        assert_eq!(path.len(), 4 + 7 * holes.len());
    }
}
