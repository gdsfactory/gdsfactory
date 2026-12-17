//! Whole-island filters. Neither clipping nor a positive-area test can
//! distinguish disjoint islands from a contact at just one corner.

use crate::{boolean::grid, Contours};
use i_overlay::{core::relate::IntRelate, i_shape::int::shape::IntShape};
use rstar::{
    primitives::{GeomWithData, Rectangle},
    RTree, AABB,
};

/// A spatial test against the filled region of the right operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Relation {
    /// Share any point, including an edge or corner.
    Interacting,
    /// Share area, including containment or equality.
    Overlapping,
    /// Entirely covered, including coincident boundaries.
    Inside,
}

// Use the working coordinates, not rounded DBU previews. A product of
// two full-range extents needs more than 64 bits in the spatial index.
type Index = RTree<GeomWithData<Rectangle<[i128; 2]>, usize>>;
fn envelope(p: &IntShape<i64>) -> AABB<[i128; 2]> {
    use rstar::Envelope;
    let mut bounds = AABB::new_empty();
    for v in &p[0] {
        bounds.merge(&AABB::from_point([i128::from(v.x), i128::from(v.y)]));
    }
    bounds
}
fn index(polygons: &[IntShape<i64>]) -> Index {
    Index::bulk_load(
        polygons
            .iter()
            .enumerate()
            .map(|(i, p)| GeomWithData::new(Rectangle::from_aabb(envelope(p)), i))
            .collect(),
    )
}

/// Return complete connected islands of `source` matching a spatial
/// relation to `mask`. Inversion applies to each island as a whole.
#[must_use]
pub fn select_polygons(
    source: &[Contours],
    mask: &[Contours],
    relation: Relation,
    invert: bool,
) -> Vec<Contours> {
    // Normalize independently: a retraced bridge is not a contact and
    // abutting mask polygons can jointly cover a single source polygon.
    let subjects = grid::union(&grid::operand(source));
    let mask = grid::union(&grid::operand(mask));
    let masks = index(&mask);
    let neighbors = index(&subjects);
    let mut seen = vec![false; subjects.len()];
    let mut selected = vec![false; subjects.len()];
    let mut island = Vec::new();
    for start in 0..subjects.len() {
        if seen[start] {
            continue;
        }
        // The overlay can return separate polygons at a point contact.
        // Classify their connected component once, including for negation.
        island.clear();
        island.push(start);
        seen[start] = true;
        let mut matches = relation == Relation::Inside;
        let mut next = 0;
        while next < island.len() {
            let p = &subjects[island[next]];
            next += 1;
            let bounds = envelope(p);
            for item in neighbors.locate_in_envelope_intersecting(bounds) {
                let i = item.data;
                if !seen[i] && p.intersects(&subjects[i]) {
                    seen[i] = true;
                    island.push(i);
                }
            }
            // A connected polygon interior can be covered by at most
            // one merged mask polygon: shared edges have been dissolved.
            let hit = masks.locate_in_envelope_intersecting(bounds).any(|item| {
                let q = &mask[item.data];
                match relation {
                    Relation::Interacting => p.intersects(q),
                    Relation::Overlapping => p.interiors_intersect(q),
                    Relation::Inside => p.within(q),
                }
            });
            if relation == Relation::Inside {
                matches &= hit;
            } else {
                matches |= hit;
            }
        }
        for &i in &island {
            selected[i] = matches != invert;
        }
    }
    // The mask cannot contribute a vertex. Use only source edges when
    // resolving half-grid ties, independent of the mask and index order.
    let kept = subjects
        .into_iter()
        .zip(selected)
        .filter_map(|(p, keep)| keep.then_some(p))
        .collect();
    grid::material(kept, source.iter().flat_map(grid::runs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_strips_overlap_without_a_vertex_inside() {
        let a = Contours::from_grid([[[0, 4], [10, 4], [10, 6], [0, 6], [0, 4]]]);
        let b = Contours::from_grid([[[4, 0], [6, 0], [6, 10], [4, 10], [4, 0]]]);
        let picked = select_polygons(&[a], &[b], Relation::Overlapping, false);
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].twice_area().abs(), 40);
    }
}
