//! Whole-island filters. Neither clipping nor a positive-area test can
//! distinguish disjoint islands from a contact at just one corner.

use geo::{BoundingRect, Intersects, MultiPolygon, Polygon, Relate};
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

type Index = RTree<GeomWithData<Rectangle<[f64; 2]>, usize>>;

fn index(polygons: &[Polygon]) -> Index {
    Index::bulk_load(
        polygons
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let rect = p.bounding_rect()?;
                Some(GeomWithData::new(
                    Rectangle::from_corners(rect.min().into(), rect.max().into()),
                    i,
                ))
            })
            .collect(),
    )
}

/// Both operands arrive normalized (`as_region` / `operand`), even a single
/// ring: a bridge must already be an interior contour, not a zero-width strip
/// that could make a false contact.
pub(super) fn select(
    a: MultiPolygon<f64>,
    b: MultiPolygon<f64>,
    relation: Relation,
    invert: bool,
) -> MultiPolygon<f64> {
    let subjects = a.0;
    let mask = b.0;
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
            let Some(rect) = p.bounding_rect() else {
                continue;
            };
            let bounds = AABB::from_corners(rect.min().into(), rect.max().into());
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
                    Relation::Overlapping => {
                        let matrix = p.relate(q);
                        matrix.is_intersects() && !matrix.is_touches()
                    }
                    Relation::Inside => p.relate(q).is_coveredby(),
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
    // Keep the overlay order independent of the spatial index traversal.
    MultiPolygon::new(
        subjects
            .into_iter()
            .zip(selected)
            .filter_map(|(p, keep)| keep.then_some(p))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::super::{combine, Op};
    use super::*;

    #[test]
    fn crossing_strips_overlap_without_a_vertex_inside() {
        let a = vec![[0, 4], [10, 4], [10, 6], [0, 6]];
        let b = vec![[4, 0], [6, 0], [6, 10], [4, 10]];
        let op = Op::Select {
            relation: Relation::Overlapping,
            invert: false,
        };
        let picked = combine(&[a], &[b], op);
        assert_eq!(picked.len(), 1);
        assert!(picked[0].contains(&[10, 6]));
    }
}
