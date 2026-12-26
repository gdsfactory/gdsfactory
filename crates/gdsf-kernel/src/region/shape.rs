//! Pair tests between polygons that skip geometry far from the other polygon.
//!
//! A pair interacts when its interiors overlap or its boundaries touch.
//! Everything left out here lies outside the
//! box shared by the two polygons, so the answer is unchanged. What changes is
//! the cost: a polygon with many holes or edges is probed only near the other
//! polygon, and a list of polygons is probed only where boxes overlap.

use std::cell::OnceCell;

use crate::geometry::boolean::{self, BooleanRule, FillRule};
use crate::geometry::index::BoxTree;
use crate::geometry::{Bbox, Edge, PointLocation, Polygon, SegmentRelation, Vec2};

/// Polygons with fewer edges, or fewer holes, than this are scanned linearly.
const INDEX_MIN: usize = 32;

fn intersection(a: Bbox, b: Bbox) -> Bbox {
    Bbox {
        min: Vec2::new(a.min.x.max(b.min.x), a.min.y.max(b.min.y)),
        max: Vec2::new(a.max.x.min(b.max.x), a.max.y.min(b.max.y)),
    }
}

/// Every edge of a polygon with an index over their boxes.
struct EdgeIndex {
    edges: Vec<Edge>,
    tree: BoxTree,
}

/// A polygon together with the boxes and indexes that pair tests use.
pub(super) struct Shape<'a> {
    polygon: &'a Polygon,
    bbox: Bbox,
    hole_boxes: Vec<Bbox>,
    edge_count: usize,
    hole_tree: OnceCell<BoxTree>,
    edge_index: OnceCell<EdgeIndex>,
}

impl<'a> Shape<'a> {
    pub(super) fn new(polygon: &'a Polygon) -> Self {
        let hole_boxes: Vec<Bbox> = polygon
            .holes
            .iter()
            .map(|hole| Bbox::from_points(hole.iter().copied()))
            .collect();
        let outer = Bbox::from_points(polygon.outer.iter().copied());
        let edge_count = polygon.contours().map(|contour| contour.len()).sum();
        // The outer contour bounds every hole of a valid polygon, but the
        // bound is cheap to keep exact for any input.
        let bbox = hole_boxes.iter().fold(outer, |acc, hole| acc.union(*hole));
        Self {
            polygon,
            bbox,
            hole_boxes,
            edge_count,
            hole_tree: OnceCell::new(),
            edge_index: OnceCell::new(),
        }
    }

    pub(super) fn bbox(&self) -> Bbox {
        self.bbox
    }

    /// The polygon's own classification of `point`, looking only at holes
    /// whose box holds the point.
    fn locate(&self, point: Vec2) -> PointLocation {
        use crate::geometry::point_in_ring;
        if !self.bbox.contains(point) {
            return PointLocation::Outside;
        }
        match point_in_ring(&self.polygon.outer.0, point) {
            PointLocation::Inside => {}
            other => return other,
        }
        let mut candidates: Vec<usize> = Vec::new();
        if self.hole_boxes.len() < INDEX_MIN {
            candidates
                .extend((0..self.hole_boxes.len()).filter(|&i| self.hole_boxes[i].contains(point)));
        } else {
            let tree = self
                .hole_tree
                .get_or_init(|| BoxTree::new(self.hole_boxes.iter().copied()));
            let probe = Bbox {
                min: point,
                max: point,
            };
            tree.query(probe, |id| candidates.push(id as usize));
            candidates.sort_unstable();
        }
        for index in candidates {
            match point_in_ring(&self.polygon.holes[index].0, point) {
                PointLocation::Inside => return PointLocation::Outside,
                PointLocation::Boundary => return PointLocation::Boundary,
                PointLocation::Outside => {}
            }
        }
        PointLocation::Inside
    }

    /// Calls `visit` with every edge whose box overlaps `window` until it
    /// returns `true`, and reports whether it did.
    fn any_edge_near(&self, window: Bbox, mut visit: impl FnMut(Edge) -> bool) -> bool {
        if self.edge_count < INDEX_MIN {
            return self
                .polygon
                .contours()
                .flat_map(|contour| contour.edges())
                .filter(|edge| edge.bounding_box().overlaps(&window))
                .any(visit);
        }
        let index = self.edge_index.get_or_init(|| {
            let edges: Vec<Edge> = self
                .polygon
                .contours()
                .flat_map(|contour| contour.edges())
                .collect();
            let tree = BoxTree::new(edges.iter().map(|edge| edge.bounding_box()));
            EdgeIndex { edges, tree }
        });
        let mut found = false;
        index.tree.query(window, |id| {
            if !found {
                found = visit(index.edges[id as usize]);
            }
        });
        found
    }

    /// The polygon without the holes that lie outside `window`. Such a hole
    /// cannot change the part of any Boolean result inside `window`.
    fn restricted(&self, window: Bbox) -> std::borrow::Cow<'a, Polygon> {
        if self.hole_boxes.iter().all(|hole| hole.overlaps(&window)) {
            return std::borrow::Cow::Borrowed(self.polygon);
        }
        let holes = self
            .polygon
            .holes
            .iter()
            .zip(&self.hole_boxes)
            .filter(|(_, bbox)| bbox.overlaps(&window))
            .map(|(hole, _)| hole.clone())
            .collect();
        std::borrow::Cow::Owned(Polygon::new(self.polygon.outer.clone(), holes))
    }
}

/// Whether the interiors of `a` and `b` share area.
fn overlap(a: &Shape<'_>, b: &Shape<'_>, window: Bbox) -> bool {
    if window.min.x == window.max.x || window.min.y == window.max.y {
        return false;
    }
    for (x, y) in [(a, b), (b, a)] {
        if x.any_edge_near(window, |edge| {
            window.contains(edge.start) && y.locate(edge.start) == PointLocation::Inside
        }) {
            return true;
        }
    }
    let mut boundary_overlap = false;
    let crossed = a.any_edge_near(window, |ea| {
        b.any_edge_near(ea.bounding_box(), |eb| match ea.segments_relation(eb) {
            SegmentRelation::Cross => true,
            // Even without a shared edge, all vertices of an inscribed
            // polygon can lie on the other boundary.
            SegmentRelation::Overlap(_) | SegmentRelation::Touch(_) => {
                boundary_overlap = true;
                false
            }
            _ => false,
        })
    });
    if crossed {
        return true;
    }
    if boundary_overlap {
        let clipped = boolean::boolean(
            std::slice::from_ref(a.restricted(window).as_ref()),
            std::slice::from_ref(b.restricted(window).as_ref()),
            BooleanRule::Intersection,
            FillRule::NonZero,
        );
        return clipped.iter().any(|polygon| polygon.signed_area2() != 0);
    }
    false
}

/// Whether the interiors overlap or the boundaries touch.
pub(super) fn interact(a: &Shape<'_>, b: &Shape<'_>) -> bool {
    if !a.bbox.overlaps(&b.bbox) {
        return false;
    }
    let window = intersection(a.bbox, b.bbox);
    overlap(a, b, window) || touch(a, b, window)
}

fn touch(a: &Shape<'_>, b: &Shape<'_>, window: Bbox) -> bool {
    a.any_edge_near(window, |ea| {
        b.any_edge_near(ea.bounding_box(), |eb| {
            ea.segments_relation(eb) != SegmentRelation::Disjoint
        })
    })
}

/// Whether the interiors of `a` and `b` share area.
fn overlap_pair(a: &Shape<'_>, b: &Shape<'_>) -> bool {
    a.bbox.overlaps(&b.bbox) && overlap(a, b, intersection(a.bbox, b.bbox))
}

/// Whether `a` lies completely inside `b`, boundary contact allowed.
fn inside_pair(a: &Shape<'_>, b: &Shape<'_>) -> bool {
    if !b.bbox.contains(a.bbox.min) || !b.bbox.contains(a.bbox.max) {
        return false;
    }
    if b.polygon.holes.is_empty() && b.polygon.outer.len() == 4 && b.polygon.is_box() {
        return true;
    }
    if a.polygon.contours().any(|contour| {
        contour
            .iter()
            .any(|&p| b.locate(p) == PointLocation::Outside)
    }) {
        return false;
    }
    if b.any_edge_near(a.bbox, |edge| a.locate(edge.start) == PointLocation::Inside) {
        return false;
    }
    let mut contact = false;
    let crossed = a.polygon.contours().any(|contour| {
        contour.edges().any(|ea| {
            b.any_edge_near(ea.bounding_box(), |eb| match ea.segments_relation(eb) {
                SegmentRelation::Cross => true,
                SegmentRelation::Disjoint => false,
                _ => {
                    contact = true;
                    false
                }
            })
        })
    });
    if crossed {
        return false;
    }
    // A query exactly filling a hole has only boundary vertices and no
    // crossing. Only in the ambiguous contact case pay for a difference.
    !contact
        || boolean::difference(
            std::slice::from_ref(a.polygon),
            std::slice::from_ref(b.restricted(a.bbox).as_ref()),
            FillRule::NonZero,
        )
        .is_empty()
}

/// The pair relation a count is taken over.
#[derive(Clone, Copy)]
pub(super) enum Relation {
    /// Interiors overlap or boundaries touch.
    Interact,
    /// Interiors share area.
    Overlap,
}

/// A fixed list of polygons that selectors test a query polygon against,
/// looking only at those whose boxes can matter.
pub(super) struct PolygonIndex<'a> {
    shapes: Vec<Shape<'a>>,
    tree: BoxTree,
}

impl<'a> PolygonIndex<'a> {
    pub(super) fn new(polygons: &'a [Polygon]) -> Self {
        let shapes: Vec<Shape<'a>> = polygons.iter().map(Shape::new).collect();
        let tree = BoxTree::new(shapes.iter().map(Shape::bbox));
        Self { shapes, tree }
    }

    /// The number of indexed polygons in `relation` with `polygon`, counting
    /// no further than `cap`.
    pub(super) fn count(&self, polygon: &Polygon, cap: usize, relation: Relation) -> usize {
        if cap == 0 {
            return 0;
        }
        let bbox = polygon.bounding_box();
        if !self.tree.any_overlap(bbox) {
            return 0;
        }
        let shape = Shape::new(polygon);
        let mut count = 0;
        self.tree.query_while(shape.bbox, |id| {
            let other = &self.shapes[id as usize];
            let related = match relation {
                Relation::Interact => interact(&shape, other),
                Relation::Overlap => overlap_pair(&shape, other),
            };
            if related {
                count += 1;
            }
            count >= cap
        });
        count
    }

    /// Whether `polygon` is completely inside one indexed polygon.
    pub(super) fn contains(&self, polygon: &Polygon) -> bool {
        let shape = Shape::new(polygon);
        self.tree.query_while(shape.bbox, |id| {
            inside_pair(&shape, &self.shapes[id as usize])
        })
    }

    /// How many indexed polygons `polygon` completely covers, or `None` if
    /// one of them overlaps it without being covered.
    pub(super) fn covered_count(&self, polygon: &Polygon) -> Option<usize> {
        let shape = Shape::new(polygon);
        let mut count = 0;
        let mut partial = false;
        self.tree.query_while(shape.bbox, |id| {
            let other = &self.shapes[id as usize];
            if inside_pair(other, &shape) {
                count += 1;
            } else if overlap_pair(&shape, other) {
                partial = true;
            }
            partial
        });
        (!partial).then_some(count)
    }
}
