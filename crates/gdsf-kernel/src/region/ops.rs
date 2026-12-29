//! Flat Region operations: extents, holes/hulls, shape filters, selectors and
//! integer transformations.
//!
//! These mirror the KLayout `Region` surface. The relations are exact: an
//! overlap is detected through the overlay area, and boundary contact through
//! the exact segment predicate.

use std::cmp::Ordering;

use crate::geometry::boolean::{self, BooleanRule, FillRule};
use crate::geometry::{Bbox, Contour, Edge, PointLocation, Polygon, Scalar, SegmentRelation, Vec2};

use super::shape::{PolygonIndex, Relation};
use super::Region;

fn bbox_overlap(a: Bbox, b: Bbox) -> bool {
    a.overlaps(&b)
}

fn polygon_bbox(polygon: &Polygon) -> Bbox {
    polygon.bounding_box()
}

/// Area*2 of the intersection of two single polygons.
fn overlap_area2(a: &Polygon, b: &Polygon) -> i128 {
    if !bbox_overlap(polygon_bbox(a), polygon_bbox(b)) {
        return 0;
    }
    let clipped = boolean::boolean(
        std::slice::from_ref(a),
        std::slice::from_ref(b),
        BooleanRule::Intersection,
        FillRule::NonZero,
    );
    clipped
        .iter()
        .map(|polygon| polygon.signed_area2().unsigned_abs() as i128)
        .sum()
}

fn polygons_overlap(a: &Polygon, b: &Polygon) -> bool {
    if !bbox_overlap(polygon_bbox(a), polygon_bbox(b)) {
        return false;
    }
    for contour in a.contours() {
        for point in contour.iter() {
            if b.point_in_polygon(*point) == PointLocation::Inside {
                return true;
            }
        }
    }
    for contour in b.contours() {
        for point in contour.iter() {
            if a.point_in_polygon(*point) == PointLocation::Inside {
                return true;
            }
        }
    }
    let mut boundary_overlap = false;
    for ca in a.contours() {
        for ea in ca.edges() {
            let abox = ea.bounding_box();
            for cb in b.contours() {
                for eb in cb.edges() {
                    if !abox.overlaps(&eb.bounding_box()) {
                        continue;
                    }
                    match ea.segments_relation(eb) {
                        SegmentRelation::Cross => return true,
                        SegmentRelation::Overlap(_) | SegmentRelation::Touch(_) => {
                            boundary_overlap = true
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if boundary_overlap {
        return overlap_area2(a, b) > 0;
    }
    false
}

#[cfg(test)]
fn edges_touch(a: &Polygon, b: &Polygon) -> bool {
    for ca in a.contours() {
        for ea in ca.edges() {
            let abox = ea.bounding_box();
            for cb in b.contours() {
                for eb in cb.edges() {
                    if !abox.overlaps(&eb.bounding_box()) {
                        continue;
                    }
                    if ea.segments_relation(eb) != SegmentRelation::Disjoint {
                        return true;
                    }
                }
            }
        }
    }
    false
}

#[cfg(test)]
fn polygons_interact(a: &Polygon, b: &Polygon) -> bool {
    if !bbox_overlap(polygon_bbox(a), polygon_bbox(b)) {
        return false;
    }
    if polygons_overlap(a, b) {
        return true;
    }
    edges_touch(a, b)
}

fn polygon_inside_single(a: &Polygon, b: &Polygon) -> bool {
    let abox = polygon_bbox(a);
    let bbox = polygon_bbox(b);
    if !bbox.contains(abox.min) || !bbox.contains(abox.max) {
        return false;
    }
    // Independent reference for the indexed selector, including boundaries
    // shared with an exclusion rather than the outside of a polygon.
    boolean::difference(
        std::slice::from_ref(a),
        std::slice::from_ref(b),
        FillRule::NonZero,
    )
    .is_empty()
}

/// Whether polygon `a` is completely inside one of `others`.
///
/// Resolved region components have disjoint interiors and share no edge, so
/// a positive-area polygon contained in their union is contained in a single
/// component.
fn polygon_inside(a: &Polygon, others: &[Polygon]) -> bool {
    others.iter().any(|other| polygon_inside_single(a, other))
}

/// Counts polygons of `others` completely covered by `a`, or `None` if a
/// polygon only partially overlaps `a` (KLayout's `covering` excludes an
/// operand that overlaps another polygon without covering it).
#[cfg(test)]
fn polygon_covers(a: &Polygon, others: &[Polygon]) -> Option<usize> {
    let mut count = 0;
    for other in others {
        if polygon_inside(other, std::slice::from_ref(a)) {
            count += 1;
        } else if polygons_overlap(a, other) {
            return None;
        }
    }
    Some(count)
}

#[cfg(test)]
fn polygon_overlapping_count(a: &Polygon, others: &[Polygon]) -> usize {
    let abox = polygon_bbox(a);
    others
        .iter()
        .filter(|other| bbox_overlap(abox, polygon_bbox(other)) && polygons_overlap(a, other))
        .count()
}

#[cfg(test)]
fn polygon_interacting_count(a: &Polygon, others: &[Polygon]) -> usize {
    let abox = polygon_bbox(a);
    others
        .iter()
        .filter(|other| bbox_overlap(abox, polygon_bbox(other)) && polygons_interact(a, other))
        .count()
}

/// How far `PolygonIndex::count` has to count to decide membership of the
/// range `min..=max`.
fn count_cap(min_count: usize, max_count: usize) -> usize {
    if max_count == usize::MAX {
        min_count
    } else {
        max_count + 1
    }
}

fn region_from_selected(polygons: Vec<Polygon>) -> Region {
    let mut region = Region::from_raw(polygons);
    region.set_merged_semantics(true);
    region.merged_state_reset(true);
    region
}

fn region_from_raw_effective(polygons: Vec<Polygon>) -> Region {
    Region::from_raw(polygons)
}

/// Canonical form for exact geometry membership.
fn canonical(polygon: &Polygon) -> Option<Polygon> {
    let mut polygon = polygon.normalized()?;
    polygon.holes.sort_by(compare_contours);
    Some(polygon)
}

fn compare_contours(a: &Contour, b: &Contour) -> Ordering {
    a.iter()
        .map(|point| (point.x, point.y))
        .cmp(b.iter().map(|point| (point.x, point.y)))
        .then_with(|| a.len().cmp(&b.len()))
}

fn polygon_membership(a: &Polygon, others: &[Polygon]) -> bool {
    let Some(canonical_a) = canonical(a) else {
        return others.iter().any(|b| b == a);
    };
    others.iter().any(|b| match canonical(b) {
        Some(canonical_b) => {
            canonical_a.outer == canonical_b.outer && canonical_a.holes == canonical_b.holes
        }
        None => false,
    })
}

fn transform_points(polygon: &Polygon, f: impl Fn(Vec2) -> Vec2) -> Polygon {
    Polygon::new(
        Contour(polygon.outer.0.iter().copied().map(&f).collect()),
        polygon
            .holes
            .iter()
            .map(|hole| Contour(hole.0.iter().copied().map(&f).collect()))
            .collect(),
    )
}

fn bbox_rectangle(bbox: Bbox) -> Option<Polygon> {
    if bbox.is_empty() {
        return None;
    }
    Some(Polygon::new(
        Contour(vec![
            Vec2::new(bbox.min.x, bbox.min.y),
            Vec2::new(bbox.max.x, bbox.min.y),
            Vec2::new(bbox.max.x, bbox.max.y),
            Vec2::new(bbox.min.x, bbox.max.y),
        ]),
        Vec::new(),
    ))
}

fn is_rectilinear(polygon: &Polygon) -> bool {
    polygon
        .contours()
        .flat_map(Contour::edges)
        .all(|edge| edge.start.x == edge.end.x || edge.start.y == edge.end.y)
}

fn is_rectangle(polygon: &Polygon) -> bool {
    polygon.is_box()
}

fn is_square(polygon: &Polygon) -> bool {
    if !is_rectangle(polygon) {
        return false;
    }
    let bbox = polygon.bounding_box();
    bbox.width() == bbox.height()
}

fn snap_coordinate(value: Scalar, grid: Scalar) -> Scalar {
    if grid <= 0 {
        return value;
    }
    let g = i128::from(grid);
    let v = i128::from(value);
    let q = v.div_euclid(g);
    let r = v.rem_euclid(g);
    let snapped = if r * 2 >= g { (q + 1) * g } else { q * g };
    snapped as Scalar
}

fn kla_area(polygon: &Polygon) -> i128 {
    let outer = (polygon.outer.signed_area2().unsigned_abs() / 2) as i128;
    let holes: i128 = polygon
        .holes
        .iter()
        .map(|hole| (hole.signed_area2().unsigned_abs() / 2) as i128)
        .sum();
    outer - holes
}

fn kla_perimeter(polygon: &Polygon) -> i128 {
    let outer = polygon.outer.perimeter().round() as i128;
    let holes: i128 = polygon
        .holes
        .iter()
        .map(|hole| hole.perimeter().round() as i128)
        .sum();
    outer + holes
}

impl Region {
    /// Test-only/helper hook used by selection constructors.
    pub(crate) fn merged_state_reset(&mut self, state: bool) {
        self.merged_state = state;
    }

    /// The polygons after applying merged semantics (public variant for ops).
    pub(crate) fn selected_effective(&self) -> Vec<Polygon> {
        self.each_merged().to_vec()
    }

    /// A region with each polygon replaced by its bounding box enlarged by
    /// `(dx, dy)` per side.
    pub fn extents(&self) -> Region {
        self.extents_by(0, 0)
    }

    /// Extents variant with per-side enlargement.
    pub fn extents_by(&self, dx: Scalar, dy: Scalar) -> Region {
        let mut polygons = Vec::new();
        for polygon in self.each_merged() {
            let bbox = polygon.bounding_box();
            if bbox.is_empty() {
                continue;
            }
            let enlarged = Bbox {
                min: Vec2::new(bbox.min.x - dx, bbox.min.y - dy),
                max: Vec2::new(bbox.max.x + dx, bbox.max.y + dy),
            };
            if let Some(rect) = bbox_rectangle(enlarged) {
                polygons.push(rect);
            }
        }
        region_from_raw_effective(polygons)
    }

    /// All holes of the effective polygons, as filled polygons.
    pub fn holes(&self) -> Region {
        let mut polygons = Vec::new();
        for polygon in self.each_merged() {
            for hole in &polygon.holes {
                polygons.push(Polygon::new(hole.clone(), Vec::new()));
            }
        }
        region_from_raw_effective(polygons)
    }

    /// The filled outer hull of the polygon at index `index`, if present.
    pub fn hull(&self, index: usize) -> Option<f64> {
        self.each_merged()
            .get(index)
            .map(|polygon| Polygon::new(polygon.outer.clone(), Vec::new()).area())
    }

    /// All hulls of the effective polygons, with holes removed.
    pub fn hulls(&self) -> Region {
        let polygons = self
            .each_merged()
            .iter()
            .map(|polygon| Polygon::new(polygon.outer.clone(), Vec::new()))
            .collect();
        region_from_raw_effective(polygons)
    }

    /// Polygons that are rectangles (no holes, four rectilinear corners).
    pub fn rectangles(&self) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(is_rectangle)
                .collect(),
        )
    }

    /// Polygons that are not rectangles.
    pub fn non_rectangles(&self) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| !is_rectangle(polygon))
                .collect(),
        )
    }

    /// Polygons whose edges are all horizontal or vertical.
    pub fn rectilinear(&self) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(is_rectilinear)
                .collect(),
        )
    }

    /// Polygons with at least one diagonal edge.
    pub fn non_rectilinear(&self) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| !is_rectilinear(polygon))
                .collect(),
        )
    }

    /// Axis-aligned square polygons.
    pub fn squares(&self) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(is_square)
                .collect(),
        )
    }

    /// Polygons that are not squares.
    pub fn non_squares(&self) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| !is_square(polygon))
                .collect(),
        )
    }

    /// `(rectangles, non_rectangles)`.
    pub fn split_rectangles(&self) -> (Region, Region) {
        let mut rects = Vec::new();
        let mut others = Vec::new();
        for polygon in self.selected_effective() {
            if is_rectangle(&polygon) {
                rects.push(polygon);
            } else {
                others.push(polygon);
            }
        }
        (region_from_selected(rects), region_from_selected(others))
    }

    /// `(rectilinear, non_rectilinear)`.
    pub fn split_rectilinear(&self) -> (Region, Region) {
        let mut rects = Vec::new();
        let mut others = Vec::new();
        for polygon in self.selected_effective() {
            if is_rectilinear(&polygon) {
                rects.push(polygon);
            } else {
                others.push(polygon);
            }
        }
        (region_from_selected(rects), region_from_selected(others))
    }

    /// `(squares, non_squares)`.
    pub fn split_squares(&self) -> (Region, Region) {
        let mut squares = Vec::new();
        let mut others = Vec::new();
        for polygon in self.selected_effective() {
            if is_square(&polygon) {
                squares.push(polygon);
            } else {
                others.push(polygon);
            }
        }
        (region_from_selected(squares), region_from_selected(others))
    }

    fn with_property(&self, mut predicate: impl FnMut(&Polygon) -> bool) -> Region {
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| predicate(polygon))
                .collect(),
        )
    }

    fn split_property(&self, mut predicate: impl FnMut(&Polygon) -> bool) -> (Region, Region) {
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            if predicate(&polygon) {
                yes.push(polygon);
            } else {
                no.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Filter by exact area.
    pub fn with_area(&self, area: i128) -> Region {
        self.with_property(|polygon| kla_area(polygon) == area)
    }

    /// Filter by area range: `min <= area < max`, `None` for an open bound.
    pub fn with_area_range(&self, min: Option<i128>, max: Option<i128>) -> Region {
        self.with_property(|polygon| {
            let area = kla_area(polygon);
            min.map_or(true, |m| area >= m) && max.map_or(true, |m| area < m)
        })
    }

    /// Exact-area split: `(matching, non_matching)`.
    pub fn split_with_area(&self, area: i128) -> (Region, Region) {
        self.split_property(|polygon| kla_area(polygon) == area)
    }

    /// Area-range split.
    pub fn split_with_area_range(&self, min: Option<i128>, max: Option<i128>) -> (Region, Region) {
        self.split_property(|polygon| {
            let area = kla_area(polygon);
            min.map_or(true, |m| area >= m) && max.map_or(true, |m| area < m)
        })
    }

    /// Filter by perimeter (rounded to an integer, as KLayout reports it).
    pub fn with_perimeter(&self, perimeter: i128) -> Region {
        self.with_property(|polygon| kla_perimeter(polygon) == perimeter)
    }

    /// Perimeter range split.
    pub fn with_perimeter_range(&self, min: Option<i128>, max: Option<i128>) -> Region {
        self.with_property(|polygon| {
            let p = kla_perimeter(polygon);
            min.map_or(true, |m| p >= m) && max.map_or(true, |m| p < m)
        })
    }

    /// Exact-perimeter split.
    pub fn split_with_perimeter(&self, perimeter: i128) -> (Region, Region) {
        self.split_property(|polygon| kla_perimeter(polygon) == perimeter)
    }

    /// Perimeter-range split.
    pub fn split_with_perimeter_range(
        &self,
        min: Option<i128>,
        max: Option<i128>,
    ) -> (Region, Region) {
        self.split_property(|polygon| {
            let p = polygon.perimeter().round() as i128;
            min.map_or(true, |m| p >= m) && max.map_or(true, |m| p < m)
        })
    }

    /// Whether a polygon matches a bbox dimension filter.
    fn bbox_dimension(polygon: &Polygon, which: Dimension) -> Scalar {
        let bbox = polygon.bounding_box();
        let w = bbox.width();
        let h = bbox.height();
        match which {
            Dimension::Width => w,
            Dimension::Height => h,
            Dimension::Min => w.min(h),
            Dimension::Max => w.max(h),
        }
    }

    fn with_bbox_dimension(&self, which: Dimension, value: Scalar) -> Region {
        self.with_property(|polygon| Self::bbox_dimension(polygon, which) == value)
    }

    fn with_bbox_dimension_range(
        &self,
        which: Dimension,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> Region {
        self.with_property(|polygon| {
            let v = Self::bbox_dimension(polygon, which);
            min.map_or(true, |m| v >= m) && max.map_or(true, |m| v < m)
        })
    }

    fn split_bbox_dimension(&self, which: Dimension, value: Scalar) -> (Region, Region) {
        self.split_property(|polygon| Self::bbox_dimension(polygon, which) == value)
    }

    fn split_bbox_dimension_range(
        &self,
        which: Dimension,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> (Region, Region) {
        self.split_property(|polygon| {
            let v = Self::bbox_dimension(polygon, which);
            min.map_or(true, |m| v >= m) && max.map_or(true, |m| v < m)
        })
    }

    /// Filter by bounding-box width.
    pub fn with_bbox_width(&self, width: Scalar) -> Region {
        self.with_bbox_dimension(Dimension::Width, width)
    }
    /// Filter by bounding-box width range.
    pub fn with_bbox_width_range(&self, min: Option<Scalar>, max: Option<Scalar>) -> Region {
        self.with_bbox_dimension_range(Dimension::Width, min, max)
    }
    /// Split by bounding-box width.
    pub fn split_with_bbox_width(&self, width: Scalar) -> (Region, Region) {
        self.split_bbox_dimension(Dimension::Width, width)
    }
    /// Split by bounding-box width range.
    pub fn split_with_bbox_width_range(
        &self,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> (Region, Region) {
        self.split_bbox_dimension_range(Dimension::Width, min, max)
    }
    /// Filter by bounding-box height.
    pub fn with_bbox_height(&self, height: Scalar) -> Region {
        self.with_bbox_dimension(Dimension::Height, height)
    }
    /// Filter by bounding-box height range.
    pub fn with_bbox_height_range(&self, min: Option<Scalar>, max: Option<Scalar>) -> Region {
        self.with_bbox_dimension_range(Dimension::Height, min, max)
    }
    /// Split by bounding-box height.
    pub fn split_with_bbox_height(&self, height: Scalar) -> (Region, Region) {
        self.split_bbox_dimension(Dimension::Height, height)
    }
    /// Split by bounding-box height range.
    pub fn split_with_bbox_height_range(
        &self,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> (Region, Region) {
        self.split_bbox_dimension_range(Dimension::Height, min, max)
    }
    /// Filter by smaller bounding-box dimension.
    pub fn with_bbox_min(&self, dim: Scalar) -> Region {
        self.with_bbox_dimension(Dimension::Min, dim)
    }
    /// Filter by smaller bounding-box dimension range.
    pub fn with_bbox_min_range(&self, min: Option<Scalar>, max: Option<Scalar>) -> Region {
        self.with_bbox_dimension_range(Dimension::Min, min, max)
    }
    /// Split by smaller bounding-box dimension.
    pub fn split_with_bbox_min(&self, dim: Scalar) -> (Region, Region) {
        self.split_bbox_dimension(Dimension::Min, dim)
    }
    /// Split by smaller bounding-box dimension range.
    pub fn split_with_bbox_min_range(
        &self,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> (Region, Region) {
        self.split_bbox_dimension_range(Dimension::Min, min, max)
    }
    /// Filter by larger bounding-box dimension.
    pub fn with_bbox_max(&self, dim: Scalar) -> Region {
        self.with_bbox_dimension(Dimension::Max, dim)
    }
    /// Filter by larger bounding-box dimension range.
    pub fn with_bbox_max_range(&self, min: Option<Scalar>, max: Option<Scalar>) -> Region {
        self.with_bbox_dimension_range(Dimension::Max, min, max)
    }
    /// Split by larger bounding-box dimension.
    pub fn split_with_bbox_max(&self, dim: Scalar) -> (Region, Region) {
        self.split_bbox_dimension(Dimension::Max, dim)
    }
    /// Split by larger bounding-box dimension range.
    pub fn split_with_bbox_max_range(
        &self,
        min: Option<Scalar>,
        max: Option<Scalar>,
    ) -> (Region, Region) {
        self.split_bbox_dimension_range(Dimension::Max, min, max)
    }

    fn area_ratio(polygon: &Polygon) -> f64 {
        let bbox = polygon.bounding_box();
        let bbox_area = bbox.width() as f64 * bbox.height() as f64;
        let area = polygon.area();
        if area == 0.0 {
            0.0
        } else {
            bbox_area / area
        }
    }

    pub fn bbox_aspect_ratio(polygon: &Polygon) -> f64 {
        let bbox = polygon.bounding_box();
        let w = bbox.width() as f64;
        let h = bbox.height() as f64;
        if w == 0.0 && h == 0.0 {
            0.0
        } else {
            w.max(h) / w.min(h)
        }
    }

    pub fn relative_height(polygon: &Polygon) -> f64 {
        let bbox = polygon.bounding_box();
        let w = bbox.width() as f64;
        if w == 0.0 {
            0.0
        } else {
            bbox.height() as f64 / w
        }
    }

    /// Filter by area ratio (bbox area / polygon area).
    pub fn with_area_ratio(&self, ratio: f64) -> Region {
        self.with_property(|p| (Self::area_ratio(p) - ratio).abs() < f64::EPSILON)
    }
    /// Filter by area ratio range.
    pub fn with_area_ratio_range(
        &self,
        min: Option<f64>,
        max: Option<f64>,
        min_included: bool,
        max_included: bool,
    ) -> Region {
        self.with_property(|p| {
            let r = Self::area_ratio(p);
            min.map_or(true, |m| if min_included { r >= m } else { r > m })
                && max.map_or(true, |m| if max_included { r <= m } else { r < m })
        })
    }
    /// Split by area ratio.
    pub fn split_with_area_ratio(&self, ratio: f64) -> (Region, Region) {
        self.split_property(|p| (Self::area_ratio(p) - ratio).abs() < f64::EPSILON)
    }
    /// Split by area ratio range.
    pub fn split_with_area_ratio_range(
        &self,
        min: Option<f64>,
        max: Option<f64>,
        min_included: bool,
        max_included: bool,
    ) -> (Region, Region) {
        self.split_property(|p| {
            let r = Self::area_ratio(p);
            min.map_or(true, |m| if min_included { r >= m } else { r > m })
                && max.map_or(true, |m| if max_included { r <= m } else { r < m })
        })
    }

    pub fn with_bbox_aspect_ratio(&self, ratio: f64) -> Region {
        self.with_property(|p| (Self::bbox_aspect_ratio(p) - ratio).abs() < f64::EPSILON)
    }
    pub fn with_bbox_aspect_ratio_range(
        &self,
        min: Option<f64>,
        max: Option<f64>,
        min_included: bool,
        max_included: bool,
    ) -> Region {
        self.with_property(|p| {
            let r = Self::bbox_aspect_ratio(p);
            min.map_or(true, |m| if min_included { r >= m } else { r > m })
                && max.map_or(true, |m| if max_included { r <= m } else { r < m })
        })
    }
    pub fn split_with_bbox_aspect_ratio(&self, ratio: f64) -> (Region, Region) {
        self.split_property(|p| (Self::bbox_aspect_ratio(p) - ratio).abs() < f64::EPSILON)
    }
    pub fn split_with_bbox_aspect_ratio_range(
        &self,
        min: Option<f64>,
        max: Option<f64>,
        min_included: bool,
        max_included: bool,
    ) -> (Region, Region) {
        self.split_property(|p| {
            let r = Self::bbox_aspect_ratio(p);
            min.map_or(true, |m| if min_included { r >= m } else { r > m })
                && max.map_or(true, |m| if max_included { r <= m } else { r < m })
        })
    }

    pub fn with_relative_height(&self, ratio: f64) -> Region {
        self.with_property(|p| (Self::relative_height(p) - ratio).abs() < f64::EPSILON)
    }
    pub fn with_relative_height_range(
        &self,
        min: Option<f64>,
        max: Option<f64>,
        min_included: bool,
        max_included: bool,
    ) -> Region {
        self.with_property(|p| {
            let r = Self::relative_height(p);
            min.map_or(true, |m| if min_included { r >= m } else { r > m })
                && max.map_or(true, |m| if max_included { r <= m } else { r < m })
        })
    }
    pub fn split_with_relative_height(&self, ratio: f64) -> (Region, Region) {
        self.split_property(|p| (Self::relative_height(p) - ratio).abs() < f64::EPSILON)
    }
    pub fn split_with_relative_height_range(
        &self,
        min: Option<f64>,
        max: Option<f64>,
        min_included: bool,
        max_included: bool,
    ) -> (Region, Region) {
        self.split_property(|p| {
            let r = Self::relative_height(p);
            min.map_or(true, |m| if min_included { r >= m } else { r > m })
                && max.map_or(true, |m| if max_included { r <= m } else { r < m })
        })
    }

    /// Filter by number of holes.
    pub fn with_holes(&self, holes: usize) -> Region {
        self.with_property(|p| p.holes.len() == holes)
    }
    /// Filter by number of holes range.
    pub fn with_holes_range(&self, min: Option<usize>, max: Option<usize>) -> Region {
        self.with_property(|p| {
            let n = p.holes.len();
            min.map_or(true, |m| n >= m) && max.map_or(true, |m| n < m)
        })
    }
    /// Split by number of holes.
    pub fn split_with_holes(&self, holes: usize) -> (Region, Region) {
        self.split_property(|p| p.holes.len() == holes)
    }
    /// Split by number of holes range.
    pub fn split_with_holes_range(
        &self,
        min: Option<usize>,
        max: Option<usize>,
    ) -> (Region, Region) {
        self.split_property(|p| {
            let n = p.holes.len();
            min.map_or(true, |m| n >= m) && max.map_or(true, |m| n < m)
        })
    }

    fn inside_polygons(&self, other: &Region) -> Vec<Polygon> {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        self.selected_effective()
            .into_iter()
            .filter(|polygon| index.contains(polygon))
            .collect()
    }

    /// Polygons completely inside polygons of `other`.
    pub fn inside(&self, other: &Region) -> Region {
        region_from_selected(self.inside_polygons(other))
    }

    /// Polygons not completely inside polygons of `other`.
    pub fn not_inside(&self, other: &Region) -> Region {
        region_from_selected({
            let others = other.selected_effective();
            let index = PolygonIndex::new(&others);
            self.selected_effective()
                .into_iter()
                .filter(|polygon| !index.contains(polygon))
                .collect()
        })
    }

    /// Split by `inside`.
    pub fn split_inside(&self, other: &Region) -> (Region, Region) {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            if index.contains(&polygon) {
                yes.push(polygon);
            } else {
                no.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Polygons completely outside polygons of `other` (interiors disjoint).
    pub fn outside(&self, other: &Region) -> Region {
        region_from_selected({
            let others = other.selected_effective();
            let index = PolygonIndex::new(&others);
            self.selected_effective()
                .into_iter()
                .filter(|polygon| index.count(polygon, 1, Relation::Overlap) == 0)
                .collect()
        })
    }

    /// Polygons not completely outside polygons of `other`.
    pub fn not_outside(&self, other: &Region) -> Region {
        region_from_selected({
            let others = other.selected_effective();
            let index = PolygonIndex::new(&others);
            self.selected_effective()
                .into_iter()
                .filter(|polygon| index.count(polygon, 1, Relation::Overlap) > 0)
                .collect()
        })
    }

    /// Split by `outside`.
    pub fn split_outside(&self, other: &Region) -> (Region, Region) {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            if index.count(&polygon, 1, Relation::Overlap) > 0 {
                no.push(polygon);
            } else {
                yes.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Polygons overlapping (interior intersection) with `other`.
    pub fn overlapping(&self, other: &Region) -> Region {
        self.overlapping_range(other, 1, usize::MAX)
    }

    /// Polygons overlapping at least `min_count` times with `other`.
    pub fn overlapping_range(&self, other: &Region, min_count: usize, max_count: usize) -> Region {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let cap = count_cap(min_count, max_count);
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| {
                    let n = index.count(polygon, cap, Relation::Overlap);
                    n >= min_count && n <= max_count
                })
                .collect(),
        )
    }

    /// Polygons not overlapping with `other`.
    pub fn not_overlapping(&self, other: &Region) -> Region {
        self.not_overlapping_range(other, 1, usize::MAX)
    }

    /// Polygons not overlapping in the given count range.
    pub fn not_overlapping_range(
        &self,
        other: &Region,
        min_count: usize,
        max_count: usize,
    ) -> Region {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let cap = count_cap(min_count, max_count);
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| {
                    let n = index.count(polygon, cap, Relation::Overlap);
                    !(n >= min_count && n <= max_count)
                })
                .collect(),
        )
    }

    /// Split by `overlapping`.
    pub fn split_overlapping(
        &self,
        other: &Region,
        min_count: usize,
        max_count: usize,
    ) -> (Region, Region) {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let cap = count_cap(min_count, max_count);
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            let n = index.count(&polygon, cap, Relation::Overlap);
            if n >= min_count && n <= max_count {
                yes.push(polygon);
            } else {
                no.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Polygons overlapping or touching `other`.
    pub fn interacting(&self, other: &Region) -> Region {
        self.interacting_range(other, 1, usize::MAX)
    }

    /// Polygons interacting in the given count range with `other`.
    pub fn interacting_range(&self, other: &Region, min_count: usize, max_count: usize) -> Region {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let cap = count_cap(min_count, max_count);
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| {
                    let n = index.count(polygon, cap, Relation::Interact);
                    n >= min_count && n <= max_count
                })
                .collect(),
        )
    }

    /// Polygons not interacting with `other`.
    pub fn not_interacting(&self, other: &Region) -> Region {
        self.not_interacting_range(other, 1, usize::MAX)
    }

    /// Polygons not interacting in the given count range with `other`.
    pub fn not_interacting_range(
        &self,
        other: &Region,
        min_count: usize,
        max_count: usize,
    ) -> Region {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let cap = count_cap(min_count, max_count);
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| {
                    let n = index.count(polygon, cap, Relation::Interact);
                    !(n >= min_count && n <= max_count)
                })
                .collect(),
        )
    }

    /// Split by `interacting`.
    pub fn split_interacting(
        &self,
        other: &Region,
        min_count: usize,
        max_count: usize,
    ) -> (Region, Region) {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let cap = count_cap(min_count, max_count);
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            let n = index.count(&polygon, cap, Relation::Interact);
            if n >= min_count && n <= max_count {
                yes.push(polygon);
            } else {
                no.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Polygons completely covering polygons of `other`.
    pub fn covering(&self, other: &Region, min_count: usize, max_count: usize) -> Region {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| {
                    index
                        .covered_count(polygon)
                        .is_some_and(|n| n >= min_count && n <= max_count)
                })
                .collect(),
        )
    }

    /// Polygons not covering `other` in the given count range.
    pub fn not_covering(&self, other: &Region, min_count: usize, max_count: usize) -> Region {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| {
                    index
                        .covered_count(polygon)
                        .is_none_or(|n| !(n >= min_count && n <= max_count))
                })
                .collect(),
        )
    }

    /// Split by `covering`.
    pub fn split_covering(
        &self,
        other: &Region,
        min_count: usize,
        max_count: usize,
    ) -> (Region, Region) {
        let others = other.selected_effective();
        let index = PolygonIndex::new(&others);
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            let covered = index
                .covered_count(&polygon)
                .is_some_and(|n| n >= min_count && n <= max_count);
            if covered {
                yes.push(polygon);
            } else {
                no.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Polygons exactly matching a polygon of `other`.
    pub fn members_of(&self, other: &Region) -> Region {
        let others = other.selected_effective();
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| polygon_membership(polygon, &others))
                .collect(),
        )
    }

    /// Polygons not exactly matching a polygon of `other`.
    pub fn not_members_of(&self, other: &Region) -> Region {
        let others = other.selected_effective();
        region_from_selected(
            self.selected_effective()
                .into_iter()
                .filter(|polygon| !polygon_membership(polygon, &others))
                .collect(),
        )
    }

    /// `in` alias of `members_of`.
    pub fn in_(&self, other: &Region) -> Region {
        self.members_of(other)
    }

    /// `not_in` alias.
    pub fn not_in(&self, other: &Region) -> Region {
        self.not_members_of(other)
    }

    /// `(members_of, not_members_of)`.
    pub fn in_and_out(&self, other: &Region) -> (Region, Region) {
        let others = other.selected_effective();
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.selected_effective() {
            if polygon_membership(&polygon, &others) {
                yes.push(polygon);
            } else {
                no.push(polygon);
            }
        }
        (region_from_selected(yes), region_from_selected(no))
    }

    /// Polygons of `other` inside this region.
    pub fn pull_inside(&self, other: &Region) -> Region {
        other.inside(self)
    }

    /// Polygons of `other` overlapping or touching this region.
    pub fn pull_interacting(&self, other: &Region) -> Region {
        other.interacting(self)
    }

    /// Polygons of `other` overlapping this region.
    pub fn pull_overlapping(&self, other: &Region) -> Region {
        other.overlapping(self)
    }

    /// Replaces the region with a selection result while keeping the
    /// caller's region state flags, as KLayout's in-place `select_*` does.
    fn replace_with_selection(&mut self, mut selected: Region) -> &mut Self {
        selected.merged_semantics = self.merged_semantics;
        selected.merged_state = self.merged_state;
        selected.min_coherence = self.min_coherence;
        selected.strict_handling = self.strict_handling;
        selected.join_properties_on_merge = self.join_properties_on_merge;
        selected.base_verbosity = self.base_verbosity;
        *self = selected;
        self
    }
    /// In-place `inside` selection.
    pub fn select_inside(&mut self, other: &Region) -> &mut Self {
        let selected = self.inside(other);
        self.replace_with_selection(selected)
    }
    /// In-place `not_inside` selection.
    pub fn select_not_inside(&mut self, other: &Region) -> &mut Self {
        let selected = self.not_inside(other);
        self.replace_with_selection(selected)
    }
    /// In-place `outside` selection.
    pub fn select_outside(&mut self, other: &Region) -> &mut Self {
        let selected = self.outside(other);
        self.replace_with_selection(selected)
    }
    /// In-place `not_outside` selection.
    pub fn select_not_outside(&mut self, other: &Region) -> &mut Self {
        let selected = self.not_outside(other);
        self.replace_with_selection(selected)
    }
    /// In-place `overlapping` selection.
    pub fn select_overlapping(&mut self, other: &Region) -> &mut Self {
        let selected = self.overlapping(other);
        self.replace_with_selection(selected)
    }
    /// In-place `not_overlapping` selection.
    pub fn select_not_overlapping(&mut self, other: &Region) -> &mut Self {
        let selected = self.not_overlapping(other);
        self.replace_with_selection(selected)
    }
    /// In-place `interacting` selection.
    pub fn select_interacting(&mut self, other: &Region) -> &mut Self {
        let selected = self.interacting(other);
        self.replace_with_selection(selected)
    }
    /// In-place `not_interacting` selection.
    pub fn select_not_interacting(&mut self, other: &Region) -> &mut Self {
        let selected = self.not_interacting(other);
        self.replace_with_selection(selected)
    }
    /// In-place `covering` selection.
    pub fn select_covering(&mut self, other: &Region) -> &mut Self {
        let selected = self.covering(other, 1, usize::MAX);
        self.replace_with_selection(selected)
    }
    /// In-place `not_covering` selection.
    pub fn select_not_covering(&mut self, other: &Region) -> &mut Self {
        let selected = self.not_covering(other, 1, usize::MAX);
        self.replace_with_selection(selected)
    }

    /// Translates the region in place.
    pub fn move_by(&mut self, dx: Scalar, dy: Scalar) -> &mut Self {
        for polygon in &mut self.polygons {
            *polygon = transform_points(polygon, |point| Vec2::new(point.x + dx, point.y + dy));
        }
        self.invalidate();
        self
    }

    /// Returns a translated copy.
    pub fn moved_by(&self, dx: Scalar, dy: Scalar) -> Self {
        let mut result = self.clone();
        result.move_by(dx, dy);
        result
    }

    /// Snaps every coordinate to the `(gx, gy)` grid in place.
    pub fn snap_grid(&mut self, gx: Scalar, gy: Scalar) -> &mut Self {
        if gx > 0 {
            for polygon in &mut self.polygons {
                *polygon = transform_points(polygon, |point| {
                    Vec2::new(snap_coordinate(point.x, gx), point.y)
                });
            }
        }
        if gy > 0 {
            for polygon in &mut self.polygons {
                *polygon = transform_points(polygon, |point| {
                    Vec2::new(point.x, snap_coordinate(point.y, gy))
                });
            }
        }
        self.invalidate();
        self
    }

    /// Returns a snapped copy.
    pub fn snapped_to_grid(&self, gx: Scalar, gy: Scalar) -> Self {
        let mut result = self.clone();
        result.snap_grid(gx, gy);
        result
    }

    /// Applies a general integer transform: mirror at the x-axis, optional
    /// 90-degree counter-clockwise rotation and translation. Matches
    /// KLayout's `Trans` order (mirror, rotate, translate).
    pub fn transform_trans(&self, mirror: bool, rotation: u8, dx: Scalar, dy: Scalar) -> Self {
        let mut result = self.clone();
        for polygon in &mut result.polygons {
            *polygon = transform_points(polygon, |point| {
                let x = point.x;
                let y = if mirror { -point.y } else { point.y };
                let (nx, ny) = match rotation % 4 {
                    0 => (x, y),
                    1 => (-y, x),
                    2 => (-x, -y),
                    _ => (y, -x),
                };
                Vec2::new(nx + dx, ny + dy)
            });
        }
        result.invalidate();
        result
    }

    /// Applies a complex transform: magnification, mirror at the x-axis,
    /// counter-clockwise rotation in degrees and displacement, rounding each
    /// transformed coordinate to integer DBU.
    pub fn transformed_cplx(
        &self,
        mag: f64,
        angle_deg: f64,
        mirror: bool,
        dx: f64,
        dy: f64,
    ) -> Self {
        let radians = angle_deg.to_radians();
        let cos = radians.cos();
        let sin = radians.sin();
        let mut result = self.clone();
        for polygon in &mut result.polygons {
            *polygon = transform_points(polygon, |point| {
                let mut x = point.x as f64 * mag;
                let mut y = point.y as f64 * mag;
                if mirror {
                    y = -y;
                }
                let rx = x * cos - y * sin;
                let ry = x * sin + y * cos;
                x = rx + dx;
                y = ry + dy;
                Vec2::new(x.round() as Scalar, y.round() as Scalar)
            });
        }
        result.invalidate();
        result
    }

    /// Applies a 2x2 integer matrix: `x' = m11*x + m12*y`,
    /// `y' = m21*x + m22*y`.
    pub fn transformed_matrix2(&self, m11: f64, m12: f64, m21: f64, m22: f64) -> Self {
        let mut result = self.clone();
        for polygon in &mut result.polygons {
            *polygon = transform_points(polygon, |point| {
                let x = m11 * point.x as f64 + m12 * point.y as f64;
                let y = m21 * point.x as f64 + m22 * point.y as f64;
                let round_half =
                    |value: f64| -> Scalar { (value + value.signum() * 1e-9).round() as Scalar };
                Vec2::new(round_half(x), round_half(y))
            });
        }
        result.invalidate();
        result
    }

    /// Applies a 3x3 homogeneous integer matrix in row-major order.
    pub fn transformed_matrix3(&self, matrix: [f64; 9]) -> Self {
        let mut result = self.clone();
        for polygon in &mut result.polygons {
            *polygon = transform_points(polygon, |point| {
                let x = point.x as f64;
                let y = point.y as f64;
                let rx = matrix[0] * x + matrix[1] * y + matrix[2];
                let ry = matrix[3] * x + matrix[4] * y + matrix[5];
                let rw = matrix[6] * x + matrix[7] * y + matrix[8];
                let (nx, ny) = if rw == 0.0 {
                    (x, y)
                } else {
                    (rx / rw, ry / rw)
                };
                let round_half =
                    |value: f64| -> Scalar { (value + value.signum() * 1e-9).round() as Scalar };
                Vec2::new(round_half(nx), round_half(ny))
            });
        }
        result.invalidate();
        result
    }

    /// Scales by `(mx/dx, my/dy)` and snaps to `(gx, gy)`. A zero grid snaps
    /// to a grid of 1.
    pub fn scaled_and_snapped(
        &self,
        gx: Scalar,
        mx: Scalar,
        dx: Scalar,
        gy: Scalar,
        my: Scalar,
        dy: Scalar,
    ) -> Result<Self, &'static str> {
        if gx < 0 || gy < 0 {
            return Err("Grid snap requires a positive grid value");
        }
        if mx <= 0 || dx <= 0 || my <= 0 || dy <= 0 {
            return Err(
                "Scale and snap requires positive and non-null magnification or divisor values",
            );
        }
        let grid_x = if gx == 0 { 1 } else { gx };
        let grid_y = if gy == 0 { 1 } else { gy };
        let snap_scaled = |value: Scalar, m: Scalar, d: Scalar, grid: Scalar| -> Scalar {
            let numerator = 2 * i128::from(value) * i128::from(m);
            let denominator = 2 * i128::from(d) * i128::from(grid);
            let rounded = (numerator + i128::from(d) * i128::from(grid)).div_euclid(denominator);
            (rounded * i128::from(grid)) as Scalar
        };
        let mut result = self.clone();
        for polygon in &mut result.polygons {
            *polygon = transform_points(polygon, |point| {
                Vec2::new(
                    snap_scaled(point.x, mx, dx, grid_x),
                    snap_scaled(point.y, my, dy, grid_y),
                )
            });
        }
        result.invalidate();
        Ok(result)
    }

    /// `is_box`: whether the effective region is one rectangular polygon.
    pub fn is_box(&self) -> bool {
        if self.each_merged().len() != 1 {
            return false;
        }
        is_rectangle(&self.each_merged()[0])
    }

    /// Swaps the contents of two regions.
    pub fn swap(&mut self, other: &mut Region) {
        std::mem::swap(self, other);
    }

    /// Sum of boundary lengths of the effective polygons inside `rect`.
    ///
    /// Parts of an original edge lying inside or on the rectangle are
    /// counted; an edge on the border counts only when its material side
    /// points into the rectangle.
    pub fn perimeter_in(&self, rect: Bbox) -> f64 {
        if rect.is_empty() || rect.width() <= 0 || rect.height() <= 0 {
            return 0.0;
        }
        let mut total = 0.0;
        for polygon in self.effective() {
            for contour in polygon.contours() {
                for edge in contour.edges() {
                    let on_left = edge.start.x == rect.min.x && edge.end.x == rect.min.x;
                    let on_right = edge.start.x == rect.max.x && edge.end.x == rect.max.x;
                    let on_bottom = edge.start.y == rect.min.y && edge.end.y == rect.min.y;
                    let on_top = edge.start.y == rect.max.y && edge.end.y == rect.max.y;
                    let material_left =
                        Vec2::new(-(edge.end.y - edge.start.y), edge.end.x - edge.start.x);
                    if on_left && material_left.x <= 0 {
                        continue;
                    }
                    if on_right && material_left.x >= 0 {
                        continue;
                    }
                    if on_bottom && material_left.y <= 0 {
                        continue;
                    }
                    if on_top && material_left.y >= 0 {
                        continue;
                    }
                    if let Some((start, end)) = clip_segment_to_rect(edge, rect) {
                        total += (end.0 - start.0).hypot(end.1 - start.1);
                    }
                }
            }
        }
        total
    }

    /// Our old `move` name kept as an alias for in-place translation.
    pub fn move_to(&mut self, dx: Scalar, dy: Scalar) -> &mut Self {
        self.move_by(dx, dy)
    }

    /// Whether a polygon is inside another polygon (helper for tests).
    pub fn polygon_contains_polygon(a: &Polygon, b: &Polygon) -> bool {
        polygon_inside(b, std::slice::from_ref(a))
    }

    /// Whether two polygons overlap (helper for tests).
    pub fn polygons_overlap(a: &Polygon, b: &Polygon) -> bool {
        polygons_overlap(a, b)
    }

    /// Whether a polygon has a horizontal or vertical edge (helper).
    pub fn is_rectilinear_polygon(polygon: &Polygon) -> bool {
        is_rectilinear(polygon)
    }
}

fn clip_segment_to_rect(edge: Edge, rect: Bbox) -> Option<((f64, f64), (f64, f64))> {
    let x0 = edge.start.x as f64;
    let y0 = edge.start.y as f64;
    let x1 = edge.end.x as f64;
    let y1 = edge.end.y as f64;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let p = [-dx, dx, -dy, dy];
    let q = [
        x0 - rect.min.x as f64,
        rect.max.x as f64 - x0,
        y0 - rect.min.y as f64,
        rect.max.y as f64 - y0,
    ];
    for i in 0..4 {
        if p[i] == 0.0 {
            if q[i] < 0.0 {
                return None;
            }
        } else {
            let t = q[i] / p[i];
            if p[i] < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
            if t0 > t1 {
                return None;
            }
        }
    }
    Some(((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dimension {
    Width,
    Height,
    Min,
    Max,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Contour, Scalar};

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    fn rect(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Polygon {
        Polygon::new(
            Contour(vec![v(x0, y0), v(x1, y0), v(x1, y1), v(x0, y1)]),
            Vec::new(),
        )
    }

    fn boxes() -> Region {
        Region::from_raw(vec![
            rect(0, 0, 10, 10),
            rect(5, 0, 15, 10),
            rect(20, 0, 30, 10),
        ])
    }

    #[test]
    fn raw_and_merged_views_follow_klayout_semantics() {
        let mut region = boxes();
        assert_eq!(region.count(), 3);
        assert_eq!(region.len(), 3);
        assert!(!region.is_merged());
        assert_eq!(region.each().len(), 3);
        assert_eq!(region.each_merged().len(), 2);
        assert_eq!(region.area(), 250.0);
        assert_eq!(region.perimeter(), 90.0);

        region.set_merged_semantics(false);
        assert_eq!(region.area(), 300.0);
        assert_eq!(region.perimeter(), 120.0);
        assert_eq!(region.each_merged().len(), 3);

        region.set_merged_semantics(true);
        region.merge();
        assert!(region.is_merged());
        assert_eq!(region.count(), 2);
        assert_eq!(region.area(), 250.0);
    }

    #[test]
    fn extents_holes_hulls_and_shape_filters() {
        let outer = Contour(vec![v(0, 0), v(20, 0), v(20, 20), v(0, 20)]);
        let hole = Contour(vec![v(5, 5), v(5, 15), v(15, 15), v(15, 5)]);
        let donut = Polygon::new(outer, vec![hole]);
        let region = Region::from_raw(vec![donut, rect(30, 0, 40, 10)]);

        assert_eq!(region.holes().count(), 1);
        assert_eq!(region.hulls().each()[0].area(), 400.0);
        assert_eq!(region.hulls().count(), 2);

        let extents = region.extents_by(2, 3);
        assert_eq!(extents.bounding_box().min, v(-2, -3));
        assert_eq!(extents.bounding_box().max, v(42, 23));
        assert!(!extents.is_merged());

        assert_eq!(region.rectangles().count(), 1);
        assert_eq!(region.squares().count(), 1);
        assert_eq!(region.non_rectangles().count(), 1);
        assert_eq!(region.non_squares().count(), 1);
        assert_eq!(region.rectilinear().count(), 2);
        assert_eq!(region.non_rectilinear().count(), 0);
    }

    #[test]
    fn property_filters_match_klayout_bounds() {
        let region = Region::from_raw(vec![
            rect(0, 0, 10, 10),
            rect(20, 0, 40, 10),
            rect(60, 0, 70, 10),
        ]);
        assert_eq!(region.with_area(100).count(), 2);
        assert_eq!(region.with_area_range(Some(80), Some(150)).count(), 2);
        assert_eq!(region.split_with_area(100).1.count(), 1);
        assert_eq!(region.with_perimeter(40).count(), 2);
        assert_eq!(region.with_bbox_width(10).count(), 2);
        assert_eq!(region.with_bbox_max(20).count(), 1);
        assert_eq!(region.with_area_ratio(1.0).count(), 3);
        assert_eq!(region.with_bbox_aspect_ratio(2.0).count(), 1);
        assert_eq!(region.with_relative_height(0.5).count(), 1);
        assert_eq!(region.with_holes(0).count(), 3);
    }

    #[test]
    fn selectors_use_klayout_contact_rules() {
        let left = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let touching = Region::from_shapes(vec![rect(10, 0, 20, 10)]);
        assert_eq!(left.inside(&touching).count(), 0);
        assert_eq!(left.outside(&touching).count(), 1);
        assert_eq!(left.overlapping(&touching).count(), 0);
        assert_eq!(left.interacting(&touching).count(), 1);

        let overlapping = Region::from_shapes(vec![rect(5, 0, 15, 10)]);
        assert_eq!(left.overlapping(&overlapping).count(), 1);
        assert_eq!(left.outside(&overlapping).count(), 0);

        let identical = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        assert_eq!(left.inside(&identical).count(), 1);
        assert_eq!(left.covering(&identical, 1, usize::MAX).count(), 1);
        assert_eq!(left.members_of(&identical).count(), 1);
        assert_eq!(left.not_members_of(&identical).count(), 0);

        let mut region = left.clone();
        region.select_interacting(&touching);
        assert_eq!(region.count(), 1);
        assert_eq!(region.area(), 100.0);

        // In-place select_* keeps the caller's region state flags.
        let mut raw = Region::from_raw(vec![
            rect(0, 0, 10, 10),
            rect(20, 0, 30, 10),
            rect(5, 0, 25, 10),
        ]);
        raw.set_merged_semantics(false);
        raw.set_min_coherence(true);
        raw.select_not_inside(&Region::from_shapes(vec![rect(0, 0, 15, 10)]));
        assert!(!raw.merged_semantics());
        assert!(raw.min_coherence());
        assert_eq!(raw.area(), 300.0);
    }

    #[test]
    fn integer_transforms_and_snapping() {
        let mut region = boxes();
        let moved = region.moved_by(3, -4);
        assert_eq!(moved.bounding_box().min, v(3, -4));
        assert_eq!(moved.bounding_box().max, v(33, 6));
        region.move_by(3, -4);
        assert_eq!(region.bounding_box(), moved.bounding_box());

        let square = Region::from_raw(vec![rect(0, 0, 10, 10)]);
        assert_eq!(square.snapped_to_grid(4, 4).bounding_box().max, v(12, 12));
        assert_eq!(square.snapped_to_grid(3, 3).bounding_box().max, v(9, 9));
        let negative = Region::from_raw(vec![rect(-10, -10, -1, -1)]);
        assert_eq!(
            negative.snapped_to_grid(3, 3).bounding_box(),
            Bbox {
                min: v(-9, -9),
                max: v(0, 0)
            }
        );
    }

    #[test]
    fn boolean_operators_and_join_in_rust() {
        let a = Region::from_shapes(vec![rect(0, 0, 4, 4)]);
        let b = Region::from_shapes(vec![rect(2, 0, 6, 4)]);
        assert_eq!(a.join(&b).count(), 2);
        assert_eq!(a.union(&b).area(), 24.0);
        assert_eq!(a.intersection(&b).area(), 8.0);
        assert_eq!(a.difference(&b).area(), 8.0);
        assert_eq!(a.xor(&b).area(), 16.0);

        let mut left = a.clone();
        left.and_with(&b);
        assert_eq!(left.area(), 8.0);
        let mut left = a.clone();
        left.or_with(&b);
        assert_eq!(left.area(), 24.0);
    }
}

#[cfg(test)]
mod extra_tests {
    use super::*;
    use crate::geometry::{Contour, Scalar};

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    fn rect(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Polygon {
        Polygon::new(
            Contour(vec![
                Vec2::new(x0, y0),
                Vec2::new(x1, y0),
                Vec2::new(x1, y1),
                Vec2::new(x0, y1),
            ]),
            Vec::new(),
        )
    }

    #[test]
    fn wrap_count_merge_and_covering_rules() {
        let raw = Region::from_raw(vec![
            rect(0, 0, 10, 10),
            rect(0, 0, 10, 10),
            rect(5, 0, 15, 10),
        ]);
        assert_eq!(raw.merged_with(1).area(), 150.0);
        assert_eq!(raw.merged_with(2).area(), 100.0);
        assert_eq!(raw.merged_with(3).area(), 50.0);

        let a = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let partial = Region::from_shapes(vec![rect(2, 2, 4, 4), rect(5, 4, 15, 6)]);
        assert_eq!(a.covering(&partial, 1, usize::MAX).count(), 0);
        let outside = Region::from_shapes(vec![rect(2, 2, 4, 4), rect(20, 20, 22, 22)]);
        assert_eq!(a.covering(&outside, 1, usize::MAX).count(), 1);
    }

    #[test]
    fn matrix_transforms_and_rectangle_perimeter() {
        let region = Region::from_shapes(vec![rect(1, 2, 4, 5)]);
        let scaled = region.transformed_matrix2(2.0, 0.0, 0.0, 3.0);
        assert_eq!(scaled.bounding_box().min, Vec2::new(2, 6));
        assert_eq!(scaled.bounding_box().max, Vec2::new(8, 15));
        let translated = region.transformed_matrix3([1.0, 0.0, 2.0, 0.0, 1.0, 3.0, 0.0, 0.0, 1.0]);
        assert_eq!(translated.bounding_box().min, Vec2::new(3, 5));

        let square = Region::from_shapes(vec![rect(0, 0, 10, 10)]);
        let clip = Bbox {
            min: Vec2::new(0, 0),
            max: Vec2::new(5, 10),
        };
        assert_eq!(square.area_in(clip), 50.0);
        assert_eq!(square.perimeter_in(clip), 20.0);
    }

    #[test]
    fn with_area_uses_klayout_floored_integer_area() {
        let triangle = Polygon::new(
            Contour(vec![Vec2::new(0, 0), Vec2::new(1, 0), Vec2::new(0, 7)]),
            Vec::new(),
        );
        let region = Region::from_shapes(vec![triangle]);
        assert_eq!(region.with_area(3).count(), 1);
        assert_eq!(region.with_area(4).count(), 0);
        assert_eq!(region.with_area_range(Some(3), Some(4)).count(), 1);
        assert_eq!(region.with_area_range(Some(4), Some(5)).count(), 0);
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, modulus: u64) -> Scalar {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % modulus) as Scalar
        }
    }

    fn mesh(side: Scalar, pitch: Scalar, hole: Scalar) -> Polygon {
        let outer = Contour(vec![
            v(0, 0),
            v(side * pitch, 0),
            v(side * pitch, side * pitch),
            v(0, side * pitch),
        ]);
        let holes = (0..side * side)
            .map(|i| {
                let (x, y) = (i % side * pitch + 1, i / side * pitch + 1);
                Contour(vec![
                    v(x, y),
                    v(x + hole, y),
                    v(x + hole, y + hole),
                    v(x, y + hole),
                ])
            })
            .collect();
        Polygon::new(outer, holes)
    }

    fn random_rect(rng: &mut Rng, extent: u64, size: u64) -> Polygon {
        let (x, y) = (rng.below(extent), rng.below(extent));
        rect(x, y, x + 1 + rng.below(size), y + 1 + rng.below(size))
    }

    fn assert_counts_match(queries: &[Polygon], others: &[Polygon]) {
        let index = PolygonIndex::new(others);
        for query in queries {
            let interacting = polygon_interacting_count(query, others);
            let overlapping = polygon_overlapping_count(query, others);
            assert_eq!(
                index.count(query, usize::MAX, Relation::Interact),
                interacting
            );
            assert_eq!(
                index.count(query, usize::MAX, Relation::Overlap),
                overlapping
            );
            for cap in [0, 1, 2, 5] {
                assert_eq!(
                    index.count(query, cap, Relation::Interact),
                    interacting.min(cap),
                    "{query:?} cap {cap}"
                );
                assert_eq!(
                    index.count(query, cap, Relation::Overlap),
                    overlapping.min(cap),
                    "{query:?} cap {cap}"
                );
            }
            assert_eq!(
                index.contains(query),
                polygon_inside(query, others),
                "{query:?}"
            );
            assert_eq!(
                index.covered_count(query),
                polygon_covers(query, others),
                "{query:?}"
            );
        }
    }

    #[test]
    fn indexed_interaction_counts_match_the_pairwise_test_on_random_boxes() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for round in 0..200 {
            let extent = 10 + 20 * (round % 5) as u64;
            let others: Vec<Polygon> = (0..1 + rng.below(40))
                .map(|_| random_rect(&mut rng, extent, 8))
                .collect();
            let queries: Vec<Polygon> = (0..30).map(|_| random_rect(&mut rng, extent, 8)).collect();
            assert_counts_match(&queries, &others);
            let merged = Region::from_raw(others).selected_effective();
            assert_counts_match(&queries, &merged);
        }
    }

    #[test]
    fn indexed_interaction_counts_match_the_pairwise_test_around_many_holes() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let side = 8;
        let pitch = 10;
        let plane = mesh(side, pitch, 6);
        let hole_fills: Vec<Polygon> = plane
            .holes
            .iter()
            .map(|hole| Polygon::new(hole.clone(), Vec::new()))
            .collect();
        let extent = (side * pitch) as u64 + 8;
        let mut queries: Vec<Polygon> = hole_fills.clone();
        queries.extend((0..150).map(|_| random_rect(&mut rng, extent, 14)));
        queries.push(rect(-5, -5, -1, -1));
        queries.push(rect(side * pitch, 0, side * pitch + 4, 5));
        queries.push(rect(1, 1, 3, 3));

        assert_counts_match(&queries, std::slice::from_ref(&plane));
        assert_counts_match(std::slice::from_ref(&plane), &hole_fills);
        let mut random: Vec<Polygon> = (0..60).map(|_| random_rect(&mut rng, extent, 14)).collect();
        random.push(plane.clone());
        let random = Region::from_raw(random).selected_effective();
        assert_counts_match(&queries, &random);
        assert_counts_match(&random, &hole_fills);
    }

    #[test]
    fn interacting_selections_keep_the_input_order_and_count_ranges() {
        let others = Region::from_raw(vec![rect(0, 0, 10, 10), rect(30, 0, 40, 10)]);
        let touching = rect(10, 0, 20, 5);
        let spanning = rect(8, 8, 32, 9);
        let far = rect(100, 100, 101, 101);
        let small = rect(35, 0, 36, 1);
        let region = Region::from_raw(vec![
            small.clone(),
            far.clone(),
            touching.clone(),
            spanning.clone(),
        ]);
        let order = region.each_merged().to_vec();
        let pick = |wanted: &[&Polygon]| -> Vec<Polygon> {
            order
                .iter()
                .filter(|p| wanted.contains(p))
                .cloned()
                .collect()
        };

        let hits = region.interacting(&others);
        assert_eq!(hits.each(), pick(&[&small, &touching, &spanning]));
        assert_eq!(region.not_interacting(&others).each(), pick(&[&far]));
        assert_eq!(
            region.interacting_range(&others, 2, 2).each(),
            pick(&[&spanning])
        );
        assert_eq!(
            region.not_interacting_range(&others, 2, usize::MAX).count(),
            3
        );
        let (yes, no) = region.split_interacting(&others, 1, 1);
        assert_eq!(yes.each(), pick(&[&small, &touching]));
        assert_eq!(no.each(), pick(&[&far, &spanning]));
    }

    #[test]
    fn selectors_match_the_pairwise_path_for_raw_and_merged_regions() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let plane = mesh(5, 12, 7);
        for round in 0..300 {
            let extent = 16 + 8 * (round % 4) as u64;
            let mut mine: Vec<Polygon> = (0..1 + rng.below(25))
                .map(|_| random_rect(&mut rng, extent, 9))
                .collect();
            let mut theirs: Vec<Polygon> = (0..1 + rng.below(25))
                .map(|_| random_rect(&mut rng, extent, 9))
                .collect();
            if round % 3 == 0 {
                theirs.push(plane.clone());
                mine.extend(
                    plane
                        .holes
                        .iter()
                        .map(|h| Polygon::new(h.clone(), Vec::new())),
                );
            }
            for merged in [true, false] {
                let mut region = Region::from_raw(mine.clone());
                let mut other = Region::from_raw(theirs.clone());
                region.set_merged_semantics(merged);
                other.set_merged_semantics(merged);
                let own = region.selected_effective();
                let others = other.selected_effective();
                let keep = |predicate: &dyn Fn(&Polygon) -> bool| -> Vec<Polygon> {
                    own.iter().filter(|p| predicate(p)).cloned().collect()
                };
                let range = |lo: usize, hi: usize| move |n: usize| n >= lo && n <= hi;
                assert_eq!(
                    region.inside(&other).each(),
                    keep(&|p| polygon_inside(p, &others))
                );
                assert_eq!(
                    region.not_inside(&other).each(),
                    keep(&|p| !polygon_inside(p, &others))
                );
                let overlaps = |p: &Polygon| others.iter().any(|o| polygons_overlap(p, o));
                assert_eq!(region.outside(&other).each(), keep(&|p| !overlaps(p)));
                assert_eq!(region.not_outside(&other).each(), keep(&overlaps));
                let (yes, no) = region.split_outside(&other);
                assert_eq!(
                    (yes.each(), no.each()),
                    (&keep(&|p| !overlaps(p))[..], &keep(&overlaps)[..])
                );
                for (lo, hi) in [(1, usize::MAX), (0, 0), (2, 3), (1, 1), (0, usize::MAX)] {
                    let counted =
                        |p: &Polygon| range(lo, hi)(polygon_overlapping_count(p, &others));
                    assert_eq!(
                        region.overlapping_range(&other, lo, hi).each(),
                        keep(&counted)
                    );
                    assert_eq!(
                        region.not_overlapping_range(&other, lo, hi).each(),
                        keep(&|p| !counted(p))
                    );
                    let (yes, no) = region.split_overlapping(&other, lo, hi);
                    assert_eq!(
                        (yes.each(), no.each()),
                        (&keep(&counted)[..], &keep(&|p| !counted(p))[..])
                    );
                    let covered =
                        |p: &Polygon| polygon_covers(p, &others).is_some_and(range(lo, hi));
                    assert_eq!(region.covering(&other, lo, hi).each(), keep(&covered));
                    let not_covered =
                        |p: &Polygon| polygon_covers(p, &others).is_none_or(|n| !range(lo, hi)(n));
                    assert_eq!(
                        region.not_covering(&other, lo, hi).each(),
                        keep(&not_covered)
                    );
                    let (yes, no) = region.split_covering(&other, lo, hi);
                    assert_eq!(
                        (yes.each(), no.each()),
                        (&keep(&covered)[..], &keep(&|p| !covered(p))[..])
                    );
                }
            }
        }
    }

    #[test]
    fn touching_a_hole_does_not_imply_containment() {
        let hole = rect(4, 4, 8, 8);
        let ring = Polygon::new(rect(0, 0, 12, 12).outer, vec![hole.outer.clone()]);
        let diamond = Polygon::from(Contour(vec![v(4, 6), v(6, 4), v(8, 6), v(6, 8)]));
        for merged in [true, false] {
            let mut donut = Region::from_raw(vec![ring.clone()]);
            donut.set_merged_semantics(merged);
            for query in [hole.clone(), diamond.clone()] {
                let mut region = Region::from_raw(vec![query.clone()]);
                region.set_merged_semantics(merged);
                assert!(!Region::polygon_contains_polygon(&ring, &query));
                assert!(region.inside(&donut).each().is_empty());
                assert_eq!(region.not_inside(&donut).count(), 1);
                assert!(donut.covering(&region, 1, usize::MAX).each().is_empty());
                assert!(region.overlapping(&donut).each().is_empty());
                assert_eq!(region.interacting(&donut).count(), 1);
            }
            assert_eq!(donut.inside(&donut).count(), 1);
            let adjacent = Region::from_raw(vec![rect(2, 4, 4, 8)]);
            assert_eq!(adjacent.inside(&donut).count(), 1);
            let solid = Region::from_raw(vec![hole.clone()]);
            let inset = Region::from_raw(vec![diamond.clone()]);
            assert_eq!(inset.inside(&solid).count(), 1);
            assert_eq!(inset.overlapping(&solid).count(), 1);
        }
    }

    #[test]
    fn inside_and_covering_respect_holes() {
        let donut = Polygon::new(rect(0, 0, 10, 10).outer, vec![rect(4, 4, 6, 6).outer]);
        let cover = rect(3, 3, 7, 7);
        let cover_region = Region::from_raw(vec![cover.clone()]);
        let donut_region = Region::from_raw(vec![donut.clone()]);
        assert!(cover_region.inside(&donut_region).each().is_empty());
        assert_eq!(cover_region.not_inside(&donut_region).each(), &[cover]);
        assert!(cover_region
            .covering(&donut_region, 1, usize::MAX)
            .each()
            .is_empty());
        assert!(donut_region
            .covering(&cover_region, 1, usize::MAX)
            .each()
            .is_empty());
        let big = Region::from_raw(vec![rect(0, 0, 10, 10)]);
        assert_eq!(
            donut_region.inside(&big).each(),
            &[donut.normalized().unwrap()]
        );
    }
}
