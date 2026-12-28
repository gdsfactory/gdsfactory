//! Planar regions and a builder for assembling them.
//!
//! [`Region`] is a finished area: a collection of normalized polygons whose
//! contours are simple. Their interiors do not
//! overlap and no boundaries share an edge. Boundaries may touch at isolated
//! vertices, including a hole touching its outer contour. [`RegionBuilder`] is
//! the editable form for accumulating polygons before merging them into a
//! `Region`.

use std::cell::OnceCell;
use std::fmt;
use std::sync::OnceLock;

mod advanced;
pub mod edges;
mod finish;
mod minkowski;
mod ops;
mod raster;
mod shape;
mod sizing;

use crate::geometry::boolean;
use crate::geometry::boolean::{BooleanRule, FillRule};
use crate::geometry::in_range;
use crate::geometry::index::BoxTree;
use crate::geometry::{Bbox, Contour, PointLocation, Polygon, ValidationError, Vec2};

/// A planar region: a collection of polygons with KLayout-style raw and merged
/// views.
///
/// The stored polygons are the *raw* polygons: every `insert` appends one
/// and preserves it. With `merged_semantics` enabled (the default), queries
/// and geometry operations use the merged envelope; with it disabled they use
/// the raw polygons directly and overlapping area is counted more than once.
/// The merged form is cached until the next mutation. `bounding_box` is the
/// exception: it always unions the raw inserted polygons without merging.
#[derive(Clone, Copy, Debug)]
struct RegionMetrics {
    signed_area2: i128,
    area: f64,
    perimeter: f64,
    bbox: Bbox,
}

pub struct Region {
    polygons: Vec<Polygon>,
    merged_cache: OnceLock<Vec<Polygon>>,
    metrics_cache: OnceLock<RegionMetrics>,
    merged_semantics: bool,
    /// Whether the stored polygons are in a merged state (the KLayout state
    /// flag, not a recomputation of geometry).
    merged_state: bool,
    min_coherence: bool,
    strict_handling: bool,
    join_properties_on_merge: bool,
    base_verbosity: i32,
}

impl Clone for Region {
    fn clone(&self) -> Self {
        Self {
            polygons: self.polygons.clone(),
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: self.merged_semantics,
            merged_state: self.merged_state,
            min_coherence: self.min_coherence,
            strict_handling: self.strict_handling,
            join_properties_on_merge: self.join_properties_on_merge,
            base_verbosity: self.base_verbosity,
        }
    }
}

impl fmt::Debug for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Region")
            .field("polygons", &self.polygons)
            .field("merged_semantics", &self.merged_semantics)
            .field("merged_state", &self.merged_state)
            .finish()
    }
}

impl Default for Region {
    fn default() -> Self {
        Self {
            polygons: Vec::new(),
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: true,
            merged_state: true,
            min_coherence: false,
            strict_handling: false,
            join_properties_on_merge: false,
            base_verbosity: 30,
        }
    }
}

impl Region {
    /// The empty region.
    pub fn empty() -> Self {
        Self::default()
    }

    /// Builds a region from raw boundary walks.
    ///
    /// The walks may overlap or self-intersect and need not use consistent
    /// winding. `fill_rule` decides which points are in the resulting area,
    /// using each walk's stored orientation; the rule is not retained. Walks
    /// with fewer than three vertices contribute no area. Coordinates outside
    /// the kernel's arithmetic contract are rejected.
    pub fn from_walks(walks: &[Contour], fill_rule: FillRule) -> Result<Self, ValidationError> {
        for walk in walks {
            for point in walk.iter().copied() {
                if !in_range(point.x) || !in_range(point.y) {
                    return Err(ValidationError::CoordinateOutOfRange { point });
                }
            }
        }
        Ok(Self::from_shapes(boolean::fill_walks(walks, fill_rule)))
    }

    /// Builds a region from polygon components.
    ///
    /// Every input polygon is validated first. Valid polygons may overlap or
    /// share edges. If any edge is diagonal, all polygons are resolved in a
    /// single overlay to avoid rounding intermediate intersections.
    pub fn new(polygons: Vec<Polygon>) -> Result<Self, ValidationError> {
        for polygon in &polygons {
            polygon.validate()?;
        }
        let normalized = polygons
            .into_iter()
            .map(|polygon| {
                polygon
                    .normalized()
                    .expect("a validated polygon must normalize")
            })
            .collect();
        Ok(Self::from_shapes(union_all(normalized)))
    }

    /// Builds a region from raw polygons without validation or merging.
    ///
    /// This is the KLayout `Region(Polygon[])`/`insert` construction: the
    /// polygons are stored as given, `each()` returns them in order, and
    /// queries resolve them on demand when `merged_semantics` is enabled.
    pub fn from_raw(polygons: Vec<Polygon>) -> Self {
        // A raw invalid polygon still needs resolving, even when it is alone.
        let merged_state = polygons.len() <= 1 && polygons.iter().all(polygon_is_valid_fast);
        Self {
            polygons,
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: true,
            merged_state,
            min_coherence: false,
            strict_handling: false,
            join_properties_on_merge: false,
            base_verbosity: 30,
        }
    }

    /// Appends a raw polygon. The region becomes unmerged unless it was empty
    /// and the polygon is valid.
    pub fn insert(&mut self, polygon: Polygon) {
        let was_empty = self.polygons.is_empty();
        let valid = polygon_is_valid_fast(&polygon);
        self.polygons.push(polygon);
        self.invalidate();
        self.merged_state = was_empty && valid;
    }

    /// Removes every polygon.
    pub fn clear(&mut self) {
        self.polygons.clear();
        self.invalidate();
        self.merged_state = true;
    }

    /// The merged polygon components (the resolved area).
    ///
    /// Existing kernel callers use this as the canonical resolved view; it is
    /// always merged, independent of `merged_semantics`.
    pub fn components(&self) -> &[Polygon] {
        self.merged_components()
    }

    fn merged_components(&self) -> &[Polygon] {
        self.merged_cache
            .get_or_init(|| merge_polygons(&self.polygons, self.min_coherence))
    }

    /// The polygons used by geometry queries and operations.
    fn effective(&self) -> &[Polygon] {
        if self.merged_semantics {
            self.merged_components()
        } else {
            &self.polygons
        }
    }

    fn invalidate(&mut self) {
        self.merged_cache = OnceLock::new();
        self.metrics_cache = OnceLock::new();
    }

    fn metrics(&self) -> &RegionMetrics {
        self.metrics_cache.get_or_init(|| {
            let effective = self.effective();
            let mut signed_area2 = 0_i128;
            let mut area = 0.0_f64;
            let mut perimeter = 0.0_f64;
            let mut bbox = Bbox::EMPTY;
            for polygon in effective {
                signed_area2 += polygon.signed_area2();
                area += polygon.area();
                perimeter += polygon.perimeter();
                bbox = bbox.union(polygon.bounding_box());
            }
            RegionMetrics {
                signed_area2,
                area,
                perimeter,
                bbox,
            }
        })
    }

    /// The raw polygons, as inserted (KLayout `each()`).
    pub fn each(&self) -> &[Polygon] {
        &self.polygons
    }

    /// The polygons after merged semantics (KLayout `each_merged()`).
    pub fn each_merged(&self) -> &[Polygon] {
        self.effective()
    }

    pub fn min_coherence(&self) -> bool {
        self.min_coherence
    }
    pub fn set_min_coherence(&mut self, enabled: bool) {
        if self.min_coherence != enabled {
            self.min_coherence = enabled;
            self.invalidate();
        }
    }
    pub fn strict_handling(&self) -> bool {
        self.strict_handling
    }
    pub fn set_strict_handling(&mut self, enabled: bool) {
        self.strict_handling = enabled;
    }
    pub fn join_properties_on_merge(&self) -> bool {
        self.join_properties_on_merge
    }
    pub fn set_join_properties_on_merge(&mut self, enabled: bool) {
        self.join_properties_on_merge = enabled;
    }
    pub fn base_verbosity(&self) -> i32 {
        self.base_verbosity
    }
    pub fn set_base_verbosity(&mut self, verbosity: i32) {
        self.base_verbosity = verbosity;
    }
    /// The region is always flat in this kernel.
    pub fn is_deep(&self) -> bool {
        false
    }
    pub fn hier_count(&self) -> usize {
        self.count()
    }
    pub fn has_valid_polygons(&self) -> bool {
        true
    }
    pub fn flatten(&mut self) -> &mut Self {
        self
    }
    pub fn enable_progress(&self, _label: &str) {}
    pub fn disable_progress(&self) {}

    /// Whether merged semantics is enabled.
    pub fn merged_semantics(&self) -> bool {
        self.merged_semantics
    }

    /// Enables or disables merged semantics.
    pub fn set_merged_semantics(&mut self, enabled: bool) {
        self.merged_semantics = enabled;
        self.metrics_cache = OnceLock::new();
    }

    /// Whether the region is in the merged state.
    pub fn is_merged(&self) -> bool {
        self.merged_state
    }

    /// Merges the region in place and returns it.
    pub fn merge(&mut self) -> &mut Self {
        if self.merged_state {
            return self;
        }
        let merged = merge_polygons(&self.polygons, self.min_coherence);
        self.polygons = merged;
        self.invalidate();
        self.merged_state = true;
        self
    }

    /// Merges with explicit `min_coherence` and overlap wrap count options.
    pub fn merged_with_options(&self, min_coherence: bool, min_wc: usize) -> Self {
        if min_wc > 1 {
            let mut result = self.merged_with(min_wc);
            result.min_coherence = min_coherence;
            result.invalidate();
            return result;
        }
        if self.merged_state && min_coherence == self.min_coherence {
            return self.clone();
        }
        Self {
            polygons: merge_polygons(&self.polygons, min_coherence),
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: self.merged_semantics,
            merged_state: true,
            min_coherence,
            strict_handling: self.strict_handling,
            join_properties_on_merge: self.join_properties_on_merge,
            base_verbosity: self.base_verbosity,
        }
    }

    /// Merges in place with explicit `min_coherence` and wrap count.
    pub fn merge_with_options(&mut self, min_coherence: bool, min_wc: usize) -> &mut Self {
        if min_wc > 1 {
            *self = self.merged_with_options(min_coherence, min_wc);
            return self;
        }
        let merged = merge_polygons(&self.polygons, min_coherence);
        self.polygons = merged;
        self.invalidate();
        self.merged_state = true;
        self
    }

    /// Returns a merged copy without modifying self.
    pub fn merged(&self) -> Self {
        if self.merged_state {
            return self.clone();
        }
        Self {
            polygons: self.merged_components().to_vec(),
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: self.merged_semantics,
            merged_state: true,
            min_coherence: self.min_coherence,
            strict_handling: self.strict_handling,
            join_properties_on_merge: self.join_properties_on_merge,
            base_verbosity: self.base_verbosity,
        }
    }

    /// Consumes the region and returns its merged polygon components.
    pub fn into_polygons(self) -> Vec<Polygon> {
        self.merged_components().to_vec()
    }

    /// The number of raw polygons (KLayout `count`/`len`).
    pub fn len(&self) -> usize {
        self.polygons.len()
    }

    /// The number of raw polygons.
    pub fn count(&self) -> usize {
        self.polygons.len()
    }

    /// Whether the region contains no polygons.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Iterates over the raw polygons.
    pub fn iter(&self) -> std::slice::Iter<'_, Polygon> {
        self.polygons.iter()
    }

    /// Twice the signed area, accumulated from the effective components.
    pub fn signed_area2(&self) -> i128 {
        self.metrics().signed_area2
    }

    /// The unsigned area as an `f64`.
    pub fn area(&self) -> f64 {
        self.metrics().area
    }

    /// The area restricted to a rectangle.
    pub fn area_in(&self, rect: Bbox) -> f64 {
        if rect.width() <= 0 || rect.height() <= 0 {
            return 0.0;
        }
        if !self.merged_semantics {
            return self
                .polygons
                .iter()
                .map(|polygon| clip_area(polygon, rect))
                .sum();
        }
        let mut result = 0.0;
        for polygon in self.effective() {
            result += clip_area(polygon, rect);
        }
        result
    }

    /// The Euclidean boundary length of all effective components.
    pub fn perimeter(&self) -> f64 {
        self.metrics().perimeter
    }

    /// The smallest box containing every polygon as inserted, read without
    /// merging them; empty for an empty region.
    pub fn bounding_box(&self) -> Bbox {
        self.polygons.iter().fold(Bbox::EMPTY, |bbox, polygon| {
            bbox.union(polygon.bounding_box())
        })
    }

    /// Classifies a point against the whole region.
    ///
    /// A point on any boundary is [`PointLocation::Boundary`]. Otherwise the
    /// point is inside when it is inside any component.
    pub fn point_in_region(&self, point: Vec2) -> PointLocation {
        if !self.metrics().bbox.contains(point) {
            return PointLocation::Outside;
        }
        let mut inside = false;
        for polygon in self.effective() {
            match polygon.point_in_polygon(point) {
                PointLocation::Boundary => return PointLocation::Boundary,
                PointLocation::Inside => inside = true,
                PointLocation::Outside => {}
            }
        }
        if inside {
            PointLocation::Inside
        } else {
            PointLocation::Outside
        }
    }

    /// Whether `point` is inside the region or on its boundary.
    pub fn contains(&self, point: Vec2) -> bool {
        self.point_in_region(point) != PointLocation::Outside
    }

    /// Applies a Boolean operation to two regions.
    pub fn boolean(&self, other: &Region, rule: BooleanRule) -> Self {
        Self::from_shapes(boolean::overlay_normalized(
            self.components(),
            other.components(),
            rule,
            FillRule::NonZero,
        ))
    }

    /// The area covered by either region.
    pub fn union(&self, other: &Region) -> Self {
        self.boolean(other, BooleanRule::Union)
    }

    /// The area covered by both regions.
    pub fn intersection(&self, other: &Region) -> Self {
        self.boolean(other, BooleanRule::Intersection)
    }

    /// The area covered by this region but not by `other`.
    pub fn difference(&self, other: &Region) -> Self {
        self.boolean(other, BooleanRule::Difference)
    }

    /// The area covered by exactly one of the two regions.
    pub fn xor(&self, other: &Region) -> Self {
        self.boolean(other, BooleanRule::Xor)
    }

    /// Returns the region covered by at least `min_wc` raw polygons.
    ///
    /// `min_wc = 1` is the ordinary union. Larger values keep only wraps with
    /// that much overlap; the implementation maintains the thresholded
    /// coverage incrementally with boolean operations.
    pub fn merged_with(&self, min_wc: usize) -> Region {
        if min_wc <= 1 {
            return self.merged();
        }
        let raw: Vec<Polygon> = self.each().iter().filter_map(Polygon::normalized).collect();
        if raw.len() < min_wc {
            let mut empty = Region::empty();
            empty.set_merged_semantics(self.merged_semantics());
            return empty;
        }
        let mut thresholds: Vec<Option<Region>> = vec![None; min_wc + 1];
        for polygon in raw {
            let single = Region::from_shapes(vec![polygon]);
            for j in (2..=min_wc).rev() {
                let intersection = match &thresholds[j - 1] {
                    Some(previous) => previous.intersection(&single),
                    None => Region::empty(),
                };
                let combined = match thresholds[j].take() {
                    Some(previous) => previous.union(&intersection),
                    None => intersection,
                };
                thresholds[j] = Some(combined);
            }
            thresholds[1] = Some(match thresholds[1].take() {
                Some(previous) => previous.union(&single),
                None => single,
            });
        }
        let mut result = thresholds[min_wc].take().unwrap_or_default();
        result.set_merged_semantics(self.merged_semantics());
        result
    }

    /// `join` / `+`: combines the raw polygons of both regions without merging.
    pub fn join(&self, other: &Region) -> Self {
        let mut polygons = self.effective().to_vec();
        polygons.extend(other.effective().iter().cloned());
        let mutated = !polygons.is_empty();
        Self {
            polygons,
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: self.merged_semantics,
            merged_state: !mutated,
            min_coherence: self.min_coherence,
            strict_handling: self.strict_handling,
            join_properties_on_merge: self.join_properties_on_merge,
            base_verbosity: self.base_verbosity,
        }
    }

    /// `+=` / `join_with`: appends the other region's polygons in place.
    pub fn join_with(&mut self, other: &Region) -> &mut Self {
        let was_empty = self.polygons.is_empty();
        self.polygons.extend(other.effective().iter().cloned());
        self.invalidate();
        self.merged_state = was_empty && other.is_merged();
        self
    }

    /// `&=` / `and_with`: intersection in place.
    pub fn and_with(&mut self, other: &Region) -> &mut Self {
        let result = self.intersection(other);
        *self = result;
        self
    }

    /// `|=` / `or_with`: union in place.
    pub fn or_with(&mut self, other: &Region) -> &mut Self {
        let result = self.union(other);
        *self = result;
        self
    }

    /// `-=` / `not_with`: difference in place.
    pub fn not_with(&mut self, other: &Region) -> &mut Self {
        let result = self.difference(other);
        *self = result;
        self
    }

    /// `^=` / `xor_with`: symmetric difference in place.
    pub fn xor_with(&mut self, other: &Region) -> &mut Self {
        let result = self.xor(other);
        *self = result;
        self
    }

    /// Wraps resolved overlay shapes.
    pub(crate) fn from_shapes(polygons: Vec<Polygon>) -> Self {
        Self {
            polygons,
            merged_cache: OnceLock::new(),
            metrics_cache: OnceLock::new(),
            merged_semantics: true,
            merged_state: true,
            min_coherence: false,
            strict_handling: false,
            join_properties_on_merge: false,
            base_verbosity: 30,
        }
    }
}

/// Resolves raw polygons into their merged envelope.
fn polygon_is_valid_fast(polygon: &Polygon) -> bool {
    let points = polygon.outer.points();
    if polygon.holes.is_empty() && points.len() <= 4 {
        if points.len() < 3 {
            return false;
        }
        // Triangles and convex quads cannot self-intersect when their signed
        // area is non-zero; concave quads still need full validation.
        let mut positive = false;
        let mut negative = false;
        for index in 0..points.len() {
            let a = points[(index + points.len() - 1) % points.len()];
            let b = points[index];
            let c = points[(index + 1) % points.len()];
            let cross = (i128::from(b.x) - i128::from(a.x)) * (i128::from(c.y) - i128::from(b.y))
                - (i128::from(b.y) - i128::from(a.y)) * (i128::from(c.x) - i128::from(b.x));
            if cross > 0 {
                positive = true;
            } else if cross < 0 {
                negative = true;
            }
        }
        if !(positive && negative) {
            return polygon.signed_area2() != 0;
        }
    }
    polygon.is_valid()
}

/// Resolves one invalid polygon: its outer contour with NonZero fill, then
/// its explicit holes subtracted as exclusions rather than wound contours.
fn resolve_invalid_polygon(polygon: &Polygon) -> Vec<Polygon> {
    let outer = boolean::fill_walks(std::slice::from_ref(&polygon.outer), FillRule::NonZero);
    if polygon.holes.is_empty() {
        return outer;
    }
    let holes: Vec<Polygon> = polygon.holes.iter().cloned().map(Polygon::from).collect();
    boolean::boolean(&outer, &holes, BooleanRule::Difference, FillRule::NonZero)
}

fn merge_polygons(polygons: &[Polygon], min_coherence: bool) -> Vec<Polygon> {
    if polygons.iter().all(polygon_is_valid_fast) {
        let normalized: Vec<Polygon> = polygons.iter().filter_map(Polygon::normalized).collect();
        if normalized.len() == polygons.len() {
            let merged = union_all(normalized);
            return if min_coherence {
                merged
            } else {
                join_touching_components(merged)
            };
        }
    }
    // Raw invalid (self-intersecting) polygons are resolved with winding fill.
    // Each one on its own: in one fill with its neighbours, a contour that
    // runs the other way would cancel their material instead of adding to it.
    let mut resolved = Vec::with_capacity(polygons.len());
    for polygon in polygons {
        if polygon_is_valid_fast(polygon) {
            if let Some(normalized) = polygon.normalized() {
                resolved.push(normalized);
                continue;
            }
        }
        resolved.extend(resolve_invalid_polygon(polygon));
    }
    let merged = union_all(resolved);
    if min_coherence {
        merged
    } else {
        join_touching_components(merged)
    }
}

/// KLayout's default minimum-coherence merge joins components which touch at
/// isolated boundary points into one self-touching contour (the touch point
/// appears twice). Simple polygons only touch at vertices; for a vertex
/// touching an edge interior we first split the edge at that point.
fn join_touching_components(polygons: Vec<Polygon>) -> Vec<Polygon> {
    let n = polygons.len();
    if n < 2 {
        return polygons;
    }
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut parent: Vec<usize> = (0..n).collect();
    let mut joined_any = false;
    let vertex_capacity: usize = polygons.iter().map(|polygon| polygon.outer.0.len()).sum();
    let mut vertex_owner: std::collections::HashMap<Vec2, usize> =
        std::collections::HashMap::with_capacity(vertex_capacity);
    for (index, polygon) in polygons.iter().enumerate() {
        for &point in polygon.outer.points() {
            if let Some(&other) = vertex_owner.get(&point) {
                let a = find(&mut parent, index);
                let b = find(&mut parent, other);
                if a != b {
                    parent[a] = b;
                    joined_any = true;
                }
            } else {
                vertex_owner.insert(point, index);
            }
        }
    }
    // Isolated vertex-on-edge touches are common at L-shaped corners. Check
    // them only for modest component counts to keep merges of many disjoint
    // polygons linear.
    if n <= 256 {
        let indexes: Vec<OnceCell<EdgeIndex>> = (0..n).map(|_| OnceCell::new()).collect();
        // Whether a vertex of `from` lies on the outer contour of `onto`.
        let touches = |from: usize, onto: usize| {
            let index = indexes[onto].get_or_init(|| EdgeIndex::new(&polygons[onto].outer));
            let points = polygons[from].outer.points();
            points.iter().any(|&point| index.touches(point))
        };
        for i in 0..n {
            let bi = polygons[i].bounding_box();
            for j in (i + 1)..n {
                if !bi.overlaps(&polygons[j].bounding_box()) {
                    continue;
                }
                if find(&mut parent, i) == find(&mut parent, j) {
                    continue;
                }
                if touches(j, i) || touches(i, j) {
                    let a = find(&mut parent, i);
                    let b = find(&mut parent, j);
                    parent[a] = b;
                    joined_any = true;
                }
            }
        }
    }
    if !joined_any {
        return polygons;
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for i in 0..n {
        let root = find(&mut parent, i);
        groups.entry(root).or_default().push(i);
    }
    let mut result = Vec::with_capacity(n);
    for (_, members) in groups {
        if members.len() == 1 {
            result.push(polygons[members[0]].clone());
            continue;
        }
        let (combined, combined_holes, remaining) = splice_group(&polygons, &members);
        result.push(Polygon::new(Contour(combined), combined_holes));
        for index in remaining {
            result.push(polygons[index].clone());
        }
    }
    result
}

/// Splices the outer contours of `members` (indices into `polygons`) into one
/// contour starting from the first member. Passes over the remaining members
/// in order, splicing each one that touches the contour built so far, until a
/// pass splices nothing. Returns the contour, its holes and the members left
/// over.
///
/// A member can only touch the contour through a member with an overlapping
/// box, so after a member is spliced its box-overlapping neighbours are marked
/// dirty; the others wait until one of their neighbours is spliced.
fn splice_group(polygons: &[Polygon], members: &[usize]) -> (Vec<Vec2>, Vec<Contour>, Vec<usize>) {
    let mut combined = polygons[members[0]].outer.0.clone();
    let mut combined_holes = polygons[members[0]].holes.clone();
    let boxes: Vec<Bbox> = members
        .iter()
        .map(|&index| Bbox::from_points(polygons[index].outer.iter().copied()))
        .collect();
    let tree = BoxTree::new(boxes.iter().copied());
    let mut dirty = vec![false; members.len()];
    mark_neighbors(&tree, &boxes, 0, &mut dirty);
    let mut remaining: Vec<usize> = (1..members.len()).collect();
    while !remaining.is_empty() {
        let mut progressed = false;
        let mut pos = 0;
        while pos < remaining.len() {
            let k = remaining[pos];
            if dirty[k] {
                dirty[k] = false;
                if try_splice_contour(&mut combined, &polygons[members[k]].outer.0) {
                    combined_holes.extend(polygons[members[k]].holes.iter().cloned());
                    remaining.remove(pos);
                    progressed = true;
                    mark_neighbors(&tree, &boxes, k, &mut dirty);
                    continue;
                }
            }
            pos += 1;
        }
        if !progressed {
            break;
        }
    }
    (
        combined,
        combined_holes,
        remaining.into_iter().map(|k| members[k]).collect(),
    )
}

fn mark_neighbors(tree: &BoxTree, boxes: &[Bbox], k: usize, dirty: &mut [bool]) {
    tree.query(boxes[k], |id| {
        let id = id as usize;
        if id != k {
            dirty[id] = true;
        }
    });
}

/// The retry-all order `splice_group` is tested against.
#[cfg(test)]
fn splice_group_retry_all(
    polygons: &[Polygon],
    members: &[usize],
) -> (Vec<Vec2>, Vec<Contour>, Vec<usize>) {
    let mut combined = polygons[members[0]].outer.0.clone();
    let mut combined_holes = polygons[members[0]].holes.clone();
    let mut remaining: Vec<usize> = (1..members.len()).collect();
    while !remaining.is_empty() {
        let mut progressed = false;
        let mut pos = 0;
        while pos < remaining.len() {
            let k = remaining[pos];
            if try_splice_contour(&mut combined, &polygons[members[k]].outer.0) {
                combined_holes.extend(polygons[members[k]].holes.iter().cloned());
                remaining.remove(pos);
                progressed = true;
                continue;
            }
            pos += 1;
        }
        if !progressed {
            break;
        }
    }
    (
        combined,
        combined_holes,
        remaining.into_iter().map(|k| members[k]).collect(),
    )
}

fn try_splice_contour(combined: &mut Vec<Vec2>, other: &[Vec2]) -> bool {
    let mut contact: Option<(Vec2, usize, usize, Vec<Vec2>)> = None;
    'shared: for (ib, &p) in other.iter().enumerate() {
        if let Some(ia) = combined.iter().position(|&q| q == p) {
            contact = Some((p, ia, ib, other.to_vec()));
            break 'shared;
        }
        if insert_on_edge(combined, p) {
            if let Some(ia) = combined.iter().position(|&q| q == p) {
                contact = Some((p, ia, ib, other.to_vec()));
                break 'shared;
            }
        }
    }
    if contact.is_none() {
        let mut split_other = other.to_vec();
        for &p in combined.iter() {
            if insert_on_edge(&mut split_other, p) {
                if let Some(ib) = split_other.iter().position(|&q| q == p) {
                    let ia = combined.iter().position(|&q| q == p).unwrap();
                    contact = Some((p, ia, ib, split_other.clone()));
                    break;
                }
            }
        }
    }
    if let Some((p, ia, ib, b_contour)) = contact {
        splice_cycles(combined, &b_contour, ia, ib, p);
        true
    } else {
        false
    }
}

fn splice_cycles(a: &mut Vec<Vec2>, b: &[Vec2], ia: usize, ib: usize, p: Vec2) {
    let old = std::mem::take(a);
    let n = old.len();
    let m = b.len();
    let mut merged = Vec::with_capacity(n + m);
    merged.push(p);
    for k in 1..m {
        merged.push(b[(ib + k) % m]);
    }
    merged.push(p);
    for k in 1..n {
        merged.push(old[(ia + k) % n]);
    }
    *a = merged;
}

/// The edges of a contour in a box index, to find the ones at a point.
struct EdgeIndex {
    edges: Vec<(Vec2, Vec2)>,
    tree: BoxTree,
}

impl EdgeIndex {
    fn new(contour: &Contour) -> Self {
        let points = contour.points();
        let next = points.iter().cycle().skip(1);
        let edges: Vec<(Vec2, Vec2)> = points.iter().copied().zip(next.copied()).collect();
        let tree = BoxTree::new(edges.iter().map(|&(a, b)| Bbox::from_points([a, b])));
        Self { edges, tree }
    }

    /// Whether `point` lies on an edge, ends included.
    fn touches(&self, point: Vec2) -> bool {
        self.tree.query_while(Bbox::from_points([point]), |id| {
            let (a, b) = self.edges[id as usize];
            point_on_edge(point, a, b)
        })
    }
}

fn point_on_edge(point: Vec2, a: Vec2, b: Vec2) -> bool {
    let (px, py) = (i128::from(point.x), i128::from(point.y));
    let (ax, ay) = (i128::from(a.x), i128::from(a.y));
    let (bx, by) = (i128::from(b.x), i128::from(b.y));
    let cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
    let dot = (px - ax) * (px - bx) + (py - ay) * (py - by);
    cross == 0 && dot <= 0
}

fn insert_on_edge(contour: &mut Vec<Vec2>, point: Vec2) -> bool {
    let n = contour.len();
    if n == 0 || contour.iter().any(|&q| q == point) {
        return false;
    }
    let px = i128::from(point.x);
    let py = i128::from(point.y);
    for i in 0..n {
        let a = contour[i];
        let b = contour[(i + 1) % n];
        let ax = i128::from(a.x);
        let ay = i128::from(a.y);
        let bx = i128::from(b.x);
        let by = i128::from(b.y);
        let cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax);
        if cross != 0 {
            continue;
        }
        let dot = (px - ax) * (px - bx) + (py - ay) * (py - by);
        if dot < 0 {
            contour.insert(i + 1, point);
            return true;
        }
    }
    false
}

/// The area of `polygon` clipped to `rect`.
fn clip_area(polygon: &Polygon, rect: Bbox) -> f64 {
    if rect.is_empty()
        || rect.width() <= 0
        || rect.height() <= 0
        || !polygon.bounding_box().overlaps(&rect)
    {
        return 0.0;
    }
    let clip = Polygon::new(
        Contour(vec![
            Vec2::new(rect.min.x, rect.min.y),
            Vec2::new(rect.max.x, rect.min.y),
            Vec2::new(rect.max.x, rect.max.y),
            Vec2::new(rect.min.x, rect.max.y),
        ]),
        Vec::new(),
    );
    let clipped = boolean::boolean(
        std::slice::from_ref(polygon),
        &[clip],
        BooleanRule::Intersection,
        FillRule::NonZero,
    );
    clipped.iter().map(Polygon::area).sum()
}

impl AsRef<[Polygon]> for Region {
    fn as_ref(&self) -> &[Polygon] {
        self.components()
    }
}

impl From<Region> for Vec<Polygon> {
    fn from(region: Region) -> Self {
        region.into_polygons()
    }
}

impl TryFrom<Vec<Polygon>> for Region {
    type Error = ValidationError;

    fn try_from(polygons: Vec<Polygon>) -> Result<Self, Self::Error> {
        Self::new(polygons)
    }
}

impl TryFrom<Polygon> for Region {
    type Error = ValidationError;

    fn try_from(polygon: Polygon) -> Result<Self, Self::Error> {
        Self::new(vec![polygon])
    }
}

impl<'a> IntoIterator for &'a Region {
    type Item = &'a Polygon;
    type IntoIter = std::slice::Iter<'a, Polygon>;

    fn into_iter(self) -> Self::IntoIter {
        self.polygons.iter()
    }
}

impl IntoIterator for Region {
    type Item = Polygon;
    type IntoIter = std::vec::IntoIter<Polygon>;

    fn into_iter(self) -> Self::IntoIter {
        self.polygons.into_iter()
    }
}

/// A balanced fold saves memory on dense inputs, but rounding intermediate
/// crossings can make the result depend on insertion order. With axis-aligned
/// edges every intermediate crossing stays on the grid.
fn union_all(polygons: Vec<Polygon>) -> Vec<Polygon> {
    if polygons.len() <= 1 {
        return polygons;
    }
    // One overlay sweep is substantially faster than a balanced fold and is
    // deterministic for both axis-aligned and diagonal edges.
    boolean::overlay_normalized(&polygons, &[], BooleanRule::Union, FillRule::NonZero)
}

/// An editable accumulator for polygons that will become a [`Region`].
///
/// Insertion is infallible and does not validate or merge. [`Self::build`]
/// performs validation and one batch union, so a sequence of inserts does
/// not re-normalize after each one.
#[derive(Clone, Debug, Default)]
pub struct RegionBuilder {
    polygons: Vec<Polygon>,
}

impl RegionBuilder {
    /// An empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty builder with room for `capacity` polygons.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            polygons: Vec::with_capacity(capacity),
        }
    }

    /// Adds a polygon to be validated and merged by [`Self::build`].
    pub fn insert(&mut self, polygon: Polygon) -> &mut Self {
        self.polygons.push(polygon);
        self
    }

    /// Adds several polygons to be validated and merged by [`Self::build`].
    pub fn extend<I: IntoIterator<Item = Polygon>>(&mut self, polygons: I) -> &mut Self {
        self.polygons.extend(polygons);
        self
    }

    /// The number of polygons accumulated.
    pub fn len(&self) -> usize {
        self.polygons.len()
    }

    /// Whether no polygons have been accumulated.
    pub fn is_empty(&self) -> bool {
        self.polygons.is_empty()
    }

    /// Validates and merges every inserted polygon into a `Region`.
    pub fn build(self) -> Result<Region, ValidationError> {
        Region::new(self.polygons)
    }
}

impl Extend<Polygon> for RegionBuilder {
    fn extend<I: IntoIterator<Item = Polygon>>(&mut self, iter: I) {
        self.polygons.extend(iter);
    }
}

impl FromIterator<Polygon> for RegionBuilder {
    fn from_iter<T: IntoIterator<Item = Polygon>>(iter: T) -> Self {
        Self {
            polygons: iter.into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use super::*;
    use crate::geometry::boolean::FillRule;
    use crate::geometry::{Scalar, SegmentRelation, COORD_MAX};

    fn v(x: Scalar, y: Scalar) -> Vec2 {
        Vec2::new(x, y)
    }

    fn square(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Contour {
        Contour(vec![v(x0, y0), v(x1, y0), v(x1, y1), v(x0, y1)])
    }

    fn square_polygon(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Polygon {
        square(x0, y0, x1, y1).into()
    }

    fn reversed(contour: &Contour) -> Contour {
        let mut contour = contour.clone();
        contour.0.reverse();
        contour
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    fn compare_contours(a: &Contour, b: &Contour) -> Ordering {
        a.iter()
            .map(|point| (point.x, point.y))
            .cmp(b.iter().map(|point| (point.x, point.y)))
    }

    fn compare_holes(a: &[Contour], b: &[Contour]) -> Ordering {
        a.iter()
            .zip(b)
            .map(|(left, right)| compare_contours(left, right))
            .find(|ordering| *ordering != Ordering::Equal)
            .unwrap_or_else(|| a.len().cmp(&b.len()))
    }

    fn compare_polygons(a: &Polygon, b: &Polygon) -> Ordering {
        compare_contours(&a.outer, &b.outer).then_with(|| compare_holes(&a.holes, &b.holes))
    }

    fn assert_same_region(actual: &Region, expected: &Region) {
        fn ordered(region: &Region) -> Vec<Polygon> {
            let mut polygons = region.components().to_vec();
            for polygon in &mut polygons {
                polygon.holes.sort_by(compare_contours);
            }
            polygons.sort_by(compare_polygons);
            polygons
        }

        assert_eq!(ordered(actual), ordered(expected));
    }

    fn assert_region_invariants(region: &Region) {
        for polygon in region.iter() {
            assert_eq!(polygon.normalized().as_ref(), Some(polygon));
            let outer = Polygon::from(polygon.outer.clone());
            assert!(outer.is_valid(), "{polygon:?}");
            for hole in &polygon.holes {
                assert!(Polygon::from(hole.clone()).is_valid(), "{polygon:?}");
                for point in hole.iter() {
                    assert_ne!(
                        outer.point_in_polygon(*point),
                        PointLocation::Outside,
                        "{polygon:?}"
                    );
                }
                for edge_outer in polygon.outer.edges() {
                    for edge_hole in hole.edges() {
                        assert!(matches!(
                            edge_outer.segments_relation(edge_hole),
                            SegmentRelation::Disjoint | SegmentRelation::Touch(_)
                        ));
                    }
                }
            }
            for (index, hole) in polygon.holes.iter().enumerate() {
                let hole_polygon = Polygon::from(hole.clone());
                for other in &polygon.holes[index + 1..] {
                    for point in other.iter() {
                        assert_ne!(hole_polygon.point_in_polygon(*point), PointLocation::Inside);
                    }
                    for edge_a in hole.edges() {
                        for edge_b in other.edges() {
                            assert!(matches!(
                                edge_a.segments_relation(edge_b),
                                SegmentRelation::Disjoint | SegmentRelation::Touch(_)
                            ));
                        }
                    }
                }
            }
        }
        let components = region.components();
        for (index, a) in components.iter().enumerate() {
            for b in &components[index + 1..] {
                for point in a.contours().flat_map(|contour| contour.iter()) {
                    assert_ne!(b.point_in_polygon(*point), PointLocation::Inside);
                }
                for point in b.contours().flat_map(|contour| contour.iter()) {
                    assert_ne!(a.point_in_polygon(*point), PointLocation::Inside);
                }
                for edge_a in a.contours().flat_map(Contour::edges) {
                    for edge_b in b.contours().flat_map(Contour::edges) {
                        let relation = edge_a.segments_relation(edge_b);
                        assert!(
                            matches!(
                                relation,
                                SegmentRelation::Disjoint | SegmentRelation::Touch(_)
                            ),
                            "components overlap or share an edge: {relation:?}"
                        );
                    }
                }
            }
        }
    }

    fn square_region(x0: Scalar, y0: Scalar, x1: Scalar, y1: Scalar) -> Region {
        Region::from_walks(&[square(x0, y0, x1, y1)], FillRule::NonZero).unwrap()
    }

    #[test]
    fn boolean_methods_cover_all_operations() {
        let left = square_region(0, 0, 4, 4);
        let right = square_region(2, 0, 6, 4);

        let union = left.union(&right);
        assert_same_region(&union, &left.boolean(&right, BooleanRule::Union));
        assert_eq!(union.len(), 1);
        assert_close(union.area(), 24.0);
        assert_region_invariants(&union);

        let intersection = left.intersection(&right);
        assert_same_region(
            &intersection,
            &left.boolean(&right, BooleanRule::Intersection),
        );
        assert_eq!(intersection.len(), 1);
        assert_close(intersection.area(), 8.0);
        assert_region_invariants(&intersection);

        let difference = left.difference(&right);
        assert_same_region(&difference, &left.boolean(&right, BooleanRule::Difference));
        assert_eq!(difference.len(), 1);
        assert_close(difference.area(), 8.0);
        assert_region_invariants(&difference);

        let exclusive = left.xor(&right);
        assert_same_region(&exclusive, &left.boolean(&right, BooleanRule::Xor));
        assert_eq!(exclusive.len(), 2);
        assert_close(exclusive.area(), 16.0);
        assert_region_invariants(&exclusive);

        assert_same_region(&left.union(&left), &left);
        assert_same_region(&left.intersection(&left), &left);
        assert!(left.difference(&left).is_empty());
        assert!(left.xor(&left).is_empty());
    }

    #[test]
    fn boolean_methods_handle_empty_operands_and_order_disjoint_results() {
        let left = square_region(0, 0, 10, 10);
        let right = square_region(20, 0, 30, 10);
        let empty = Region::empty();

        assert_same_region(&left.union(&empty), &left);
        assert_same_region(&empty.union(&left), &left);
        assert_same_region(&left.intersection(&empty), &empty);
        assert_same_region(&left.difference(&empty), &left);
        assert_same_region(&empty.difference(&left), &empty);
        assert_same_region(&left.xor(&empty), &left);
        assert_same_region(&empty.xor(&left), &left);

        let first = left.union(&right);
        let second = right.union(&left);
        assert_same_region(&first, &second);
        assert_eq!(first.len(), 2);
        assert_region_invariants(&first);
    }

    #[test]
    fn boolean_methods_keep_holes() {
        let outer = square(0, 0, 20, 20);
        let hole = reversed(&square(5, 5, 15, 15));
        let donut = Region::from_walks(&[outer, hole], FillRule::NonZero).unwrap();
        let window = square_region(0, 0, 10, 20);

        let clipped = donut.intersection(&window);
        assert_close(clipped.area(), 200.0 - 50.0);
        assert_eq!(clipped.point_in_region(v(7, 10)), PointLocation::Outside);
        assert_eq!(clipped.point_in_region(v(3, 10)), PointLocation::Inside);
        assert_region_invariants(&clipped);

        let filled =
            donut.union(&Region::from_walks(&[square(5, 5, 15, 15)], FillRule::NonZero).unwrap());
        assert_close(filled.area(), 400.0);
        assert_region_invariants(&filled);
    }

    #[test]
    fn from_walks_normalizes_and_answers_queries() {
        let left = square(0, 0, 10, 10);
        let right = square(20, 0, 30, 10);
        let first = Region::from_walks(&[left.clone(), right.clone()], FillRule::NonZero).unwrap();
        let second = Region::from_walks(&[right, left], FillRule::NonZero).unwrap();

        assert_same_region(&first, &second);
        assert_eq!(first.len(), 2);
        assert!(!first.is_empty());
        assert_eq!(
            first.components()[0].bounding_box(),
            Bbox {
                min: v(0, 0),
                max: v(10, 10)
            }
        );
        assert_eq!(first.area(), 200.0);
        assert_eq!(first.perimeter(), 80.0);
        assert_eq!(
            first.bounding_box(),
            Bbox {
                min: v(0, 0),
                max: v(30, 10)
            }
        );
        assert_eq!(first.point_in_region(v(5, 5)), PointLocation::Inside);
        assert_eq!(first.point_in_region(v(10, 5)), PointLocation::Boundary);
        assert_eq!(first.point_in_region(v(15, 5)), PointLocation::Outside);
        assert!(first.contains(v(10, 5)));
        assert!(!first.contains(v(15, 5)));
        assert_region_invariants(&first);

        let polygons = first.clone().into_polygons();
        assert_eq!(polygons.len(), 2);
        assert_same_region(&Region::try_from(polygons).unwrap(), &first);
        assert_eq!(first.iter().count(), 2);
        assert_eq!((&first).into_iter().count(), 2);
        assert_eq!(first.into_iter().count(), 2);
        assert!(Region::empty().is_empty());
        assert_eq!(Region::empty().bounding_box(), Bbox::EMPTY);
    }

    #[test]
    fn walks_use_the_requested_fill_rule_and_winding() {
        let left = square(0, 0, 4, 4);
        let right = square(2, 0, 6, 4);
        let union = Region::from_walks(&[left.clone(), right.clone()], FillRule::NonZero).unwrap();
        let even_odd = Region::from_walks(&[left, right], FillRule::EvenOdd).unwrap();
        assert_eq!(union.len(), 1);
        assert_close(union.area(), 24.0);
        assert_eq!(even_odd.len(), 2);
        assert_close(even_odd.area(), 16.0);
        assert_eq!(even_odd.point_in_region(v(3, 2)), PointLocation::Outside);
        assert_eq!(even_odd.point_in_region(v(1, 2)), PointLocation::Inside);
        assert_region_invariants(&union);
        assert_region_invariants(&even_odd);

        let bow_tie = Contour(vec![v(0, 0), v(4, 4), v(0, 4), v(4, 0)]);
        let resolved = Region::from_walks(&[bow_tie], FillRule::EvenOdd).unwrap();
        assert_close(resolved.area(), 8.0);
        assert_eq!(resolved.point_in_region(v(2, 3)), PointLocation::Inside);
        assert_eq!(resolved.point_in_region(v(2, 1)), PointLocation::Inside);
        assert_region_invariants(&resolved);

        let counter_clockwise = square(0, 0, 10, 10);
        let clockwise = reversed(&counter_clockwise);
        let positives =
            Region::from_walks(std::slice::from_ref(&counter_clockwise), FillRule::Positive)
                .unwrap();
        let negatives = Region::from_walks(&[counter_clockwise], FillRule::Negative).unwrap();
        let positive_clockwise =
            Region::from_walks(std::slice::from_ref(&clockwise), FillRule::Positive).unwrap();
        let negative_clockwise = Region::from_walks(&[clockwise], FillRule::Negative).unwrap();
        assert_close(positives.area(), 100.0);
        assert!(negatives.is_empty());
        assert!(positive_clockwise.is_empty());
        assert_close(negative_clockwise.area(), 100.0);
    }

    #[test]
    fn winding_creates_holes() {
        let outer = square(0, 0, 20, 20);
        let first_hole = reversed(&square(2, 2, 6, 6));
        let second_hole = reversed(&square(10, 10, 16, 16));
        let a = Region::from_walks(
            &[outer.clone(), first_hole.clone(), second_hole.clone()],
            FillRule::NonZero,
        )
        .unwrap();
        let b = Region::from_walks(&[outer, second_hole, first_hole], FillRule::NonZero).unwrap();

        assert_same_region(&a, &b);
        assert_eq!(a.len(), 1);
        assert_eq!(a.components()[0].holes.len(), 2);
        assert_close(a.area(), 400.0 - 16.0 - 36.0);
        assert_eq!(a.point_in_region(v(12, 12)), PointLocation::Outside);
        assert_eq!(a.point_in_region(v(10, 10)), PointLocation::Boundary);
        assert_region_invariants(&a);
    }

    #[test]
    fn batch_union_is_independent_of_insertion_order_at_off_grid_crossings() {
        let a = square_polygon(0, 0, 4, 4);
        let b = square_polygon(3, 0, 6, 4);
        let c = Polygon::from(Contour(vec![v(1, 0), v(6, 0), v(6, 8)]));
        // The diagonal crosses y = 4 at x = 3.5. Pairwise unions can snap
        // this to different grid points depending on which pair merges first.
        let expected = Region::from_walks(
            &[a.outer.clone(), b.outer.clone(), c.outer.clone()],
            FillRule::NonZero,
        )
        .unwrap();
        for order in [
            [&a, &b, &c],
            [&a, &c, &b],
            [&b, &a, &c],
            [&b, &c, &a],
            [&c, &a, &b],
            [&c, &b, &a],
        ] {
            let builder: RegionBuilder = order.into_iter().cloned().collect();
            assert_same_region(&builder.build().unwrap(), &expected);
        }
    }

    #[test]
    fn new_validates_then_merges() {
        let overlapping =
            Region::new(vec![square_polygon(0, 0, 4, 4), square_polygon(2, 0, 6, 4)]).unwrap();
        assert_eq!(overlapping.len(), 1);
        assert_close(overlapping.area(), 24.0);
        assert_region_invariants(&overlapping);

        let edge_touching =
            Region::new(vec![square_polygon(0, 0, 4, 4), square_polygon(4, 0, 8, 4)]).unwrap();
        assert_eq!(edge_touching.len(), 1);
        assert_close(edge_touching.area(), 32.0);

        let point_touching =
            Region::new(vec![square_polygon(0, 0, 4, 4), square_polygon(4, 4, 8, 8)]).unwrap();
        assert_eq!(point_touching.len(), 2);
        assert_close(point_touching.area(), 32.0);
        assert_region_invariants(&point_touching);

        let clockwise = Region::new(vec![Polygon::from(reversed(&square(0, 0, 4, 4)))]).unwrap();
        assert_same_region(
            &clockwise,
            &Region::new(vec![square_polygon(0, 0, 4, 4)]).unwrap(),
        );
        assert_eq!(
            clockwise.components()[0].outer.orientation(),
            crate::geometry::Orientation::CounterClockwise
        );
    }

    #[test]
    fn invalid_polygons_and_bad_coordinates_are_errors() {
        let bow_tie = self_intersecting();
        assert!(matches!(
            Region::new(vec![bow_tie.clone()]),
            Err(ValidationError::SelfIntersection { .. })
        ));
        assert!(matches!(
            Region::new(vec![Polygon::from(Contour(vec![v(0, 0), v(1, 0)]))]),
            Err(ValidationError::DegenerateContour { .. })
        ));

        let outside = Contour(vec![v(COORD_MAX + 1, 0), v(0, 0), v(0, 1)]);
        assert_eq!(
            Region::from_walks(&[outside], FillRule::NonZero).unwrap_err(),
            ValidationError::CoordinateOutOfRange {
                point: v(COORD_MAX + 1, 0)
            }
        );
        assert_eq!(
            Region::new(vec![Polygon::from(Contour(vec![
                v(COORD_MAX + 1, 0),
                v(0, 0),
                v(0, 1)
            ]))])
            .unwrap_err(),
            ValidationError::CoordinateOutOfRange {
                point: v(COORD_MAX + 1, 0)
            }
        );
    }

    #[test]
    fn degenerate_and_empty_walks_produce_an_empty_region() {
        let none = Region::from_walks(&[], FillRule::NonZero).unwrap();
        let short = Region::from_walks(
            &[
                Contour::default(),
                Contour(vec![v(0, 0), v(1, 1)]),
                Contour(vec![v(2, 2); 3]),
                Contour(vec![v(0, 0), v(1, 0), v(2, 0)]),
            ],
            FillRule::EvenOdd,
        )
        .unwrap();
        assert!(none.is_empty());
        assert_same_region(&none, &short);
        assert_eq!(none.area(), 0.0);
        assert_eq!(none.point_in_region(v(0, 0)), PointLocation::Outside);
    }

    #[test]
    fn builder_accumulates_and_merges_in_one_batch() {
        let a = square_polygon(0, 0, 4, 4);
        let b = square_polygon(2, 0, 6, 4);
        let c = square_polygon(20, 0, 24, 4);
        let mut builder = RegionBuilder::with_capacity(3);
        assert!(builder.is_empty());
        builder.insert(a.clone()).insert(b.clone());
        builder.extend([c.clone()]);
        assert_eq!(builder.len(), 3);
        let built = builder.build().unwrap();
        let expected = Region::new(vec![a, b, c]).unwrap();
        assert_same_region(&built, &expected);
        assert_eq!(built.len(), 2);
        assert_close(built.area(), 40.0);
        assert_region_invariants(&built);

        assert!(RegionBuilder::new().build().unwrap().is_empty());
        let collected: RegionBuilder = built.components().iter().cloned().collect();
        assert_same_region(&collected.build().unwrap(), &built);
        let collected: RegionBuilder = built.components().iter().cloned().collect();
        assert_eq!(collected.len(), 2);
        assert!(RegionBuilder::new().is_empty());
    }

    #[test]
    fn builder_reports_invalid_input_at_build_time() {
        let bow_tie = self_intersecting();
        let mut builder = RegionBuilder::new();
        builder.insert(bow_tie);
        assert!(matches!(
            builder.build(),
            Err(ValidationError::SelfIntersection { .. })
        ));
    }

    fn self_intersecting() -> Polygon {
        Polygon::from(Contour(vec![v(0, 0), v(4, 0), v(4, 4), v(2, 0), v(0, 4)]))
    }

    #[test]
    fn merged_components_stay_valid_when_they_pinch_at_a_vertex() {
        let notched = Polygon::from(Contour(vec![
            v(0, 0),
            v(7, 0),
            v(7, 2),
            v(5, 2),
            v(5, 1),
            v(4, 1),
            v(4, 2),
            v(0, 2),
        ]));
        let cover = Polygon::from(Contour(vec![v(2, 2), v(5, 2), v(5, 5), v(2, 5)]));
        assert!(notched.is_valid());
        assert!(cover.is_valid());

        let region = Region::new(vec![notched, cover]).unwrap();
        assert_region_invariants(&region);
    }

    #[test]
    fn bounding_box_does_not_merge() {
        let region = Region::from_raw(vec![
            Polygon::from(square(0, 0, 10, 10)),
            Polygon::from(square(5, -3, 20, 4)),
        ]);
        let bbox = region.bounding_box();
        assert_eq!((bbox.min, bbox.max), (v(0, -3), v(20, 10)));
        assert!(region.merged_cache.get().is_none());
    }

    #[test]
    fn bounding_box_is_raw_for_a_zero_area_retraced_contour() {
        let retraced = Polygon::from(Contour(vec![
            v(0, 0),
            v(10, 0),
            v(0, 10),
            v(10, 0),
            v(0, 0),
        ]));
        let mut region = Region::from_raw(vec![retraced]);
        let bbox = region.bounding_box();
        assert_eq!((bbox.min, bbox.max), (v(0, 0), v(10, 10)));
        assert!(region.merged_cache.get().is_none());
        assert_close(region.area(), 0.0);
        region.set_merged_semantics(false);
        let bbox = region.bounding_box();
        assert_eq!((bbox.min, bbox.max), (v(0, 0), v(10, 10)));
    }

    #[test]
    fn single_self_crossing_polygon_resolves_on_merge() {
        let bow_tie = Polygon::from(Contour(vec![v(0, 0), v(10, 0), v(0, 10), v(10, 10)]));
        let mut region = Region::from_raw(vec![bow_tie.clone()]);
        assert!(!region.is_merged());
        assert!(!region.each()[0].is_valid());
        let merged = region.merged();
        assert!(merged.is_merged());
        assert_close(merged.area(), 50.0);
        assert_eq!(merged.each()[0].outer.0.len(), 6);
        region.merge();
        assert!(region.is_merged());
        assert_close(region.area(), 50.0);
        let mut inserted = Region::empty();
        inserted.insert(bow_tie);
        assert!(!inserted.is_merged());
        assert_close(inserted.merged().area(), 50.0);
    }

    #[test]
    fn self_crossing_polygon_subtracts_its_holes() {
        let outer = Contour(vec![v(0, 0), v(10, 0), v(0, 10), v(10, 10)]);
        let hole = Contour(vec![v(4, 7), v(4, 9), v(6, 9), v(6, 7)]);
        let polygon = Polygon::new(outer, vec![hole]);
        let merged = Region::from_raw(vec![polygon]).merged();
        assert_close(merged.area(), 46.0);
    }

    #[test]
    fn self_crossing_polygon_adds_to_its_neighbours_in_either_direction() {
        // Runs up its right edge twice, as the stub of a route does.
        let mut stub = Contour(vec![
            v(20, 0),
            v(20, 10),
            v(5, 10),
            v(5, 0),
            v(20, 0),
            v(20, 10),
            v(15, 10),
            v(15, 0),
        ]);
        for _ in 0..2 {
            let region = Region::from_raw(vec![
                Polygon::from(square(0, 0, 10, 10)),
                Polygon::from(stub.clone()),
            ]);
            assert_close(region.merged().area(), 200.0);
            assert_eq!(region.merged().len(), 1);
            stub.0.reverse();
        }
    }

    #[test]
    fn merge_joins_components_touching_at_a_vertex_or_edge_point() {
        let corner = Region::from_raw(vec![
            Polygon::from(square(0, 0, 10, 10)),
            Polygon::from(square(10, 10, 20, 20)),
        ]);
        let merged = corner.merged();
        assert_eq!(merged.len(), 1);
        assert_eq!(merged.iter().next().unwrap().outer.0.len(), 8);
        assert_close(merged.area(), 200.0);
        assert_eq!(corner.merged().len(), 1);
        assert_eq!(corner.merged_with_options(true, 1).len(), 2);
        assert_eq!(corner.merged_with_options(false, 1).len(), 1);
        let mut coherent = corner.clone();
        coherent.set_min_coherence(true);
        assert_eq!(coherent.merged().len(), 2);

        let edge_touch = Region::from_raw(vec![
            Polygon::from(square(0, 0, 10, 10)),
            Polygon::from(square(5, 10, 15, 20)),
        ]);
        assert_eq!(edge_touch.merged().len(), 1);
        assert_close(edge_touch.area(), 200.0);
    }

    #[test]
    fn the_edge_index_finds_the_points_a_look_at_every_edge_finds() {
        let zigzag: Vec<Vec2> = (0..60)
            .map(|i| v(i * 3, if i % 2 == 0 { 0 } else { 6 }))
            .chain((0..60).rev().map(|i| v(i * 3, 20 + i % 5)))
            .collect();
        let contour = Contour(zigzag);
        let index = EdgeIndex::new(&contour);
        let points = contour.points();
        let mut on = 0;
        for x in -1..180 {
            for y in -1..26 {
                let every = (0..points.len())
                    .any(|i| point_on_edge(v(x, y), points[i], points[(i + 1) % points.len()]));
                assert_eq!(index.touches(v(x, y)), every, "({x}, {y})");
                on += usize::from(every);
            }
        }
        assert!(on > points.len(), "only {on} points lie on the contour");
    }

    #[test]
    fn walk_fills_stay_valid_when_a_hole_touches_an_outer_boundary() {
        let touching = Contour(vec![v(5, 0), v(4, 4), v(6, 4)]);
        let touching_region =
            Region::from_walks(&[square(0, 0, 10, 10), touching], FillRule::NonZero).unwrap();
        let first = Contour(vec![v(2, 2), v(2, 9), v(9, 9), v(9, 2)]);
        let second = Contour(vec![v(9, 9), v(9, 16), v(16, 16), v(16, 9)]);
        let holes_region =
            Region::from_walks(&[square(0, 0, 10, 10), first, second], FillRule::NonZero).unwrap();
        assert_region_invariants(&touching_region);
        assert_region_invariants(&holes_region);
    }

    #[test]
    fn pruned_splicing_matches_trying_every_member_every_pass() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move |modulus: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % modulus) as Scalar
        };
        let mut spliced = 0;
        for _ in 0..400 {
            let rects: Vec<Polygon> = (0..2 + next(40))
                .map(|_| {
                    let (x, y) = (next(14), next(14));
                    square_polygon(x, y, x + 1 + next(3), y + 1 + next(3))
                })
                .collect();
            let components = union_all(rects);
            let members: Vec<usize> = (0..components.len()).collect();
            let pruned = splice_group(&components, &members);
            let every = splice_group_retry_all(&components, &members);
            assert_eq!(pruned, every, "{components:?}");
            spliced += members.len() - pruned.2.len();
        }
        assert!(spliced > 100, "only {spliced} members were spliced");
    }

    #[test]
    fn merging_many_corner_touching_tiles_joins_them_into_one_polygon() {
        let side = 30;
        let tiles: Vec<Polygon> = (0..side * side)
            .filter(|i| (i % side + i / side) % 2 == 0)
            .map(|i| {
                square_polygon(
                    i % side * 10,
                    i / side * 10,
                    i % side * 10 + 10,
                    i / side * 10 + 10,
                )
            })
            .collect();
        let merged = merge_polygons(&tiles, false);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].signed_area2(), tiles.len() as i128 * 200);
    }
}
