//! Region edges, edge pairs and DRC checks.
//!
//! Edges follow KLayout's convention: hull boundaries run clockwise and hole
//! boundaries counter-clockwise, so the material interior is always on the
//! right-hand side of a directed edge. DRC checks pair facing edges, measure
//! their distance, and clip each edge to the part within the check distance.

use crate::geometry::{Bbox, Edge, Scalar, Vec2};

use super::Region;

/// Selects which edges of a region are returned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EdgeMode {
    #[default]
    All,
    Convex,
    Concave,
    Step,
    StepIn,
    StepOut,
    NotConvex,
    NotConcave,
    NotStep,
    NotStepIn,
    NotStepOut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EdgeType {
    Convex,
    Concave,
    StepIn,
    StepOut,
}

impl EdgeMode {
    fn matches(self, edge_type: EdgeType) -> bool {
        use EdgeType as T;
        match self {
            EdgeMode::All => true,
            EdgeMode::Convex => edge_type == T::Convex,
            EdgeMode::Concave => edge_type == T::Concave,
            EdgeMode::Step => matches!(edge_type, T::StepIn | T::StepOut),
            EdgeMode::StepIn => edge_type == T::StepIn,
            EdgeMode::StepOut => edge_type == T::StepOut,
            EdgeMode::NotConvex => edge_type != T::Convex,
            EdgeMode::NotConcave => edge_type != T::Concave,
            EdgeMode::NotStep => !matches!(edge_type, T::StepIn | T::StepOut),
            EdgeMode::NotStepIn => edge_type != T::StepIn,
            EdgeMode::NotStepOut => edge_type != T::StepOut,
        }
    }
}

/// Distance metric for DRC checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Metrics {
    #[default]
    Euclidian,
    Square,
    Projection,
}

/// How zero-distance edge pairs are handled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZeroDistanceMode {
    #[default]
    IncludeZeroDistanceWhenTouching,
    IncludeZeroDistanceWhenOverlapping,
    IncludeZeroDistanceWhenCollinearAndTouching,
    NeverIncludeZeroDistance,
}

/// Opposite-side error filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OppositeFilter {
    #[default]
    NoOppositeFilter,
    OnlyOpposite,
    NotOpposite,
}

/// Rectangular input error filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RectFilter {
    #[default]
    NoRectFilter,
    OneSideAllowed,
    TwoConnectedSidesAllowed,
    TwoOppositeSidesAllowed,
    TwoSidesAllowed,
    ThreeSidesAllowed,
    FourSidesAllowed,
}

/// Options shared by the DRC check functions.
#[derive(Clone, Copy, Debug)]
pub struct CheckOptions {
    pub whole_edges: bool,
    pub metrics: Metrics,
    pub ignore_angle: Option<f64>,
    pub min_projection: f64,
    pub max_projection: f64,
    pub shielded: bool,
    pub negative: bool,
    pub zero_distance_mode: ZeroDistanceMode,
    pub opposite_filter: OppositeFilter,
    pub rect_filter: RectFilter,
}

impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            whole_edges: false,
            metrics: Metrics::Euclidian,
            ignore_angle: Some(90.0),
            min_projection: 0.0,
            max_projection: f64::INFINITY,
            shielded: true,
            negative: false,
            zero_distance_mode: ZeroDistanceMode::IncludeZeroDistanceWhenTouching,
            opposite_filter: OppositeFilter::NoOppositeFilter,
            rect_filter: RectFilter::NoRectFilter,
        }
    }
}

/// A pair of edges marking one check result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EdgePair {
    pub first: Edge,
    pub second: Edge,
}

impl EdgePair {
    pub fn new(first: Edge, second: Edge) -> Self {
        Self { first, second }
    }
}

/// A collection of directed edges.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Edges {
    pub(crate) edges: Vec<Edge>,
}

impl Edges {
    pub fn new(edges: Vec<Edge>) -> Self {
        Self { edges }
    }
    pub fn len(&self) -> usize {
        self.edges.len()
    }
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }
    pub fn iter(&self) -> std::slice::Iter<'_, Edge> {
        self.edges.iter()
    }
    pub fn as_slice(&self) -> &[Edge] {
        &self.edges
    }
    pub fn bbox(&self) -> Bbox {
        self.edges.iter().fold(Bbox::EMPTY, |bounds, edge| {
            bounds.union(edge.bounding_box())
        })
    }
    pub fn length(&self) -> f64 {
        self.edges.iter().map(|edge| edge.length()).sum()
    }
    pub fn moved_by(&self, dx: Scalar, dy: Scalar) -> Self {
        Self {
            edges: self
                .edges
                .iter()
                .map(|edge| {
                    Edge::new(
                        Vec2::new(edge.start.x + dx, edge.start.y + dy),
                        Vec2::new(edge.end.x + dx, edge.end.y + dy),
                    )
                })
                .collect(),
        }
    }
}

/// A collection of edge pairs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EdgePairs {
    pub(crate) pairs: Vec<EdgePair>,
}

impl EdgePairs {
    pub fn new(pairs: Vec<EdgePair>) -> Self {
        Self { pairs }
    }
    pub fn len(&self) -> usize {
        self.pairs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
    pub fn iter(&self) -> std::slice::Iter<'_, EdgePair> {
        self.pairs.iter()
    }
    pub fn as_slice(&self) -> &[EdgePair] {
        &self.pairs
    }
    pub fn first_edges(&self) -> Edges {
        Edges::new(self.pairs.iter().map(|pair| pair.first).collect())
    }
    pub fn second_edges(&self) -> Edges {
        Edges::new(self.pairs.iter().map(|pair| pair.second).collect())
    }
    pub fn bbox(&self) -> Bbox {
        self.pairs.iter().fold(Bbox::EMPTY, |bounds, pair| {
            bounds
                .union(pair.first.bounding_box())
                .union(pair.second.bounding_box())
        })
    }
    pub fn moved_by(&self, dx: Scalar, dy: Scalar) -> Self {
        Self {
            pairs: self
                .pairs
                .iter()
                .map(|pair| {
                    let first = pair.first;
                    let second = pair.second;
                    EdgePair::new(
                        Edge::new(
                            Vec2::new(first.start.x + dx, first.start.y + dy),
                            Vec2::new(first.end.x + dx, first.end.y + dy),
                        ),
                        Edge::new(
                            Vec2::new(second.start.x + dx, second.start.y + dy),
                            Vec2::new(second.end.x + dx, second.end.y + dy),
                        ),
                    )
                })
                .collect(),
        }
    }
}

fn contour_edges(contour: &crate::geometry::Contour) -> Vec<(Edge, EdgeType)> {
    let points = contour.points();
    let count = points.len();
    if count < 3 {
        return Vec::new();
    }
    // Our normalized form is CCW for outer and CW for holes. KLayout orients
    // hulls CW and holes CCW, so reverse every contour before extracting.
    let mut ring: Vec<Vec2> = points.iter().copied().rev().collect();
    // Rotate so the reversed cycle still starts at a stable point.
    if let Some(start) = ring
        .iter()
        .enumerate()
        .min_by_key(|(_, point)| (point.x, point.y))
        .map(|(index, _)| index)
    {
        ring.rotate_left(start);
    }
    let cross_at = |i: usize| -> i128 {
        let prev = ring[(i + count - 1) % count];
        let curr = ring[i];
        let next = ring[(i + 1) % count];
        let ax = i128::from(curr.x) - i128::from(prev.x);
        let ay = i128::from(curr.y) - i128::from(prev.y);
        let bx = i128::from(next.x) - i128::from(curr.x);
        let by = i128::from(next.y) - i128::from(curr.y);
        ax * by - ay * bx
    };
    let convex_at = |i: usize| -> bool { cross_at(i) < 0 };
    let mut result = Vec::with_capacity(count);
    for i in 0..count {
        let start = ring[i];
        let end = ring[(i + 1) % count];
        let start_convex = convex_at(i);
        let end_convex = convex_at((i + 1) % count);
        let edge_type = match (start_convex, end_convex) {
            (true, true) => EdgeType::Convex,
            (false, false) => EdgeType::Concave,
            (true, false) => EdgeType::StepIn,
            (false, true) => EdgeType::StepOut,
        };
        result.push((Edge::new(start, end), edge_type));
    }
    result
}

fn unit_f64(vector: Vec2) -> [f64; 2] {
    let dx = vector.x as f64;
    let dy = vector.y as f64;
    let length = dx.hypot(dy);
    if length == 0.0 {
        [0.0, 0.0]
    } else {
        [dx / length, dy / length]
    }
}

#[derive(Clone, Copy, Debug)]
struct DrcEdge {
    edge: Edge,
    polygon: usize,
    inward: [f64; 2],
    bbox: Bbox,
    side: Option<u8>,
}

fn is_rectangle_contour(contour: &crate::geometry::Contour) -> bool {
    let points = contour.points();
    if points.len() != 4 {
        return false;
    }
    for index in 0..4 {
        let prev = points[(index + 3) % 4];
        let curr = points[index];
        let next = points[(index + 1) % 4];
        let ax = i128::from(curr.x) - i128::from(prev.x);
        let ay = i128::from(curr.y) - i128::from(prev.y);
        let bx = i128::from(next.x) - i128::from(curr.x);
        let by = i128::from(next.y) - i128::from(curr.y);
        if ax * bx + ay * by != 0 {
            return false;
        }
    }
    true
}

fn rect_mask_matches(mask: u8, filter: RectFilter) -> bool {
    let sides = mask.count_ones();
    match filter {
        RectFilter::NoRectFilter => false,
        RectFilter::OneSideAllowed => sides == 1,
        RectFilter::TwoConnectedSidesAllowed => {
            sides == 2
                && (0..4).any(|side| mask & (1 << side) != 0 && mask & (1 << ((side + 1) % 4)) != 0)
        }
        RectFilter::TwoOppositeSidesAllowed => {
            sides == 2
                && (0..2).any(|side| mask & (1 << side) != 0 && mask & (1 << ((side + 2) % 4)) != 0)
        }
        RectFilter::TwoSidesAllowed => sides == 2,
        RectFilter::ThreeSidesAllowed => sides == 3,
        RectFilter::FourSidesAllowed => sides == 4,
    }
}

fn inward_normal(edge: Edge) -> [f64; 2] {
    let u = unit_f64(Vec2::new(
        edge.end.x - edge.start.x,
        edge.end.y - edge.start.y,
    ));
    [u[1], -u[0]]
}

fn midpoint(edge: Edge) -> [f64; 2] {
    [
        (edge.start.x as f64 + edge.end.x as f64) / 2.0,
        (edge.start.y as f64 + edge.end.y as f64) / 2.0,
    ]
}

fn direction_angle(e1: Edge, e2: Edge) -> f64 {
    let u1 = unit_f64(Vec2::new(e1.end.x - e1.start.x, e1.end.y - e1.start.y));
    let u2 = unit_f64(Vec2::new(e2.end.x - e2.start.x, e2.end.y - e2.start.y));
    let dot = (u1[0] * u2[0] + u1[1] * u2[1]).abs().clamp(0.0, 1.0);
    dot.acos().to_degrees()
}

fn segment_distance(e1: Edge, e2: Edge) -> f64 {
    let a = [e1.start.x as f64, e1.start.y as f64];
    let b = [e1.end.x as f64, e1.end.y as f64];
    let c = [e2.start.x as f64, e2.start.y as f64];
    let d = [e2.end.x as f64, e2.end.y as f64];
    let point_seg = |p: [f64; 2], s: [f64; 2], t: [f64; 2]| -> f64 {
        let dx = t[0] - s[0];
        let dy = t[1] - s[1];
        let len2 = dx * dx + dy * dy;
        if len2 == 0.0 {
            return (p[0] - s[0]).hypot(p[1] - s[1]);
        }
        let u = (((p[0] - s[0]) * dx + (p[1] - s[1]) * dy) / len2).clamp(0.0, 1.0);
        (p[0] - (s[0] + u * dx)).hypot(p[1] - (s[1] + u * dy))
    };
    if segments_intersect(e1, e2) {
        return 0.0;
    }
    point_seg(a, c, d)
        .min(point_seg(b, c, d))
        .min(point_seg(c, a, b))
        .min(point_seg(d, a, b))
}

fn segments_intersect(e1: Edge, e2: Edge) -> bool {
    use crate::geometry::SegmentRelation;
    !matches!(e1.segments_relation(e2), SegmentRelation::Disjoint)
        && !matches!(e1.segments_relation(e2), SegmentRelation::Touch(_))
}

/// Clips `edge` to the parameter range where its distance to `other` is below
/// `d` under the Euclidean metric.
fn clip_near(edge: Edge, other: Edge, d: f64) -> Option<Edge> {
    if d <= 0.0 {
        return None;
    }
    let a0 = [edge.start.x as f64, edge.start.y as f64];
    let a1 = [edge.end.x as f64, edge.end.y as f64];
    let dir = [a1[0] - a0[0], a1[1] - a0[1]];
    let len = dir[0].hypot(dir[1]);
    if len == 0.0 {
        let point = Vec2::new(edge.start.x, edge.start.y);
        let dist = segment_distance(edge, other);
        return if dist < d {
            Some(Edge::new(point, point))
        } else {
            None
        };
    }
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    let push_interval = |intervals: &mut Vec<(f64, f64)>, lo: f64, hi: f64| {
        let lo = lo.max(0.0);
        let hi = hi.min(1.0);
        if hi > lo {
            intervals.push((lo, hi));
        }
    };
    let circle = |center: [f64; 2], intervals: &mut Vec<(f64, f64)>| {
        let fx = a0[0] - center[0];
        let fy = a0[1] - center[1];
        let aa = dir[0] * dir[0] + dir[1] * dir[1];
        let bb = 2.0 * (fx * dir[0] + fy * dir[1]);
        let cc = fx * fx + fy * fy - d * d;
        let disc = bb * bb - 4.0 * aa * cc;
        if disc <= 0.0 {
            return;
        }
        let root = disc.sqrt();
        let lo = (-bb - root) / (2.0 * aa);
        let hi = (-bb + root) / (2.0 * aa);
        push_interval(intervals, lo, hi);
    };
    circle([other.start.x as f64, other.start.y as f64], &mut intervals);
    circle([other.end.x as f64, other.end.y as f64], &mut intervals);

    let bdir = [
        other.end.x as f64 - other.start.x as f64,
        other.end.y as f64 - other.start.y as f64,
    ];
    let blen2 = bdir[0] * bdir[0] + bdir[1] * bdir[1];
    if blen2 > 0.0 {
        let bunit = [bdir[0] / blen2.sqrt(), bdir[1] / blen2.sqrt()];
        // Signed perpendicular distance from the infinite line of `other`.
        let perp0 =
            (a0[0] - other.start.x as f64) * bunit[1] - (a0[1] - other.start.y as f64) * bunit[0];
        let perp1 =
            (a1[0] - other.start.x as f64) * bunit[1] - (a1[1] - other.start.y as f64) * bunit[0];
        let perp_dir = perp1 - perp0;
        // |perp0 + t * perp_dir| < d
        let mut t_lo: f64 = 0.0;
        let mut t_hi: f64 = 1.0;
        let mut clip_linear = |slope: f64, intercept: f64, lo: f64, hi: f64| -> bool {
            // keep slope * t + intercept > lo and < hi
            if slope.abs() < 1e-15 {
                return intercept > lo && intercept < hi;
            }
            let t1 = (lo - intercept) / slope;
            let t2 = (hi - intercept) / slope;
            let (lo_t, hi_t) = if slope > 0.0 { (t1, t2) } else { (t2, t1) };
            t_lo = t_lo.max(lo_t);
            t_hi = t_hi.min(hi_t);
            t_lo < t_hi
        };
        let ok = clip_linear(perp_dir, perp0, -d, d);
        if ok {
            // Projection onto other must lie within [0, 1].
            let proj0 = (a0[0] - other.start.x as f64) * bunit[0]
                + (a0[1] - other.start.y as f64) * bunit[1];
            let proj1 = (a1[0] - other.start.x as f64) * bunit[0]
                + (a1[1] - other.start.y as f64) * bunit[1];
            let proj_len = blen2.sqrt();
            let proj_dir = proj1 - proj0;
            let mut p_lo: f64 = 0.0;
            let mut p_hi: f64 = 1.0;
            let mut clip_proj = |slope: f64, intercept: f64| -> bool {
                if slope.abs() < 1e-15 {
                    return intercept > 0.0 && intercept < proj_len;
                }
                let t1 = (0.0 - intercept) / slope;
                let t2 = (proj_len - intercept) / slope;
                let (lo_t, hi_t) = if slope > 0.0 { (t1, t2) } else { (t2, t1) };
                p_lo = p_lo.max(lo_t);
                p_hi = p_hi.min(hi_t);
                p_lo < p_hi
            };
            if clip_proj(proj_dir, proj0) {
                push_interval(&mut intervals, t_lo.max(p_lo), t_hi.min(p_hi));
            }
        }
    }
    if intervals.is_empty() {
        return None;
    }
    intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for interval in intervals {
        if let Some(last) = merged.last_mut() {
            if interval.0 <= last.1 + 1e-12 {
                last.1 = last.1.max(interval.1);
                continue;
            }
        }
        merged.push(interval);
    }
    let (lo, hi) = merged[0];
    let start = Vec2::new(
        (a0[0] + dir[0] * lo).round() as Scalar,
        (a0[1] + dir[1] * lo).round() as Scalar,
    );
    let end = Vec2::new(
        (a0[0] + dir[0] * hi).round() as Scalar,
        (a0[1] + dir[1] * hi).round() as Scalar,
    );
    Some(Edge::new(start, end))
}

fn point_segment_linf(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut candidates = vec![0.0_f64, 1.0_f64];
    // qx = px
    if dx != 0.0 {
        candidates.push((p[0] - a[0]) / dx);
    }
    // qy = py
    if dy != 0.0 {
        candidates.push((p[1] - a[1]) / dy);
    }
    // px - qx = ±(py - qy)
    let solve = |sign: f64| {
        let denom = dx + sign * dy;
        if denom.abs() > 1e-15 {
            let num = p[0] - a[0] + sign * (p[1] - a[1]);
            Some(num / denom)
        } else {
            None
        }
    };
    if let Some(t) = solve(1.0) {
        candidates.push(t);
    }
    if let Some(t) = solve(-1.0) {
        candidates.push(t);
    }
    candidates
        .into_iter()
        .map(|t| t.clamp(0.0, 1.0))
        .map(|t| {
            let qx = a[0] + t * dx;
            let qy = a[1] + t * dy;
            (p[0] - qx).abs().max((p[1] - qy).abs())
        })
        .fold(f64::INFINITY, f64::min)
}

fn segment_distance_metric(e1: Edge, e2: Edge, metrics: Metrics) -> f64 {
    match metrics {
        Metrics::Euclidian | Metrics::Projection => segment_distance(e1, e2),
        Metrics::Square => {
            if segments_intersect(e1, e2) {
                return 0.0;
            }
            let a0 = [e1.start.x as f64, e1.start.y as f64];
            let a1 = [e1.end.x as f64, e1.end.y as f64];
            let b0 = [e2.start.x as f64, e2.start.y as f64];
            let b1 = [e2.end.x as f64, e2.end.y as f64];
            point_segment_linf(a0, b0, b1)
                .min(point_segment_linf(a1, b0, b1))
                .min(point_segment_linf(b0, a0, a1))
                .min(point_segment_linf(b1, a0, a1))
        }
    }
}

fn zero_distance_allowed(e1: Edge, e2: Edge, mode: ZeroDistanceMode) -> bool {
    match mode {
        ZeroDistanceMode::IncludeZeroDistanceWhenTouching => true,
        ZeroDistanceMode::NeverIncludeZeroDistance => false,
        ZeroDistanceMode::IncludeZeroDistanceWhenOverlapping => {
            matches!(
                e1.segments_relation(e2),
                crate::geometry::SegmentRelation::Overlap(_)
            )
        }
        ZeroDistanceMode::IncludeZeroDistanceWhenCollinearAndTouching => {
            matches!(
                e1.segments_relation(e2),
                crate::geometry::SegmentRelation::Overlap(_)
                    | crate::geometry::SegmentRelation::Touch(_)
            )
        }
    }
}

fn clip_near_projection(edge: Edge, other: Edge, d: f64) -> Option<Edge> {
    if d <= 0.0 {
        return None;
    }
    let a0 = [edge.start.x as f64, edge.start.y as f64];
    let a1 = [edge.end.x as f64, edge.end.y as f64];
    let dir = [a1[0] - a0[0], a1[1] - a0[1]];
    if dir[0] == 0.0 && dir[1] == 0.0 {
        return None;
    }
    let b0 = [other.start.x as f64, other.start.y as f64];
    let b1 = [other.end.x as f64, other.end.y as f64];
    let bdir = [b1[0] - b0[0], b1[1] - b0[1]];
    let blen = bdir[0].hypot(bdir[1]);
    if blen == 0.0 {
        return None;
    }
    let bu = [bdir[0] / blen, bdir[1] / blen];
    // Projection onto other lies in [0, blen].
    let proj0 = (a0[0] - b0[0]) * bu[0] + (a0[1] - b0[1]) * bu[1];
    let proj1 = (a1[0] - b0[0]) * bu[0] + (a1[1] - b0[1]) * bu[1];
    let proj_dir = proj1 - proj0;
    let mut lo: f64 = 0.0;
    let mut hi: f64 = 1.0;
    let clip_interval =
        |slope: f64, intercept: f64, low: f64, high: f64, lo: &mut f64, hi: &mut f64| -> bool {
            if slope.abs() < 1e-15 {
                return intercept >= low && intercept <= high;
            }
            let t1 = (low - intercept) / slope;
            let t2 = (high - intercept) / slope;
            let (a, b) = if slope > 0.0 { (t1, t2) } else { (t2, t1) };
            *lo = lo.max(a);
            *hi = hi.min(b);
            *lo < *hi
        };
    if !clip_interval(proj_dir, proj0, 0.0, blen, &mut lo, &mut hi) {
        return None;
    }
    // Perpendicular distance to the infinite line of other < d.
    let perp0 = (a0[0] - b0[0]) * bu[1] - (a0[1] - b0[1]) * bu[0];
    let perp1 = (a1[0] - b0[0]) * bu[1] - (a1[1] - b0[1]) * bu[0];
    let perp_dir = perp1 - perp0;
    if !clip_interval(perp_dir, perp0, -d, d, &mut lo, &mut hi) {
        return None;
    }
    let start = Vec2::new(
        (a0[0] + dir[0] * lo).round() as Scalar,
        (a0[1] + dir[1] * lo).round() as Scalar,
    );
    let end = Vec2::new(
        (a0[0] + dir[0] * hi).round() as Scalar,
        (a0[1] + dir[1] * hi).round() as Scalar,
    );
    Some(Edge::new(start, end))
}

fn convex_hull_points(mut points: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    points.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    points.dedup();
    if points.len() <= 2 {
        return points;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &points {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in points.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn clip_near_square(edge: Edge, other: Edge, d: f64) -> Option<Edge> {
    if d <= 0.0 {
        return None;
    }
    let ox0 = other.start.x as f64;
    let oy0 = other.start.y as f64;
    let ox1 = other.end.x as f64;
    let oy1 = other.end.y as f64;
    let mut points = Vec::with_capacity(8);
    for (x, y) in [(ox0, oy0), (ox1, oy1)] {
        points.push([x - d, y - d]);
        points.push([x + d, y - d]);
        points.push([x + d, y + d]);
        points.push([x - d, y + d]);
    }
    let hull = convex_hull_points(points);
    let a0 = [edge.start.x as f64, edge.start.y as f64];
    let a1 = [edge.end.x as f64, edge.end.y as f64];
    let dir = [a1[0] - a0[0], a1[1] - a0[1]];
    let mut lo: f64 = 0.0;
    let mut hi: f64 = 1.0;
    for i in 0..hull.len() {
        let p = hull[i];
        let q = hull[(i + 1) % hull.len()];
        let ex = q[0] - p[0];
        let ey = q[1] - p[1];
        // Inside is to the left of the CCW hull edge: ex*(y-p.y) - ey*(x-p.x) >= 0.
        let slope = ex * dir[1] - ey * dir[0];
        let intercept = ex * (a0[1] - p[1]) - ey * (a0[0] - p[0]);
        if slope.abs() < 1e-15 {
            if intercept < 0.0 {
                return None;
            }
        } else {
            let t = -intercept / slope;
            if slope > 0.0 {
                lo = lo.max(t);
            } else {
                hi = hi.min(t);
            }
            if lo >= hi {
                return None;
            }
        }
    }
    let start = Vec2::new(
        (a0[0] + dir[0] * lo).round() as Scalar,
        (a0[1] + dir[1] * lo).round() as Scalar,
    );
    let end = Vec2::new(
        (a0[0] + dir[0] * hi).round() as Scalar,
        (a0[1] + dir[1] * hi).round() as Scalar,
    );
    Some(Edge::new(start, end))
}

fn is_axis_aligned(edge: Edge) -> bool {
    edge.start.x == edge.end.x || edge.start.y == edge.end.y
}

fn clip_near_metric(edge: Edge, other: Edge, d: f64, metrics: Metrics) -> Option<Edge> {
    match metrics {
        Metrics::Euclidian => clip_near(edge, other, d),
        Metrics::Projection => clip_near_projection(edge, other, d),
        Metrics::Square => {
            if is_axis_aligned(edge) && is_axis_aligned(other) {
                clip_near_square(edge, other, d)
            } else {
                clip_near(edge, other, d)
            }
        }
    }
}

fn clip_pair(pair: EdgePair, d: f64, whole_edges: bool, metrics: Metrics) -> Option<EdgePair> {
    if whole_edges {
        return Some(pair);
    }
    let first = clip_near_metric(pair.first, pair.second, d, metrics)?;
    let second = clip_near_metric(pair.second, pair.first, d, metrics)?;
    Some(EdgePair::new(first, second))
}

fn facing_width(e1: &DrcEdge, e2: &DrcEdge) -> bool {
    let m1 = midpoint(e1.edge);
    let m2 = midpoint(e2.edge);
    let v = [m2[0] - m1[0], m2[1] - m1[1]];
    let d1 = v[0] * e1.inward[0] + v[1] * e1.inward[1];
    let d2 = -v[0] * e2.inward[0] - v[1] * e2.inward[1];
    d1 > 0.0 && d2 > 0.0
}

fn facing_space(e1: &DrcEdge, e2: &DrcEdge) -> bool {
    let m1 = midpoint(e1.edge);
    let m2 = midpoint(e2.edge);
    let v = [m2[0] - m1[0], m2[1] - m1[1]];
    let d1 = v[0] * e1.inward[0] + v[1] * e1.inward[1];
    let d2 = -v[0] * e2.inward[0] - v[1] * e2.inward[1];
    d1 < 0.0 && d2 < 0.0
}

fn facing_inside(self_edge: &DrcEdge, other_edge: &DrcEdge) -> bool {
    let m1 = midpoint(self_edge.edge);
    let m2 = midpoint(other_edge.edge);
    let v = [m2[0] - m1[0], m2[1] - m1[1]];
    let n_self = self_edge.inward;
    let n_other = other_edge.inward;
    let d1 = v[0] * n_self[0] + v[1] * n_self[1];
    let d2 = v[0] * n_other[0] + v[1] * n_other[1];
    d1 < 0.0 && d2 < 0.0
}

fn facing_enclosing(self_edge: &DrcEdge, other_edge: &DrcEdge) -> bool {
    let m1 = midpoint(self_edge.edge);
    let m2 = midpoint(other_edge.edge);
    let v = [m2[0] - m1[0], m2[1] - m1[1]];
    let n_self = self_edge.inward;
    let n_other = other_edge.inward;
    let d1 = v[0] * n_self[0] + v[1] * n_self[1];
    let d2 = v[0] * n_other[0] + v[1] * n_other[1];
    d1 > 0.0 && d2 > 0.0
}

fn drc_edges(region: &Region) -> Vec<DrcEdge> {
    let mut result = Vec::new();
    for (polygon_index, polygon) in region.each_merged().iter().enumerate() {
        let is_rectangle = polygon.holes.is_empty() && is_rectangle_contour(&polygon.outer);
        for (contour_index, contour) in polygon.contours().enumerate() {
            for (edge_index, (edge, _)) in contour_edges(contour).into_iter().enumerate() {
                let side = if is_rectangle && contour_index == 0 {
                    Some(edge_index as u8)
                } else {
                    None
                };
                result.push(DrcEdge {
                    edge,
                    polygon: polygon_index,
                    inward: inward_normal(edge),
                    bbox: edge.bounding_box(),
                    side,
                });
            }
        }
    }
    result
}

fn bbox_gap(a: Bbox, b: Bbox) -> (f64, f64) {
    let dx = if a.max.x < b.min.x {
        b.min.x as f64 - a.max.x as f64
    } else if b.max.x < a.min.x {
        a.min.x as f64 - b.max.x as f64
    } else {
        0.0
    };
    let dy = if a.max.y < b.min.y {
        b.min.y as f64 - a.max.y as f64
    } else if b.max.y < a.min.y {
        a.min.y as f64 - b.max.y as f64
    } else {
        0.0
    };
    (dx, dy)
}

fn bbox_within(a: Bbox, b: Bbox, d: f64, metrics: Metrics) -> bool {
    let (dx, dy) = bbox_gap(a, b);
    match metrics {
        Metrics::Square => dx.max(dy) < d,
        _ => dx * dx + dy * dy < d * d,
    }
}

fn sorted_indices(edges: &[DrcEdge]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by_key(|&i| edges[i].bbox.min.x);
    order
}

fn midpoint_inside(region: &Region, edge1: Edge, edge2: Edge, inside: bool) -> bool {
    let m1 = midpoint(edge1);
    let m2 = midpoint(edge2);
    let x = (m1[0] + m2[0]) / 2.0;
    let y = (m1[1] + m2[1]) / 2.0;
    let p = Vec2::new(x.round() as Scalar, y.round() as Scalar);
    let location = region.point_in_region(p);
    let is_inside = location != crate::geometry::PointLocation::Outside;
    is_inside == inside
}

/// Whether the exact midpoint between two edges lies in material, ignoring a
/// point that only touches a boundary (the gap between two facing edges often
/// rounds onto one of them).
fn midpoint_has_material(region: &Region, edge1: Edge, edge2: Edge) -> bool {
    let m1 = midpoint(edge1);
    let m2 = midpoint(edge2);
    let x = (m1[0] + m2[0]) / 2.0;
    let y = (m1[1] + m2[1]) / 2.0;
    let candidates = [
        (x.floor() as Scalar, y.floor() as Scalar),
        (x.ceil() as Scalar, y.ceil() as Scalar),
        (x.floor() as Scalar, y.ceil() as Scalar),
        (x.ceil() as Scalar, y.floor() as Scalar),
    ];
    candidates.iter().any(|&(px, py)| {
        region.point_in_region(Vec2::new(px, py)) == crate::geometry::PointLocation::Inside
    })
}

fn projection_ok(e1: Edge, e2: Edge, options: &CheckOptions) -> bool {
    if !options.min_projection.is_finite() && options.min_projection <= 0.0 {
        return true;
    }
    let project = |a: Edge, b: Edge| -> f64 {
        let u = unit_f64(Vec2::new(a.end.x - a.start.x, a.end.y - a.start.y));
        let b0 = [b.start.x as f64, b.start.y as f64];
        let b1 = [b.end.x as f64, b.end.y as f64];
        let a0 = [a.start.x as f64, a.start.y as f64];
        let a1 = [a.end.x as f64, a.end.y as f64];
        let p0 = (b0[0] - a0[0]) * u[0] + (b0[1] - a0[1]) * u[1];
        let p1 = (b1[0] - a0[0]) * u[0] + (b1[1] - a0[1]) * u[1];
        let along_a0 = (a0[0] - a0[0]) * u[0];
        let along_a1 = (a1[0] - a0[0]) * u[0] + (a1[1] - a0[1]) * u[1];
        let lo = p0.min(p1).max(along_a0.min(along_a1));
        let hi = p0.max(p1).min(along_a0.max(along_a1));
        (hi - lo).max(0.0)
    };
    let p1 = project(e1, e2);
    let p2 = project(e2, e1);
    let matches = |p: f64| p >= options.min_projection && p < options.max_projection;
    matches(p1) || matches(p2)
}

#[derive(Clone, Copy, Debug)]
struct Corner {
    vertex: Vec2,
    incoming: Edge,
    outgoing: Edge,
    signed_angle: f64,
    interior_angle: f64,
}

fn region_corners(region: &Region) -> Vec<Corner> {
    let mut corners = Vec::new();
    for polygon in region.each_merged() {
        for contour in polygon.contours() {
            let edges = contour_edges(contour);
            if edges.len() < 3 {
                continue;
            }
            let count = edges.len();
            for i in 0..count {
                let incoming = edges[(i + count - 1) % count].0;
                let outgoing = edges[i].0;
                let u = unit_f64(Vec2::new(
                    incoming.end.x - incoming.start.x,
                    incoming.end.y - incoming.start.y,
                ));
                let v = unit_f64(Vec2::new(
                    outgoing.end.x - outgoing.start.x,
                    outgoing.end.y - outgoing.start.y,
                ));
                let cross = u[0] * v[1] - u[1] * v[0];
                let dot = u[0] * v[0] + u[1] * v[1];
                let signed_angle = cross.atan2(dot).to_degrees();
                corners.push(Corner {
                    vertex: outgoing.start,
                    incoming,
                    outgoing,
                    signed_angle,
                    interior_angle: 180.0 + signed_angle,
                });
            }
        }
    }
    corners
}

fn angle_matches(
    angle: f64,
    min: f64,
    max: f64,
    min_included: bool,
    max_included: bool,
    inverse: bool,
    absolute: bool,
) -> bool {
    let angle = if absolute { angle.abs() } else { angle };
    let within = if min_included {
        angle >= min
    } else {
        angle > min
    } && if max_included {
        angle <= max
    } else {
        angle < max
    };
    within != inverse
}

impl Region {
    /// Boxes (2*dim x 2*dim) around corners whose attached edges satisfy the
    /// signed angle range.
    pub fn corners(
        &self,
        angle_min: f64,
        angle_max: f64,
        dim: Scalar,
        include_min_angle: bool,
        include_max_angle: bool,
        inverse: bool,
        absolute: bool,
    ) -> Region {
        let mut polygons = Vec::new();
        for corner in region_corners(self) {
            if !angle_matches(
                corner.signed_angle,
                angle_min,
                angle_max,
                include_min_angle,
                include_max_angle,
                inverse,
                absolute,
            ) {
                continue;
            }
            let x = corner.vertex.x;
            let y = corner.vertex.y;
            polygons.push(crate::geometry::Polygon::new(
                crate::geometry::Contour(vec![
                    Vec2::new(x - dim, y - dim),
                    Vec2::new(x + dim, y - dim),
                    Vec2::new(x + dim, y + dim),
                    Vec2::new(x - dim, y + dim),
                ]),
                Vec::new(),
            ));
        }
        Region::from_raw(polygons)
    }

    /// Degenerate edges at corners whose attached edges satisfy the angle
    /// range.
    pub fn corners_dots(
        &self,
        angle_start: f64,
        angle_end: f64,
        include_min_angle: bool,
        include_max_angle: bool,
        inverse: bool,
        absolute: bool,
    ) -> Edges {
        let edges = region_corners(self)
            .into_iter()
            .filter(|corner| {
                angle_matches(
                    corner.signed_angle,
                    angle_start,
                    angle_end,
                    include_min_angle,
                    include_max_angle,
                    inverse,
                    absolute,
                )
            })
            .map(|corner| Edge::new(corner.vertex, corner.vertex))
            .collect();
        Edges::new(edges)
    }

    /// Adjacent edge pairs at corners whose attached edges satisfy the angle
    /// range.
    pub fn corners_edge_pairs(
        &self,
        angle_start: f64,
        angle_end: f64,
        include_min_angle: bool,
        include_max_angle: bool,
        inverse: bool,
        absolute: bool,
    ) -> EdgePairs {
        let pairs = region_corners(self)
            .into_iter()
            .filter(|corner| {
                angle_matches(
                    corner.signed_angle,
                    angle_start,
                    angle_end,
                    include_min_angle,
                    include_max_angle,
                    inverse,
                    absolute,
                )
            })
            .map(|corner| EdgePair::new(corner.incoming, corner.outgoing))
            .collect();
        EdgePairs::new(pairs)
    }

    /// Edge pairs at corners with the given interior angle (or range).
    pub fn with_angle_range(&self, angle_min: f64, angle_max: f64, inverse: bool) -> EdgePairs {
        let pairs = region_corners(self)
            .into_iter()
            .filter(|corner| {
                let angle = corner.interior_angle;
                let within = angle >= angle_min && angle < angle_max;
                within != inverse
            })
            .map(|corner| EdgePair::new(corner.incoming, corner.outgoing))
            .collect();
        EdgePairs::new(pairs)
    }

    /// Edge pairs at corners with the given interior angle.
    pub fn with_angle(&self, angle: f64, inverse: bool) -> EdgePairs {
        let pairs = region_corners(self)
            .into_iter()
            .filter(|corner| {
                let within = (corner.interior_angle - angle).abs() < 1e-6;
                within != inverse
            })
            .map(|corner| EdgePair::new(corner.incoming, corner.outgoing))
            .collect();
        EdgePairs::new(pairs)
    }

    fn polygon_interacts_edge(polygon: &crate::geometry::Polygon, edge: Edge) -> bool {
        let bbox = polygon.bounding_box();
        if !bbox.overlaps(&edge.bounding_box()) {
            return false;
        }
        for contour in polygon.contours() {
            for contour_edge in contour.edges() {
                if contour_edge.segments_relation(edge)
                    != crate::geometry::SegmentRelation::Disjoint
                {
                    return true;
                }
            }
        }
        let mid = Vec2::new(
            ((edge.start.x + edge.end.x) as f64 / 2.0).round() as Scalar,
            ((edge.start.y + edge.end.y) as f64 / 2.0).round() as Scalar,
        );
        polygon.contains(mid)
    }

    /// Polygons interacting with an edge collection.
    pub fn interacting_edges(&self, edges: &Edges, min_count: usize, max_count: usize) -> Region {
        let mut result = Vec::new();
        for polygon in self.each_merged() {
            let count = edges
                .iter()
                .filter(|edge| Self::polygon_interacts_edge(polygon, **edge))
                .count();
            if count >= min_count && count <= max_count {
                result.push(polygon.clone());
            }
        }
        let mut region = Region::from_raw(result);
        region.set_merged_semantics(true);
        region
    }

    /// Polygons not interacting with an edge collection.
    pub fn not_interacting_edges(
        &self,
        edges: &Edges,
        min_count: usize,
        max_count: usize,
    ) -> Region {
        let mut result = Vec::new();
        for polygon in self.each_merged() {
            let count = edges
                .iter()
                .filter(|edge| Self::polygon_interacts_edge(polygon, **edge))
                .count();
            if !(count >= min_count && count <= max_count) {
                result.push(polygon.clone());
            }
        }
        Region::from_raw(result)
    }

    /// Split by interaction with an edge collection.
    pub fn split_interacting_edges(
        &self,
        edges: &Edges,
        min_count: usize,
        max_count: usize,
    ) -> (Region, Region) {
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.each_merged() {
            let count = edges
                .iter()
                .filter(|edge| Self::polygon_interacts_edge(polygon, **edge))
                .count();
            if count >= min_count && count <= max_count {
                yes.push(polygon.clone());
            } else {
                no.push(polygon.clone());
            }
        }
        (Region::from_raw(yes), Region::from_raw(no))
    }

    /// Edges of `edges` interacting with any polygon of this region.
    pub fn pull_interacting_edges(&self, edges: &Edges) -> Edges {
        let selected = edges
            .iter()
            .copied()
            .filter(|edge| {
                self.each_merged()
                    .iter()
                    .any(|polygon| Self::polygon_interacts_edge(polygon, *edge))
            })
            .collect();
        Edges::new(selected)
    }

    /// Returns the region's edges, optionally filtered by edge mode.
    pub fn edges(&self, mode: EdgeMode) -> Edges {
        let mut edges = Vec::new();
        for polygon in self.each_merged() {
            for contour in polygon.contours() {
                for (edge, edge_type) in contour_edges(contour) {
                    if mode.matches(edge_type) {
                        edges.push(edge);
                    }
                }
            }
        }
        Edges::new(edges)
    }

    /// Reports vertices not lying on the `(gx, gy)` grid.
    pub fn grid_check(&self, gx: Scalar, gy: Scalar) -> EdgePairs {
        let mut pairs = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for polygon in self.each_merged() {
            for contour in polygon.contours() {
                for point in contour.iter() {
                    let off_x = gx > 0 && point.x % gx != 0;
                    let off_y = gy > 0 && point.y % gy != 0;
                    if (off_x || off_y) && seen.insert((point.x, point.y)) {
                        let edge = Edge::new(*point, *point);
                        pairs.push(EdgePair::new(edge, edge));
                    }
                }
            }
        }
        EdgePairs::new(pairs)
    }

    fn single_layer_check(
        &self,
        d: u64,
        options: CheckOptions,
        kind: SingleLayerKind,
    ) -> EdgePairs {
        let edges = drc_edges(self);
        let d_f = d as f64;
        let ignore = options.ignore_angle.unwrap_or(90.0);
        let mut pairs = Vec::new();
        let mut violations: Vec<(usize, usize, EdgePair)> = Vec::new();
        let mut violated = vec![false; edges.len()];
        let mut had_violation = false;
        let order = sorted_indices(&edges);
        let mut candidate_indices = Vec::new();
        for (position, &i) in order.iter().enumerate() {
            for &j in &order[position + 1..] {
                if edges[j].bbox.min.x as f64 - edges[i].bbox.max.x as f64 >= d_f {
                    break;
                }
                if kind == SingleLayerKind::Width && edges[i].polygon != edges[j].polygon {
                    continue;
                }
                if kind == SingleLayerKind::Isolated && edges[i].polygon == edges[j].polygon {
                    continue;
                }
                if kind == SingleLayerKind::Notch && edges[i].polygon != edges[j].polygon {
                    continue;
                }
                candidate_indices.push((i.min(j), i.max(j)));
            }
        }
        candidate_indices.sort_unstable();
        candidate_indices.dedup();
        for (i, j) in candidate_indices {
            let e1 = &edges[i];
            let e2 = &edges[j];
            if !bbox_within(e1.bbox, e2.bbox, d_f, options.metrics) {
                continue;
            }
            if kind != SingleLayerKind::Width
                && e1.polygon == e2.polygon
                && kind == SingleLayerKind::Isolated
            {
                continue;
            }
            if kind == SingleLayerKind::Notch && e1.polygon != e2.polygon {
                continue;
            }
            if kind == SingleLayerKind::Width && e1.polygon != e2.polygon {
                continue;
            }
            if direction_angle(e1.edge, e2.edge) >= ignore {
                continue;
            }
            if !projection_ok(e1.edge, e2.edge, &options) {
                continue;
            }
            let facing = match kind {
                SingleLayerKind::Width => facing_width(e1, e2),
                SingleLayerKind::Space | SingleLayerKind::Isolated | SingleLayerKind::Notch => {
                    facing_space(e1, e2)
                }
            };
            let distance = segment_distance_metric(e1.edge, e2.edge, options.metrics);
            let zero_facing = distance == 0.0
                && kind != SingleLayerKind::Width
                && zero_distance_allowed(e1.edge, e2.edge, options.zero_distance_mode)
                && e1.inward[0] * e2.inward[0] + e1.inward[1] * e2.inward[1] < -0.99;
            if !facing && !zero_facing {
                continue;
            }
            if distance >= d_f {
                continue;
            }
            if options.shielded {
                if kind == SingleLayerKind::Width {
                    if !midpoint_inside(self, e1.edge, e2.edge, true) {
                        continue;
                    }
                } else if midpoint_has_material(self, e1.edge, e2.edge) {
                    // A material feature between the two edges shields the
                    // measured exterior gap.
                    continue;
                }
            }
            let pair = EdgePair::new(e1.edge, e2.edge);
            if let Some(clipped) = clip_pair(pair, d_f, options.whole_edges, options.metrics) {
                if options.negative {
                    violated[i] = true;
                    violated[j] = true;
                    had_violation = true;
                } else {
                    violations.push((i, j, clipped));
                }
            }
        }
        if options.negative {
            if kind == SingleLayerKind::Isolated && !had_violation {
                return EdgePairs::new(pairs);
            }
            for (index, edge) in edges.iter().enumerate() {
                if !violated[index] {
                    pairs.push(EdgePair::new(edge.edge, edge.edge.reversed()));
                }
            }
        } else {
            let polygon_count = edges.iter().map(|edge| edge.polygon + 1).max().unwrap_or(0);
            let mut masks = vec![0_u8; polygon_count];
            for (first, second, _) in &violations {
                for index in [*first, *second] {
                    if let Some(side) = edges[index].side {
                        masks[edges[index].polygon] |= 1 << (side % 4);
                    }
                }
            }
            let filter_active = options.rect_filter != RectFilter::NoRectFilter
                || options.opposite_filter != OppositeFilter::NoOppositeFilter;
            if filter_active {
                // KLayout's single-region checker applies the rectangle and
                // opposite filters per violating edge and reports surviving
                // edges as pseudo pairs `(edge, reverse(edge))`, matching the
                // public Region.space_check output.
                let unit_direction = |edge: Edge| -> [f64; 2] {
                    let dx = edge.end.x as f64 - edge.start.x as f64;
                    let dy = edge.end.y as f64 - edge.start.y as f64;
                    let length = dx.hypot(dy);
                    if length == 0.0 {
                        [0.0, 0.0]
                    } else {
                        [dx / length, dy / length]
                    }
                };
                let directions: Vec<[f64; 2]> =
                    edges.iter().map(|edge| unit_direction(edge.edge)).collect();
                let mut polygon_edges: Vec<Vec<usize>> = vec![Vec::new(); polygon_count];
                for (first, second, _) in &violations {
                    for index in [*first, *second] {
                        let list = &mut polygon_edges[edges[index].polygon];
                        if !list.contains(&index) {
                            list.push(index);
                        }
                    }
                }
                let mut opposite = vec![false; edges.len()];
                for indices in &polygon_edges {
                    for (position, &first) in indices.iter().enumerate() {
                        let a = directions[first];
                        opposite[first] =
                            indices.iter().enumerate().any(|(other_position, &second)| {
                                if other_position == position {
                                    return false;
                                }
                                let b = directions[second];
                                a[0] * b[0] + a[1] * b[1] < -0.999
                            });
                    }
                }
                let mut kept = Vec::new();
                let mut seen = vec![false; edges.len()];
                for (first, second, _) in &violations {
                    for index in [*first, *second] {
                        if seen[index] {
                            continue;
                        }
                        seen[index] = true;
                        if options.rect_filter != RectFilter::NoRectFilter
                            && rect_mask_matches(masks[edges[index].polygon], options.rect_filter)
                        {
                            continue;
                        }
                        match options.opposite_filter {
                            OppositeFilter::NoOppositeFilter => {}
                            OppositeFilter::OnlyOpposite => {
                                if !opposite[index] {
                                    continue;
                                }
                            }
                            OppositeFilter::NotOpposite => {
                                if opposite[index] {
                                    continue;
                                }
                            }
                        }
                        kept.push(index);
                    }
                }
                for index in kept {
                    pairs.push(EdgePair::new(
                        edges[index].edge,
                        edges[index].edge.reversed(),
                    ));
                }
            } else {
                for (_, _, clipped) in violations {
                    pairs.push(clipped);
                }
            }
        }
        EdgePairs::new(pairs)
    }

    /// Minimum-width check.
    pub fn width_check(&self, d: u64, options: CheckOptions) -> EdgePairs {
        self.single_layer_check(d, options, SingleLayerKind::Width)
    }

    /// Minimum-space check (all pairs; includes notches and isolated gaps).
    pub fn space_check(&self, d: u64, options: CheckOptions) -> EdgePairs {
        self.single_layer_check(d, options, SingleLayerKind::Space)
    }

    /// Minimum-space check between different polygons.
    pub fn isolated_check(&self, d: u64, options: CheckOptions) -> EdgePairs {
        self.single_layer_check(d, options, SingleLayerKind::Isolated)
    }

    /// Minimum-space check within the same polygon.
    pub fn notch_check(&self, d: u64, options: CheckOptions) -> EdgePairs {
        self.single_layer_check(d, options, SingleLayerKind::Notch)
    }

    fn point_on_region_boundary(region: &Region, point: Vec2) -> bool {
        let px = i128::from(point.x);
        let py = i128::from(point.y);
        for polygon in region.each_merged() {
            for contour in polygon.contours() {
                let points = contour.points();
                let count = points.len();
                for index in 0..count {
                    let a = points[index];
                    let b = points[(index + 1) % count];
                    let ax = i128::from(a.x);
                    let ay = i128::from(a.y);
                    let bx = i128::from(b.x);
                    let by = i128::from(b.y);
                    if (bx - ax) * (py - ay) - (by - ay) * (px - ax) != 0 {
                        continue;
                    }
                    if (px - ax) * (px - bx) + (py - ay) * (py - by) <= 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn overlap_segment_midpoint_inside_both(&self, other: &Region, e1: Edge, e2: Edge) -> bool {
        let inside_both = |point: Vec2| -> bool {
            self.point_in_region(point) == crate::geometry::PointLocation::Inside
                && other.point_in_region(point) == crate::geometry::PointLocation::Inside
        };
        let a0 = [e1.start.x as f64, e1.start.y as f64];
        let a1 = [e1.end.x as f64, e1.end.y as f64];
        let b0 = [e2.start.x as f64, e2.start.y as f64];
        let b1 = [e2.end.x as f64, e2.end.y as f64];
        let da = [a1[0] - a0[0], a1[1] - a0[1]];
        let db = [b1[0] - b0[0], b1[1] - b0[1]];
        let len_a2 = da[0] * da[0] + da[1] * da[1];
        let len_b2 = db[0] * db[0] + db[1] * db[1];
        if len_a2 > 0.0 && len_b2 > 0.0 && (da[0] * db[1] - da[1] * db[0]).abs() < 1e-9 {
            let t_b0 = ((b0[0] - a0[0]) * da[0] + (b0[1] - a0[1]) * da[1]) / len_a2;
            let t_b1 = ((b1[0] - a0[0]) * da[0] + (b1[1] - a0[1]) * da[1]) / len_a2;
            let overlap_lo = 0.0_f64.max(t_b0.min(t_b1));
            let overlap_hi = 1.0_f64.min(t_b0.max(t_b1));
            if overlap_lo <= overlap_hi {
                let t_mid = (overlap_lo + overlap_hi) / 2.0;
                let pa = [a0[0] + da[0] * t_mid, a0[1] + da[1] * t_mid];
                let t_b = ((pa[0] - b0[0]) * db[0] + (pa[1] - b0[1]) * db[1]) / len_b2;
                let tb = t_b.clamp(0.0, 1.0);
                let pb = [b0[0] + db[0] * tb, b0[1] + db[1] * tb];
                let pa_i = Vec2::new(pa[0].round() as Scalar, pa[1].round() as Scalar);
                let pb_i = Vec2::new(pb[0].round() as Scalar, pb[1].round() as Scalar);
                if Self::point_on_region_boundary(other, pa_i)
                    || Self::point_on_region_boundary(self, pb_i)
                {
                    return false;
                }
                let mid = Vec2::new(
                    ((pa[0] + pb[0]) / 2.0).round() as Scalar,
                    ((pa[1] + pb[1]) / 2.0).round() as Scalar,
                );
                if inside_both(mid) {
                    return true;
                }
            }
        }
        let project = |p: [f64; 2], s0: [f64; 2], s1: [f64; 2]| -> ([f64; 2], f64) {
            let dx = s1[0] - s0[0];
            let dy = s1[1] - s0[1];
            let len2 = dx * dx + dy * dy;
            let t = if len2 == 0.0 {
                0.0
            } else {
                (((p[0] - s0[0]) * dx + (p[1] - s0[1]) * dy) / len2).clamp(0.0, 1.0)
            };
            let q = [s0[0] + t * dx, s0[1] + t * dy];
            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
            (q, d2)
        };
        let am = [(a0[0] + a1[0]) / 2.0, (a0[1] + a1[1]) / 2.0];
        let bm = [(b0[0] + b1[0]) / 2.0, (b0[1] + b1[1]) / 2.0];
        let mut pairs: Vec<([f64; 2], [f64; 2], f64)> = Vec::new();
        for p in [a0, a1, am] {
            let (q, d2) = project(p, b0, b1);
            pairs.push((p, q, d2));
        }
        for p in [b0, b1, bm] {
            let (q, d2) = project(p, a0, a1);
            pairs.push((q, p, d2));
        }
        let min_d2 = pairs
            .iter()
            .map(|(_, _, d2)| *d2)
            .fold(f64::INFINITY, f64::min);
        for (p, q, d2) in pairs {
            if d2 > min_d2 + 1e-6 {
                continue;
            }
            let p_i = Vec2::new(p[0].round() as Scalar, p[1].round() as Scalar);
            let q_i = Vec2::new(q[0].round() as Scalar, q[1].round() as Scalar);
            if Self::point_on_region_boundary(other, p_i)
                || Self::point_on_region_boundary(self, q_i)
            {
                return false;
            }
            let mid = Vec2::new(
                ((p[0] + q[0]) / 2.0).round() as Scalar,
                ((p[1] + q[1]) / 2.0).round() as Scalar,
            );
            if inside_both(mid) {
                return true;
            }
        }
        false
    }

    fn two_layer_check(
        &self,
        other: &Region,
        d: u64,
        options: CheckOptions,
        kind: TwoLayerKind,
    ) -> EdgePairs {
        let first_edges = drc_edges(self);
        let second_edges = drc_edges(other);
        let d_f = d as f64;
        let ignore = options.ignore_angle.unwrap_or(90.0);
        let mut pairs = Vec::new();
        let mut violations: Vec<(usize, usize, EdgePair)> = Vec::new();
        let mut violated_first = vec![false; first_edges.len()];
        let mut had_violation = false;
        let order_b = sorted_indices(&second_edges);
        for (first_index, e1) in first_edges.iter().enumerate() {
            for &j in &order_b {
                let e2 = &second_edges[j];
                if e2.bbox.min.x as f64 - e1.bbox.max.x as f64 >= d_f {
                    break;
                }
                if !bbox_within(e1.bbox, e2.bbox, d_f, options.metrics) {
                    continue;
                }
                if direction_angle(e1.edge, e2.edge) >= ignore {
                    continue;
                }
                if !projection_ok(e1.edge, e2.edge, &options) {
                    continue;
                }
                let facing = match kind {
                    TwoLayerKind::Separation => facing_space(e1, e2),
                    TwoLayerKind::Inside | TwoLayerKind::Enclosed => facing_inside(e1, e2),
                    TwoLayerKind::Overlap => facing_width(e1, e2),
                    TwoLayerKind::Enclosing => facing_enclosing(e1, e2),
                };
                let distance = segment_distance_metric(e1.edge, e2.edge, options.metrics);
                let zero_allowed =
                    zero_distance_allowed(e1.edge, e2.edge, options.zero_distance_mode);
                if distance == 0.0 && !zero_allowed {
                    continue;
                }
                let normal_dot = e1.inward[0] * e2.inward[0] + e1.inward[1] * e2.inward[1];
                let zero_facing = distance == 0.0
                    && zero_allowed
                    && match kind {
                        TwoLayerKind::Separation | TwoLayerKind::Overlap => normal_dot < -0.99,
                        TwoLayerKind::Inside | TwoLayerKind::Enclosed | TwoLayerKind::Enclosing => {
                            normal_dot > 0.99
                        }
                    };
                if !facing && !zero_facing {
                    continue;
                }
                if distance >= d_f {
                    continue;
                }
                if options.shielded {
                    match kind {
                        TwoLayerKind::Separation => {
                            if midpoint_has_material(self, e1.edge, e2.edge)
                                || midpoint_has_material(other, e1.edge, e2.edge)
                            {
                                continue;
                            }
                        }
                        TwoLayerKind::Inside | TwoLayerKind::Enclosed | TwoLayerKind::Enclosing => {
                            let outer = if matches!(kind, TwoLayerKind::Enclosing) {
                                self
                            } else {
                                other
                            };
                            if !midpoint_inside(outer, e1.edge, e2.edge, true) {
                                continue;
                            }
                        }
                        TwoLayerKind::Overlap => {
                            if distance > 0.0 {
                                let self_polys = self.each_merged();
                                let other_polys = other.each_merged();
                                if self_polys.get(e1.polygon) == other_polys.get(e2.polygon) {
                                    continue;
                                }
                                if !self
                                    .overlap_segment_midpoint_inside_both(other, e1.edge, e2.edge)
                                {
                                    continue;
                                }
                            }
                        }
                    }
                }
                let pair = EdgePair::new(e1.edge, e2.edge);
                if let Some(clipped) = clip_pair(pair, d_f, options.whole_edges, options.metrics) {
                    if options.negative {
                        violated_first[first_index] = true;
                        had_violation = true;
                    } else {
                        violations.push((first_index, j, clipped));
                    }
                }
            }
        }
        if options.negative {
            if matches!(kind, TwoLayerKind::Separation) {
                let overlap =
                    self.boolean(other, crate::geometry::boolean::BooleanRule::Intersection);
                if !had_violation && overlap.is_empty() {
                    return EdgePairs::new(pairs);
                }
                for (index, edge) in first_edges.iter().enumerate() {
                    if !violated_first[index] {
                        pairs.push(EdgePair::new(edge.edge, edge.edge.reversed()));
                    }
                }
            }
        } else {
            // KLayout's rectangle filter classifies the sides of rectangular
            // figures in the first input region only; the second input is
            // opposing geometry checked against it.
            let first_count = first_edges
                .iter()
                .map(|edge| edge.polygon + 1)
                .max()
                .unwrap_or(0);
            let mut first_masks = vec![0_u8; first_count];
            for (first, _, _) in &violations {
                let e1 = &first_edges[*first];
                if let Some(side) = e1.side {
                    first_masks[e1.polygon] |= 1 << (side % 4);
                }
            }
            let first_suppressed: Vec<bool> = first_masks
                .iter()
                .map(|mask| rect_mask_matches(*mask, options.rect_filter))
                .collect();
            let unit_direction = |edge: Edge| -> [f64; 2] {
                let dx = edge.end.x as f64 - edge.start.x as f64;
                let dy = edge.end.y as f64 - edge.start.y as f64;
                let length = dx.hypot(dy);
                if length == 0.0 {
                    [0.0, 0.0]
                } else {
                    [dx / length, dy / length]
                }
            };
            let directions: Vec<[f64; 2]> = first_edges
                .iter()
                .map(|edge| unit_direction(edge.edge))
                .collect();
            let mut polygon_violations: Vec<Vec<usize>> = vec![Vec::new(); first_count];
            for (first, _, _) in &violations {
                let polygon = first_edges[*first].polygon;
                polygon_violations[polygon].push(*first);
            }
            let mut opposite = vec![false; first_edges.len()];
            for indices in &polygon_violations {
                for (position, &first) in indices.iter().enumerate() {
                    let a = directions[first];
                    opposite[first] = indices.iter().enumerate().any(|(other_pos, &second)| {
                        if other_pos == position {
                            return false;
                        }
                        let b = directions[second];
                        a[0] * b[0] + a[1] * b[1] < -0.999
                    });
                }
            }
            for (first, _second, clipped) in violations {
                let e1 = &first_edges[first];
                if first_suppressed.get(e1.polygon).copied().unwrap_or(false) {
                    continue;
                }
                match options.opposite_filter {
                    OppositeFilter::NoOppositeFilter => {}
                    OppositeFilter::OnlyOpposite => {
                        if !opposite[first] {
                            continue;
                        }
                    }
                    OppositeFilter::NotOpposite => {
                        if opposite[first] {
                            continue;
                        }
                    }
                }
                pairs.push(clipped);
            }
        }
        EdgePairs::new(pairs)
    }

    /// Minimum separation to another region.
    pub fn separation_check(&self, other: &Region, d: u64, options: CheckOptions) -> EdgePairs {
        self.two_layer_check(other, d, options, TwoLayerKind::Separation)
    }

    /// Checks that this region lies inside `other` with margin `d`.
    pub fn inside_check(&self, other: &Region, d: u64, options: CheckOptions) -> EdgePairs {
        self.two_layer_check(other, d, options, TwoLayerKind::Inside)
    }

    /// `enclosed_check` alias of [`Self::inside_check`].
    pub fn enclosed_check(&self, other: &Region, d: u64, options: CheckOptions) -> EdgePairs {
        self.two_layer_check(other, d, options, TwoLayerKind::Enclosed)
    }

    /// Checks that this region encloses `other` with margin `d`.
    pub fn enclosing_check(&self, other: &Region, d: u64, options: CheckOptions) -> EdgePairs {
        self.two_layer_check(other, d, options, TwoLayerKind::Enclosing)
    }

    /// Minimum-overlap check against another region.
    pub fn overlap_check(&self, other: &Region, d: u64, options: CheckOptions) -> EdgePairs {
        self.two_layer_check(other, d, options, TwoLayerKind::Overlap)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SingleLayerKind {
    Width,
    Space,
    Isolated,
    Notch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TwoLayerKind {
    Separation,
    Inside,
    Enclosed,
    Enclosing,
    Overlap,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Contour, Polygon};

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

    fn region(polygons: Vec<Polygon>) -> Region {
        Region::from_shapes(polygons)
    }

    #[test]
    fn edges_follow_klayout_orientation_and_modes() {
        let l_shape = Polygon::new(
            Contour(vec![
                Vec2::new(0, 0),
                Vec2::new(50, 0),
                Vec2::new(50, 30),
                Vec2::new(30, 30),
                Vec2::new(30, 10),
                Vec2::new(0, 10),
            ]),
            Vec::new(),
        );
        let r = region(vec![l_shape]);
        let edges = r.edges(EdgeMode::All);
        assert_eq!(edges.len(), 6);
        assert!(edges
            .iter()
            .any(|e| e.start == Vec2::new(0, 0) && e.end == Vec2::new(0, 10)));
        assert_eq!(r.edges(EdgeMode::Convex).len(), 4);
        assert_eq!(r.edges(EdgeMode::Concave).len(), 0);
        assert_eq!(r.edges(EdgeMode::Step).len(), 2);
        assert_eq!(r.edges(EdgeMode::StepIn).len(), 1);
        assert_eq!(r.edges(EdgeMode::StepOut).len(), 1);
    }

    #[test]
    fn width_space_and_hole_checks_find_violations() {
        let box_region = region(vec![rect(0, 0, 100, 100)]);
        let options = CheckOptions::default();
        assert_eq!(box_region.width_check(100, options).len(), 0);
        assert_eq!(box_region.width_check(101, options).len(), 2);

        let two = region(vec![rect(0, 0, 100, 100), rect(120, 0, 220, 100)]);
        assert_eq!(two.space_check(20, options).len(), 0);
        assert_eq!(two.space_check(21, options).len(), 1);
        assert_eq!(two.isolated_check(21, options).len(), 1);
        assert_eq!(two.notch_check(21, options).len(), 0);

        let left = region(vec![rect(0, 0, 10, 10)]);
        let right = region(vec![rect(12, 0, 22, 10)]);
        assert_eq!(left.separation_check(&right, 2, options).len(), 0);
        assert_eq!(left.separation_check(&right, 3, options).len(), 1);
    }

    #[test]
    fn inside_enclosing_overlap_and_grid_checks() {
        let options = CheckOptions::default();
        let outer = region(vec![rect(0, 0, 100, 100)]);
        let inner = region(vec![rect(10, 10, 90, 90)]);
        assert_eq!(inner.inside_check(&outer, 10, options).len(), 0);
        assert_eq!(inner.inside_check(&outer, 11, options).len(), 4);
        assert_eq!(inner.enclosed_check(&outer, 11, options).len(), 4);
        assert_eq!(outer.enclosing_check(&inner, 11, options).len(), 4);

        let left = region(vec![rect(0, 0, 10, 10)]);
        let right = region(vec![rect(5, 0, 15, 10)]);
        assert_eq!(left.overlap_check(&right, 5, options).len(), 0);
        assert_eq!(left.overlap_check(&right, 6, options).len(), 1);

        let grid = region(vec![Polygon::new(
            Contour(vec![Vec2::new(0, 0), Vec2::new(10, 0), Vec2::new(10, 7)]),
            Vec::new(),
        )]);
        assert_eq!(grid.grid_check(5, 5).len(), 1);
    }

    #[test]
    fn zero_distance_modes_cover_touching_and_coincident_edges() {
        let left = region(vec![rect(0, 0, 100, 100)]);
        let right = region(vec![rect(100, 0, 200, 100)]);
        let default = CheckOptions::default();
        assert_eq!(left.separation_check(&right, 10, default).len(), 1);
        let never = CheckOptions {
            zero_distance_mode: ZeroDistanceMode::NeverIncludeZeroDistance,
            ..default
        };
        assert_eq!(left.separation_check(&right, 10, never).len(), 0);
        let overlapping = CheckOptions {
            zero_distance_mode: ZeroDistanceMode::IncludeZeroDistanceWhenOverlapping,
            ..default
        };
        assert_eq!(left.separation_check(&right, 10, overlapping).len(), 1);
        let corner = region(vec![rect(100, 100, 200, 200)]);
        assert_eq!(left.separation_check(&corner, 10, default).len(), 2);
        assert_eq!(left.separation_check(&corner, 10, overlapping).len(), 0);
        assert_eq!(left.inside_check(&left, 10, default).len(), 4);
        assert_eq!(left.inside_check(&left, 10, never).len(), 0);
    }

    #[test]
    fn two_layer_rect_and_opposite_filters_match_klayout_rules() {
        let center = region(vec![rect(0, 0, 100, 100)]);
        let right = region(vec![rect(120, 0, 220, 100)]);
        let left = region(vec![rect(-120, 0, -20, 100)]);
        let default = CheckOptions::default();
        let one_side = CheckOptions {
            rect_filter: RectFilter::OneSideAllowed,
            ..default
        };
        assert_eq!(center.separation_check(&right, 50, default).len(), 1);
        assert_eq!(center.separation_check(&right, 50, one_side).len(), 0);
        let diagonal = region(vec![rect(120, 120, 220, 220)]);
        let connected = CheckOptions {
            rect_filter: RectFilter::TwoConnectedSidesAllowed,
            ..default
        };
        assert_eq!(center.separation_check(&diagonal, 50, default).len(), 2);
        assert_eq!(center.separation_check(&diagonal, 50, connected).len(), 0);
        let both = region(vec![rect(-120, 0, -20, 100), rect(120, 0, 220, 100)]);
        let only_opposite = CheckOptions {
            opposite_filter: OppositeFilter::OnlyOpposite,
            ..default
        };
        let not_opposite = CheckOptions {
            opposite_filter: OppositeFilter::NotOpposite,
            ..default
        };
        assert_eq!(center.separation_check(&both, 50, only_opposite).len(), 2);
        assert_eq!(center.separation_check(&both, 50, not_opposite).len(), 0);
        assert_eq!(center.separation_check(&left, 50, only_opposite).len(), 0);
        assert_eq!(center.separation_check(&left, 50, not_opposite).len(), 1);
    }

    #[test]
    fn single_layer_filters_emit_filtered_edge_markers() {
        let two = region(vec![rect(0, 0, 100, 100), rect(130, 0, 230, 100)]);
        let default = CheckOptions::default();
        assert_eq!(two.space_check(50, default).len(), 1);
        let one_side = CheckOptions {
            rect_filter: RectFilter::OneSideAllowed,
            ..default
        };
        assert_eq!(two.space_check(50, one_side).len(), 0);
        let two_connected = CheckOptions {
            rect_filter: RectFilter::TwoConnectedSidesAllowed,
            ..default
        };
        assert_eq!(two.space_check(50, two_connected).len(), 2);
        let not_opposite = CheckOptions {
            opposite_filter: OppositeFilter::NotOpposite,
            ..default
        };
        assert_eq!(two.space_check(50, not_opposite).len(), 2);
        let only_opposite = CheckOptions {
            opposite_filter: OppositeFilter::OnlyOpposite,
            ..default
        };
        assert_eq!(two.space_check(50, only_opposite).len(), 0);
        let three = region(vec![
            rect(0, 0, 100, 100),
            rect(-120, 0, -20, 100),
            rect(120, 0, 220, 100),
        ]);
        assert_eq!(three.space_check(50, one_side).len(), 2);
        assert_eq!(three.space_check(50, two_connected).len(), 4);
        assert_eq!(three.space_check(50, only_opposite).len(), 2);
        assert_eq!(three.space_check(50, not_opposite).len(), 2);
    }

    #[test]
    fn negative_single_layer_checks_match_edge_markers() {
        let two = region(vec![rect(0, 0, 100, 100), rect(130, 0, 230, 100)]);
        let default = CheckOptions::default();
        let negative = CheckOptions {
            negative: true,
            ..default
        };
        assert_eq!(two.width_check(20, negative).len(), 8);
        assert_eq!(two.space_check(20, negative).len(), 8);
        assert_eq!(two.space_check(40, negative).len(), 6);
        assert_eq!(two.notch_check(20, negative).len(), 8);
        // KLayout's isolated negative check reports nothing when no isolation
        // violation exists.
        assert_eq!(two.isolated_check(20, negative).len(), 0);
        assert_eq!(two.isolated_check(40, negative).len(), 6);
        let single = region(vec![rect(0, 0, 100, 100)]);
        assert_eq!(single.isolated_check(120, negative).len(), 0);
    }

    #[test]
    fn overlap_check_uses_facing_width_semantics() {
        let outer = region(vec![rect(0, 0, 100, 100)]);
        let inner = region(vec![rect(20, 20, 80, 80)]);
        let default = CheckOptions::default();
        assert_eq!(outer.overlap_check(&inner, 50, default).len(), 0);
        assert_eq!(outer.overlap_check(&inner, 99, default).len(), 4);
        assert_eq!(outer.overlap_check(&inner, 100, default).len(), 4);
        let partial = region(vec![rect(50, 50, 150, 150)]);
        assert_eq!(outer.overlap_check(&partial, 50, default).len(), 0);
        assert_eq!(outer.overlap_check(&partial, 100, default).len(), 2);
    }
}
