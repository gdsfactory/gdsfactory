//! PyO3 bindings for the integer geometry kernel (`gdsf-kernel`).
//!
//! Coordinates are the kernel's integer `Scalar` (i32 by default); no unit is
//! implied and no micron conversion happens here. Every point crosses the
//! boundary as an `(x, y)` integer pair, and contour/polygon inputs are
//! sequences of those pairs.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use gdsf_sdk::gdsf_kernel::geometry::boolean as model_boolean;
use gdsf_sdk::gdsf_kernel::geometry::boolean::{
    BooleanRule as ModelBooleanRule, FillRule as ModelFillRule,
};
use gdsf_sdk::gdsf_kernel::geometry::{
    Bbox as ModelBbox, Contour as ModelContour, Orientation as ModelOrientation, PointLocation,
    Polygon as ModelPolygon, ValidationError as ModelValidationError, Vec2,
};
use gdsf_sdk::gdsf_kernel::region::{Region as ModelRegion, RegionBuilder as ModelRegionBuilder};

pub use gdsf_sdk::gdsf_kernel::geometry::Scalar;
pub use gdsf_sdk::gdsf_kernel::geometry::{
    COORD_MAX as KERNEL_COORD_MAX, COORD_MIN as KERNEL_COORD_MIN,
};

/// A point in the kernel's coordinate contract, as an `(x, y)` integer pair.
///
/// The kernel's default coordinate scalar is `i32`; the range is
/// `COORD_MIN..=COORD_MAX`.
#[pyclass(
    name = "BooleanRule",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyBooleanRule {
    Union,
    Intersection,
    Difference,
    Xor,
}

impl From<PyBooleanRule> for ModelBooleanRule {
    fn from(rule: PyBooleanRule) -> Self {
        match rule {
            PyBooleanRule::Union => Self::Union,
            PyBooleanRule::Intersection => Self::Intersection,
            PyBooleanRule::Difference => Self::Difference,
            PyBooleanRule::Xor => Self::Xor,
        }
    }
}

/// The winding rule that decides which planar regions are filled.
#[pyclass(
    name = "FillRule",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyFillRule {
    EvenOdd,
    NonZero,
    Positive,
    Negative,
}

impl From<PyFillRule> for ModelFillRule {
    fn from(rule: PyFillRule) -> Self {
        match rule {
            PyFillRule::EvenOdd => Self::EvenOdd,
            PyFillRule::NonZero => Self::NonZero,
            PyFillRule::Positive => Self::Positive,
            PyFillRule::Negative => Self::Negative,
        }
    }
}

/// The turn made by the ordered triple `a -> b -> c`.
#[pyclass(
    name = "Orientation",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyOrientation {
    Clockwise,
    Collinear,
    CounterClockwise,
}

impl From<ModelOrientation> for PyOrientation {
    fn from(value: ModelOrientation) -> Self {
        match value {
            ModelOrientation::Clockwise => Self::Clockwise,
            ModelOrientation::Collinear => Self::Collinear,
            ModelOrientation::CounterClockwise => Self::CounterClockwise,
        }
    }
}

/// Where a point lies relative to a polygon or region.
#[pyclass(
    name = "PointLocation",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyPointLocation {
    Inside,
    Outside,
    Boundary,
}

impl From<PointLocation> for PyPointLocation {
    fn from(value: PointLocation) -> Self {
        match value {
            PointLocation::Inside => Self::Inside,
            PointLocation::Outside => Self::Outside,
            PointLocation::Boundary => Self::Boundary,
        }
    }
}

fn point(value: (Scalar, Scalar)) -> Vec2 {
    Vec2::new(value.0, value.1)
}

fn points(vertices: Vec<(Scalar, Scalar)>) -> Vec<Vec2> {
    vertices.into_iter().map(point).collect()
}

fn vertex(value: Vec2) -> (Scalar, Scalar) {
    (value.x, value.y)
}

fn vertices(contour: &ModelContour) -> Vec<(Scalar, Scalar)> {
    contour.iter().map(|value| vertex(*value)).collect()
}

fn validation_error(error: ModelValidationError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn contour(vertices: Vec<(Scalar, Scalar)>) -> ModelContour {
    ModelContour::new(points(vertices))
}

fn polygon(outer: Vec<(Scalar, Scalar)>, holes: Vec<Vec<(Scalar, Scalar)>>) -> ModelPolygon {
    ModelPolygon::new(contour(outer), holes.into_iter().map(contour).collect())
}

fn polygons(polygons: Vec<PyPolygon>) -> Vec<ModelPolygon> {
    polygons.into_iter().map(|value| value.0).collect()
}

fn overlay_polygons(
    subject: &[ModelPolygon],
    clip: &[ModelPolygon],
    rule: ModelBooleanRule,
    fill_rule: ModelFillRule,
) -> Vec<PyPolygon> {
    model_boolean::boolean(subject, clip, rule, fill_rule)
        .into_iter()
        .map(PyPolygon)
        .collect()
}

/// A boundary cycle of integer points.
#[pyclass(
    name = "Contour",
    module = "gdsfactory._gdsf.kernel",
    eq,
    from_py_object
)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PyContour(pub ModelContour);

#[pymethods]
impl PyContour {
    /// Builds a contour from a sequence of `(x, y)` integer pairs.
    ///
    /// The closing edge from the last vertex to the first is implicit.
    #[new]
    fn new(vertices: Vec<(Scalar, Scalar)>) -> Self {
        Self(contour(vertices))
    }

    /// The vertices in boundary order.
    fn points(&self) -> Vec<(Scalar, Scalar)> {
        vertices(&self.0)
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        format!("Contour({:?})", self.points())
    }

    /// Twice the signed area (shoelace sum): counter-clockwise positive.
    fn signed_area2(&self) -> i128 {
        self.0.signed_area2()
    }

    /// The unsigned area as a float.
    fn area(&self) -> f64 {
        self.0.area()
    }

    /// The Euclidean boundary length as a float.
    fn perimeter(&self) -> f64 {
        self.0.perimeter()
    }

    /// The smallest box containing every vertex.
    fn bounding_box(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }

    /// The winding direction of the contour.
    fn orientation(&self) -> PyOrientation {
        self.0.orientation().into()
    }

    /// The canonical form: no repeated closing/duplicate/collinear vertices,
    /// counter-clockwise, starting at the lexicographically smallest vertex.
    /// `None` when fewer than three vertices or zero area remain.
    fn normalized(&self) -> Option<PyContour> {
        self.0.normalized().map(PyContour)
    }
}

/// An inclusive axis-aligned integer bounding box.
#[pyclass(name = "Bbox", module = "gdsfactory._gdsf.kernel", eq, from_py_object)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PyBbox(pub ModelBbox);

#[pymethods]
impl PyBbox {
    /// Builds a box from its inclusive lower and upper corners.
    #[new]
    fn new(min: (Scalar, Scalar), max: (Scalar, Scalar)) -> Self {
        Self(ModelBbox {
            min: point(min),
            max: point(max),
        })
    }

    /// The smallest box containing every point.
    #[staticmethod]
    fn from_points(vertices: Vec<(Scalar, Scalar)>) -> Self {
        Self(ModelBbox::from_points(points(vertices)))
    }

    #[getter]
    fn min(&self) -> (Scalar, Scalar) {
        vertex(self.0.min)
    }

    #[getter]
    fn max(&self) -> (Scalar, Scalar) {
        vertex(self.0.max)
    }

    fn __repr__(&self) -> String {
        format!("Bbox({:?}, {:?})", self.min(), self.max())
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn width(&self) -> Scalar {
        self.0.width()
    }

    fn height(&self) -> Scalar {
        self.0.height()
    }

    fn contains(&self, value: (Scalar, Scalar)) -> bool {
        self.0.contains(point(value))
    }

    fn overlaps(&self, other: &PyBbox) -> bool {
        self.0.overlaps(&other.0)
    }

    fn union(&self, other: &PyBbox) -> PyBbox {
        PyBbox(self.0.union(other.0))
    }

    fn include(&mut self, value: (Scalar, Scalar)) {
        self.0.include(point(value));
    }
}

/// One outer boundary with zero or more hole boundaries.
#[pyclass(
    name = "Polygon",
    module = "gdsfactory._gdsf.kernel",
    eq,
    from_py_object
)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PyPolygon(pub ModelPolygon);

#[pymethods]
impl PyPolygon {
    /// Builds a polygon from an outer contour and optional holes.
    #[new]
    #[pyo3(signature = (outer, holes = Vec::new()))]
    fn new(outer: Vec<(Scalar, Scalar)>, holes: Vec<Vec<(Scalar, Scalar)>>) -> Self {
        Self(polygon(outer, holes))
    }

    /// The outer boundary.
    #[getter]
    fn outer(&self) -> PyContour {
        PyContour(self.0.outer.clone())
    }

    /// The hole boundaries.
    #[getter]
    fn holes(&self) -> Vec<PyContour> {
        self.0.holes.iter().cloned().map(PyContour).collect()
    }

    /// The outer contour followed by every hole.
    fn contours(&self) -> Vec<PyContour> {
        self.0.contours().cloned().map(PyContour).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Polygon(outer={:?}, holes={:?})",
            vertices(&self.0.outer),
            self.0.holes.iter().map(vertices).collect::<Vec<_>>()
        )
    }

    /// Twice the signed area, holes subtracted.
    fn signed_area2(&self) -> i128 {
        self.0.signed_area2()
    }

    /// The unsigned area as a float.
    fn area(&self) -> f64 {
        self.0.area()
    }

    /// The Euclidean boundary length of the outer contour and all holes.
    fn perimeter(&self) -> f64 {
        self.0.perimeter()
    }

    /// The smallest box containing every vertex of the polygon and its holes.
    fn bounding_box(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }

    /// The normalized polygon, or `None` if any contour collapses.
    fn normalized(&self) -> Option<PyPolygon> {
        self.0.normalized().map(PyPolygon)
    }

    /// Checks the arithmetic contract and polygon topology; raises
    /// `ValueError` with the kernel's description on failure.
    fn validate(&self) -> PyResult<()> {
        self.0.validate().map_err(validation_error)
    }

    /// Whether the polygon validates.
    fn is_valid(&self) -> bool {
        self.0.is_valid()
    }

    /// Classifies a point against the polygon (holes count as outside).
    fn point_in_polygon(&self, value: (Scalar, Scalar)) -> PyPointLocation {
        self.0.point_in_polygon(point(value)).into()
    }

    /// Whether a point is inside the polygon or on its boundary.
    fn contains(&self, value: (Scalar, Scalar)) -> bool {
        self.0.contains(point(value))
    }
}

/// A resolved planar area: normalized polygons with disjoint interiors.
#[pyclass(name = "Region", module = "gdsfactory._gdsf.kernel", from_py_object)]
#[derive(Clone, Debug, Default)]
pub struct PyRegion(pub ModelRegion);

impl PartialEq for PyRegion {
    fn eq(&self, other: &Self) -> bool {
        self.0.components() == other.0.components()
    }
}

impl Eq for PyRegion {}

#[pymethods]
impl PyRegion {
    /// Builds a region from polygons; they are validated and unioned.
    #[new]
    #[pyo3(signature = (polygons = Vec::new()))]
    fn new(polygons: Vec<PyPolygon>) -> PyResult<Self> {
        ModelRegion::new(self::polygons(polygons))
            .map(Self)
            .map_err(validation_error)
    }

    /// The empty region.
    #[staticmethod]
    fn empty() -> Self {
        Self(ModelRegion::empty())
    }

    /// Builds a region from raw boundary walks resolved under a fill rule.
    #[staticmethod]
    #[pyo3(signature = (walks, fill_rule = None))]
    fn from_walks(walks: Vec<PyContour>, fill_rule: Option<PyFillRule>) -> PyResult<Self> {
        let contours: Vec<ModelContour> = walks.into_iter().map(|walk| walk.0).collect();
        ModelRegion::from_walks(&contours, fill_rule.unwrap_or(PyFillRule::NonZero).into())
            .map(Self)
            .map_err(validation_error)
    }

    /// The polygon components.
    fn components(&self) -> Vec<PyPolygon> {
        self.0.components().iter().cloned().map(PyPolygon).collect()
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "Region(components={}, area={})",
            self.0.len(),
            self.0.area()
        )
    }

    fn __eq__(&self, other: &PyRegion) -> bool {
        self.0.components() == other.0.components()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Twice the signed area, accumulated from the components.
    fn signed_area2(&self) -> i128 {
        self.0.signed_area2()
    }

    /// The unsigned area as a float.
    fn area(&self) -> f64 {
        self.0.area()
    }

    /// The Euclidean boundary length of all components.
    fn perimeter(&self) -> f64 {
        self.0.perimeter()
    }

    /// The smallest box containing every component.
    fn bounding_box(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }

    /// Classifies a point against the whole region.
    fn point_in_region(&self, value: (Scalar, Scalar)) -> PyPointLocation {
        self.0.point_in_region(point(value)).into()
    }

    /// Whether a point is inside the region or on its boundary.
    fn contains(&self, value: (Scalar, Scalar)) -> bool {
        self.0.contains(point(value))
    }

    /// Applies a Boolean operation to two resolved regions.
    #[pyo3(signature = (other, rule = None))]
    fn boolean(&self, other: &PyRegion, rule: Option<PyBooleanRule>) -> PyRegion {
        PyRegion(
            self.0
                .boolean(&other.0, rule.unwrap_or(PyBooleanRule::Union).into()),
        )
    }

    fn union(&self, other: &PyRegion) -> PyRegion {
        PyRegion(self.0.union(&other.0))
    }

    fn intersection(&self, other: &PyRegion) -> PyRegion {
        PyRegion(self.0.intersection(&other.0))
    }

    fn difference(&self, other: &PyRegion) -> PyRegion {
        PyRegion(self.0.difference(&other.0))
    }

    fn xor(&self, other: &PyRegion) -> PyRegion {
        PyRegion(self.0.xor(&other.0))
    }
}

/// Editable accumulator for building a region.
#[pyclass(
    name = "RegionBuilder",
    module = "gdsfactory._gdsf.kernel",
    skip_from_py_object
)]
#[derive(Clone, Debug, Default)]
pub struct PyRegionBuilder(pub ModelRegionBuilder);

#[pymethods]
impl PyRegionBuilder {
    #[new]
    fn new() -> Self {
        Self(ModelRegionBuilder::new())
    }

    /// Appends a polygon without validating, merging or normalizing it.
    fn insert(&mut self, polygon: &PyPolygon) {
        self.0.insert(polygon.0.clone());
    }

    /// Appends polygons without validating, merging or normalizing them.
    fn extend(&mut self, polygons: Vec<PyPolygon>) {
        self.0.extend(polygons.into_iter().map(|value| value.0));
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Builds the region, validating and merging the accumulated polygons.
    fn build(&self) -> PyResult<PyRegion> {
        self.0
            .clone()
            .build()
            .map(PyRegion)
            .map_err(validation_error)
    }
}

/// The orientation of the ordered triple `a -> b -> c`.
#[pyfunction]
pub fn orient2d(a: (Scalar, Scalar), b: (Scalar, Scalar), c: (Scalar, Scalar)) -> PyOrientation {
    ModelOrientation::orient2d(point(a), point(b), point(c)).into()
}

/// Applies a Boolean operation to two polygon collections.
#[pyfunction]
#[pyo3(signature = (subject, clip, rule = None, fill_rule = None))]
pub fn boolean(
    subject: Vec<PyPolygon>,
    clip: Vec<PyPolygon>,
    rule: Option<PyBooleanRule>,
    fill_rule: Option<PyFillRule>,
) -> Vec<PyPolygon> {
    overlay_polygons(
        &polygons(subject),
        &polygons(clip),
        rule.unwrap_or(PyBooleanRule::Union).into(),
        fill_rule.unwrap_or(PyFillRule::NonZero).into(),
    )
}

/// The union of two polygon collections.
#[pyfunction]
#[pyo3(signature = (subject, clip, fill_rule = None))]
pub fn union(
    subject: Vec<PyPolygon>,
    clip: Vec<PyPolygon>,
    fill_rule: Option<PyFillRule>,
) -> Vec<PyPolygon> {
    overlay_polygons(
        &polygons(subject),
        &polygons(clip),
        ModelBooleanRule::Union,
        fill_rule.unwrap_or(PyFillRule::NonZero).into(),
    )
}

/// The intersection of two polygon collections.
#[pyfunction]
#[pyo3(signature = (subject, clip, fill_rule = None))]
pub fn intersection(
    subject: Vec<PyPolygon>,
    clip: Vec<PyPolygon>,
    fill_rule: Option<PyFillRule>,
) -> Vec<PyPolygon> {
    overlay_polygons(
        &polygons(subject),
        &polygons(clip),
        ModelBooleanRule::Intersection,
        fill_rule.unwrap_or(PyFillRule::NonZero).into(),
    )
}

/// The subject polygons minus the clip polygons.
#[pyfunction]
#[pyo3(signature = (subject, clip, fill_rule = None))]
pub fn difference(
    subject: Vec<PyPolygon>,
    clip: Vec<PyPolygon>,
    fill_rule: Option<PyFillRule>,
) -> Vec<PyPolygon> {
    overlay_polygons(
        &polygons(subject),
        &polygons(clip),
        ModelBooleanRule::Difference,
        fill_rule.unwrap_or(PyFillRule::NonZero).into(),
    )
}

/// The symmetric difference of two polygon collections.
#[pyfunction]
#[pyo3(signature = (subject, clip, fill_rule = None))]
pub fn xor(
    subject: Vec<PyPolygon>,
    clip: Vec<PyPolygon>,
    fill_rule: Option<PyFillRule>,
) -> Vec<PyPolygon> {
    overlay_polygons(
        &polygons(subject),
        &polygons(clip),
        ModelBooleanRule::Xor,
        fill_rule.unwrap_or(PyFillRule::NonZero).into(),
    )
}

/// Smallest coordinate allowed by the kernel's arithmetic contract.
pub const COORD_MIN: Scalar = KERNEL_COORD_MIN;
/// Largest coordinate allowed by the kernel's arithmetic contract.
pub const COORD_MAX: Scalar = KERNEL_COORD_MAX;
