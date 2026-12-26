//! PyO3 bindings for the integer geometry kernel (`gdsf-kernel`).
//!
//! Coordinates are the kernel's integer `Scalar` (i32 by default); no unit is
//! implied and no micron conversion happens here. Every point crosses the
//! boundary as an `(x, y)` integer pair, and contour/polygon inputs are
//! sequences of those pairs.

use pyo3::exceptions::{PyIOError, PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use gdsf_sdk::gdsf_kernel::geometry::boolean as model_boolean;
use gdsf_sdk::gdsf_kernel::geometry::boolean::{
    BooleanRule as ModelBooleanRule, FillRule as ModelFillRule,
};
use gdsf_sdk::gdsf_kernel::geometry::{
    Bbox as ModelBbox, Contour as ModelContour, Edge as ModelEdge, Orientation as ModelOrientation,
    PointLocation, Polygon as ModelPolygon, SegmentRelation as ModelSegmentRelation,
    ValidationError as ModelValidationError, Vec2,
};
use gdsf_sdk::gdsf_kernel::region::edges::{
    CheckOptions as ModelCheckOptions, EdgeMode as ModelEdgeMode, EdgePair as ModelEdgePair,
    EdgePairs as ModelEdgePairs, Edges as ModelEdges, Metrics as ModelMetrics,
    OppositeFilter as ModelOppositeFilter, RectFilter as ModelRectFilter,
    ZeroDistanceMode as ModelZeroDistanceMode,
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

    #[getter]
    fn left(&self) -> Scalar {
        self.0.min.x
    }

    #[getter]
    fn bottom(&self) -> Scalar {
        self.0.min.y
    }

    #[getter]
    fn right(&self) -> Scalar {
        self.0.max.x
    }

    #[getter]
    fn top(&self) -> Scalar {
        self.0.max.y
    }

    #[getter]
    fn p1(&self) -> (Scalar, Scalar) {
        vertex(self.0.min)
    }

    #[getter]
    fn p2(&self) -> (Scalar, Scalar) {
        vertex(self.0.max)
    }

    fn to_s(&self) -> String {
        if self.0.is_empty() {
            "()".to_string()
        } else {
            format!(
                "({},{};{},{})",
                self.0.min.x, self.0.min.y, self.0.max.x, self.0.max.y
            )
        }
    }

    fn __str__(&self) -> String {
        self.to_s()
    }

    fn __repr__(&self) -> String {
        self.to_s()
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

    /// Returns the box enlarged by `dx` on both axes, or by `dx` and `dy`.
    #[pyo3(signature = (dx, dy = None))]
    fn enlarged(&self, dx: Scalar, dy: Option<Scalar>) -> PyBbox {
        PyBbox(self.0.enlarged(dx, dy.unwrap_or(dx)))
    }

    /// The integer center rounded down on each axis, or `(0, 0)` if empty.
    fn center(&self) -> (Scalar, Scalar) {
        vertex(self.0.center())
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

    fn to_s(&self) -> String {
        klayout_polygon_text(&self.0)
    }

    fn __str__(&self) -> String {
        self.to_s()
    }

    fn __repr__(&self) -> String {
        self.to_s()
    }

    /// Twice the signed area, holes subtracted.
    fn signed_area2(&self) -> i128 {
        self.0.signed_area2()
    }

    /// The integer area (KLayout floors each polygon's half-integer area).
    fn area(&self) -> i128 {
        klayout_polygon_area(&self.0)
    }

    /// The integer perimeter rounded to nearest like KLayout.
    fn perimeter(&self) -> i128 {
        klayout_polygon_perimeter(&self.0)
    }

    /// The smallest box containing every vertex of the polygon and its holes.
    fn bounding_box(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }

    /// The smallest box containing every vertex (alias of `bounding_box`).
    fn bbox(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }

    /// The normalized polygon, or `None` if any contour collapses.
    fn normalized(&self) -> Option<PyPolygon> {
        self.0.normalized().map(PyPolygon)
    }

    /// Whether the polygon is one axis-aligned rectangle without holes.
    fn is_box(&self) -> bool {
        self.0.is_box()
    }

    /// Returns a translated copy, raising `ValueError` if any vertex would
    /// overflow or leave the kernel's arithmetic contract.
    fn moved(&self, dx: i128, dy: i128) -> PyResult<Self> {
        let dx = to_scalar(dx)?;
        let dy = to_scalar(dy)?;
        self.0
            .moved(dx, dy)
            .map(Self)
            .ok_or_else(|| PyValueError::new_err("translated polygon coordinate is out of range"))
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

    /// Whether a point is inside the polygon or on its outer or hole boundary,
    /// matching KLayout's `Polygon.inside`.
    fn inside(&self, value: (Scalar, Scalar)) -> bool {
        self.0.contains(point(value))
    }
}

/// Selects which edges are returned from a region.
#[pyclass(
    name = "EdgeMode",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyEdgeMode {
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

impl From<PyEdgeMode> for ModelEdgeMode {
    fn from(value: PyEdgeMode) -> Self {
        match value {
            PyEdgeMode::All => Self::All,
            PyEdgeMode::Convex => Self::Convex,
            PyEdgeMode::Concave => Self::Concave,
            PyEdgeMode::Step => Self::Step,
            PyEdgeMode::StepIn => Self::StepIn,
            PyEdgeMode::StepOut => Self::StepOut,
            PyEdgeMode::NotConvex => Self::NotConvex,
            PyEdgeMode::NotConcave => Self::NotConcave,
            PyEdgeMode::NotStep => Self::NotStep,
            PyEdgeMode::NotStepIn => Self::NotStepIn,
            PyEdgeMode::NotStepOut => Self::NotStepOut,
        }
    }
}

/// The distance metric for DRC checks.
#[pyclass(
    name = "Metrics",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyMetrics {
    Euclidian,
    Square,
    Projection,
}

impl From<PyMetrics> for ModelMetrics {
    fn from(value: PyMetrics) -> Self {
        match value {
            PyMetrics::Euclidian => Self::Euclidian,
            PyMetrics::Square => Self::Square,
            PyMetrics::Projection => Self::Projection,
        }
    }
}

/// How zero-distance edge pairs are handled.
#[pyclass(
    name = "ZeroDistanceMode",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyZeroDistanceMode {
    IncludeZeroDistanceWhenTouching,
    IncludeZeroDistanceWhenOverlapping,
    IncludeZeroDistanceWhenCollinearAndTouching,
    NeverIncludeZeroDistance,
}

impl From<PyZeroDistanceMode> for ModelZeroDistanceMode {
    fn from(value: PyZeroDistanceMode) -> Self {
        match value {
            PyZeroDistanceMode::IncludeZeroDistanceWhenTouching => {
                Self::IncludeZeroDistanceWhenTouching
            }
            PyZeroDistanceMode::IncludeZeroDistanceWhenOverlapping => {
                Self::IncludeZeroDistanceWhenOverlapping
            }
            PyZeroDistanceMode::IncludeZeroDistanceWhenCollinearAndTouching => {
                Self::IncludeZeroDistanceWhenCollinearAndTouching
            }
            PyZeroDistanceMode::NeverIncludeZeroDistance => Self::NeverIncludeZeroDistance,
        }
    }
}

/// Opposite-side error filter.
#[pyclass(
    name = "OppositeFilter",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyOppositeFilter {
    NoOppositeFilter,
    OnlyOpposite,
    NotOpposite,
}

impl From<PyOppositeFilter> for ModelOppositeFilter {
    fn from(value: PyOppositeFilter) -> Self {
        match value {
            PyOppositeFilter::NoOppositeFilter => Self::NoOppositeFilter,
            PyOppositeFilter::OnlyOpposite => Self::OnlyOpposite,
            PyOppositeFilter::NotOpposite => Self::NotOpposite,
        }
    }
}

/// Rectangular-input error filter.
#[pyclass(
    name = "RectFilter",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyRectFilter {
    NoRectFilter,
    OneSideAllowed,
    TwoConnectedSidesAllowed,
    TwoOppositeSidesAllowed,
    TwoSidesAllowed,
    ThreeSidesAllowed,
    FourSidesAllowed,
}

impl From<PyRectFilter> for ModelRectFilter {
    fn from(value: PyRectFilter) -> Self {
        match value {
            PyRectFilter::NoRectFilter => Self::NoRectFilter,
            PyRectFilter::OneSideAllowed => Self::OneSideAllowed,
            PyRectFilter::TwoConnectedSidesAllowed => Self::TwoConnectedSidesAllowed,
            PyRectFilter::TwoOppositeSidesAllowed => Self::TwoOppositeSidesAllowed,
            PyRectFilter::TwoSidesAllowed => Self::TwoSidesAllowed,
            PyRectFilter::ThreeSidesAllowed => Self::ThreeSidesAllowed,
            PyRectFilter::FourSidesAllowed => Self::FourSidesAllowed,
        }
    }
}

/// An integer transformation: mirror at the x-axis, 90-degree rotation and
/// displacement, applied in that order.
#[pyclass(name = "Trans", module = "gdsfactory._gdsf.kernel", eq, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyTrans {
    dx: Scalar,
    dy: Scalar,
    rot: u8,
    mirror: bool,
}

#[pymethods]
impl PyTrans {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        match args.len() {
            0 => Ok(Self {
                dx: 0,
                dy: 0,
                rot: 0,
                mirror: false,
            }),
            2 => Ok(Self {
                dx: to_scalar(args.get_item(0)?.extract::<i128>()?)?,
                dy: to_scalar(args.get_item(1)?.extract::<i128>()?)?,
                rot: 0,
                mirror: false,
            }),
            4 => {
                let rot = args.get_item(0)?.extract::<i128>()?.rem_euclid(4) as u8;
                let mirror = args.get_item(1)?.is_truthy()?;
                let dx = to_scalar(args.get_item(2)?.extract::<i128>()?)?;
                let dy = to_scalar(args.get_item(3)?.extract::<i128>()?)?;
                Ok(Self {
                    dx,
                    dy,
                    rot,
                    mirror,
                })
            }
            _ => Err(PyValueError::new_err(
                "Trans requires (), (dx, dy) or (rot, mirror, dx, dy)",
            )),
        }
    }

    #[getter]
    fn rot(&self) -> u8 {
        self.rot
    }
    #[getter]
    fn mirror(&self) -> bool {
        self.mirror
    }
    #[getter]
    fn disp(&self) -> (Scalar, Scalar) {
        (self.dx, self.dy)
    }
    fn is_mirror(&self) -> bool {
        self.mirror
    }
    fn trans(&self, point: (Scalar, Scalar)) -> (Scalar, Scalar) {
        let mut x = point.0;
        let y = if self.mirror { -point.1 } else { point.1 };
        let (nx, ny) = match self.rot {
            0 => (x, y),
            1 => (-y, x),
            2 => (-x, -y),
            _ => (y, -x),
        };
        x = nx + self.dx;
        (x, ny + self.dy)
    }
    fn to_s(&self) -> String {
        let prefix = if self.rot == 0 && !self.mirror {
            "r0".to_string()
        } else if self.mirror {
            format!("m{}", self.rot as i16 * 45)
        } else {
            format!("r{}", self.rot as i16 * 90)
        };
        format!("{prefix} {},{ }", self.dx, self.dy)
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

/// A complex transformation: magnification, mirror at the x-axis, arbitrary
/// rotation and displacement, rounded to integer coordinates.
#[pyclass(
    name = "ICplxTrans",
    module = "gdsfactory._gdsf.kernel",
    eq,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyCplxTrans {
    mag: f64,
    angle: f64,
    mirror: bool,
    dx: f64,
    dy: f64,
}

#[pymethods]
impl PyCplxTrans {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        match args.len() {
            0 => Ok(Self {
                mag: 1.0,
                angle: 0.0,
                mirror: false,
                dx: 0.0,
                dy: 0.0,
            }),
            2 => Ok(Self {
                mag: 1.0,
                angle: 0.0,
                mirror: false,
                dx: args.get_item(0)?.extract::<f64>()?,
                dy: args.get_item(1)?.extract::<f64>()?,
            }),
            5 => {
                let mag = args.get_item(0)?.extract::<f64>()?;
                if !(mag > 0.0) || !mag.is_finite() {
                    return Err(PyValueError::new_err(
                        "ICplxTrans magnification must be positive",
                    ));
                }
                Ok(Self {
                    mag,
                    angle: args.get_item(1)?.extract::<f64>()?,
                    mirror: args.get_item(2)?.is_truthy()?,
                    dx: args.get_item(3)?.extract::<f64>()?,
                    dy: args.get_item(4)?.extract::<f64>()?,
                })
            }
            _ => Err(PyValueError::new_err(
                "ICplxTrans requires (), (dx, dy) or (mag, angle, mirror, dx, dy)",
            )),
        }
    }

    #[getter]
    fn mag(&self) -> f64 {
        self.mag
    }
    #[getter]
    fn angle(&self) -> f64 {
        self.angle
    }
    #[getter]
    fn mirror(&self) -> bool {
        self.mirror
    }
    #[getter]
    fn disp(&self) -> (f64, f64) {
        (self.dx, self.dy)
    }
    fn is_mirror(&self) -> bool {
        self.mirror
    }
    fn trans(&self, point: (Scalar, Scalar)) -> (Scalar, Scalar) {
        let mut x = point.0 as f64 * self.mag;
        let mut y = point.1 as f64 * self.mag;
        if self.mirror {
            y = -y;
        }
        let radians = self.angle.to_radians();
        let (sin, cos) = radians.sin_cos();
        let rx = x * cos - y * sin;
        let ry = x * sin + y * cos;
        x = rx + self.dx;
        y = ry + self.dy;
        let round_half = |value: f64| -> Scalar {
            let nudged = value + value.signum() * 1e-9;
            nudged.round() as Scalar
        };
        (round_half(x), round_half(y))
    }
    fn to_s(&self) -> String {
        format!(
            "m{} *{} {},{ }",
            self.angle / 2.0,
            self.mag,
            self.dx,
            self.dy
        )
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

impl PyCplxTrans {
    pub(crate) fn identity() -> Self {
        Self {
            mag: 1.0,
            angle: 0.0,
            mirror: false,
            dx: 0.0,
            dy: 0.0,
        }
    }
}

/// A flat shape exposed by `RecursiveShapeIterator` for a kernel Region.
///
/// Regions have no cell hierarchy in this kernel, so the iterator yields one
/// shape per raw or merged polygon with an identity transformation.
#[pyclass(name = "Shape", module = "gdsfactory._gdsf.kernel", from_py_object)]
#[derive(Clone)]
pub struct PyShape {
    polygon: ModelPolygon,
}

#[pymethods]
impl PyShape {
    #[getter]
    fn polygon(&self) -> PyPolygon {
        PyPolygon(self.polygon.clone())
    }
    fn shape(&self) -> Self {
        self.clone()
    }
    fn trans(&self) -> PyCplxTrans {
        PyCplxTrans::identity()
    }
    fn bbox(&self) -> PyBbox {
        PyBbox(self.polygon.bounding_box())
    }
    fn area(&self) -> i128 {
        klayout_polygon_area(&self.polygon)
    }
}

/// Flat recursive-shape iterator over a Region's polygons.
#[pyclass(
    name = "RecursiveShapeIterator",
    module = "gdsfactory._gdsf.kernel",
    from_py_object
)]
#[derive(Clone)]
pub struct PyRecursiveShapeIterator {
    polygons: Vec<ModelPolygon>,
    index: usize,
}

impl PyRecursiveShapeIterator {
    fn new(polygons: Vec<ModelPolygon>) -> Self {
        Self { polygons, index: 0 }
    }
    fn current_shape(&self) -> PyShape {
        let polygon = self.polygons.get(self.index).cloned().unwrap_or_default();
        PyShape { polygon }
    }
}

#[pymethods]
impl PyRecursiveShapeIterator {
    fn at_end(&self) -> bool {
        self.index >= self.polygons.len()
    }
    fn shape(&self) -> PyShape {
        self.current_shape()
    }
    fn trans(&self) -> PyCplxTrans {
        PyCplxTrans::identity()
    }
    fn next(&mut self) -> Self {
        if self.index < self.polygons.len() {
            self.index += 1;
        }
        self.clone()
    }
    fn reset(&mut self) {
        self.index = 0;
    }
    fn dup(&self) -> Self {
        self.clone()
    }
    fn each(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.index = self.polygons.len();
        let items: Vec<PyShape> = self
            .polygons
            .iter()
            .cloned()
            .map(|polygon| PyShape { polygon })
            .collect();
        let list = PyList::new(py, items)?;
        Ok(list.call_method0("__iter__")?.unbind())
    }
    fn __iter__(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items: Vec<PyShape> = slf
            .polygons
            .iter()
            .cloned()
            .map(|polygon| PyShape { polygon })
            .collect();
        let list = PyList::new(py, items)?;
        Ok(list.call_method0("__iter__")?.unbind())
    }
}

/// Property-relation constraint (property maps are not modelled yet, so the
/// DRC and Boolean checks ignore this setting).
#[pyclass(
    name = "PropertyConstraint",
    module = "gdsfactory._gdsf.kernel",
    eq,
    eq_int,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyPropertyConstraint {
    IgnoreProperties,
    IgnorePropertiesDrop,
    NoPropertyConstraint,
    SamePropertiesConstraint,
    SamePropertiesConstraintDrop,
    DifferentPropertiesConstraint,
    DifferentPropertiesConstraintDrop,
}

fn gds_record(kind: u8, data_type: u8, data: &[u8]) -> Vec<u8> {
    let length = (4 + data.len()) as u16;
    let mut out = Vec::with_capacity(length as usize);
    out.extend_from_slice(&length.to_be_bytes());
    out.push(kind);
    out.push(data_type);
    out.extend_from_slice(data);
    out
}

fn gds_string(kind: u8, text: &str) -> Vec<u8> {
    let mut data = text.as_bytes().to_vec();
    if data.len() % 2 == 1 {
        data.push(0);
    }
    gds_record(kind, 0x06, &data)
}

fn gds_int2(kind: u8, value: i16) -> Vec<u8> {
    gds_record(kind, 0x02, &value.to_be_bytes())
}

fn gds_real8(value: f64) -> [u8; 8] {
    if value == 0.0 {
        return [0; 8];
    }
    let negative = value < 0.0;
    let mut v = value.abs();
    let mut exponent = 64_i32;
    while v >= 1.0 {
        v /= 16.0;
        exponent += 1;
    }
    while v < 1.0 / 16.0 {
        v *= 16.0;
        exponent -= 1;
    }
    let mut mantissa = (v * (1_u64 << 56) as f64).round() as u64;
    if mantissa >= (1_u64 << 56) {
        mantissa >>= 4;
        exponent += 1;
    }
    let mut out = [0_u8; 8];
    out[0] = ((if negative { 0x80 } else { 0 }) | (exponent as u8 & 0x7f)) as u8;
    for i in 0..7 {
        out[i + 1] = ((mantissa >> (8 * (6 - i))) & 0xff) as u8;
    }
    out
}

fn region_gds(region: &ModelRegion) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(gds_record(0x00, 0x02, &600_i16.to_be_bytes()));
    out.extend(gds_record(0x01, 0x02, &[0_u8; 24]));
    out.extend(gds_string(0x02, "LIB"));
    let mut units = Vec::with_capacity(16);
    units.extend_from_slice(&gds_real8(0.001));
    units.extend_from_slice(&gds_real8(1e-9));
    out.extend(gds_record(0x03, 0x05, &units));
    out.extend(gds_record(0x05, 0x02, &[0_u8; 24]));
    out.extend(gds_string(0x06, "REGION"));
    let polygons = if region
        .each_merged()
        .iter()
        .any(|polygon| !polygon.holes.is_empty())
    {
        region.decompose_convex_to_region().each().to_vec()
    } else {
        region.each_merged().to_vec()
    };
    for polygon in polygons {
        out.extend(gds_record(0x08, 0x00, &[]));
        out.extend(gds_int2(0x0d, 0));
        out.extend(gds_int2(0x0e, 0));
        let mut xy = Vec::new();
        let mut points: Vec<Vec2> = polygon.outer.points().to_vec();
        if let Some(first) = points.first().copied() {
            points.push(first);
        }
        for point in points {
            xy.extend_from_slice(&(point.x as i32).to_be_bytes());
            xy.extend_from_slice(&(point.y as i32).to_be_bytes());
        }
        out.extend(gds_record(0x10, 0x03, &xy));
        out.extend(gds_record(0x11, 0x00, &[]));
    }
    out.extend(gds_record(0x07, 0x00, &[]));
    out.extend(gds_record(0x04, 0x00, &[]));
    out
}

/// A 2x2 integer matrix transformation.
#[pyclass(
    name = "IMatrix2d",
    module = "gdsfactory._gdsf.kernel",
    eq,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyMatrix2d {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
}

#[pymethods]
impl PyMatrix2d {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        match args.len() {
            0 => Ok(Self {
                a: 1.0,
                b: 0.0,
                c: 0.0,
                d: 1.0,
            }),
            4 => Ok(Self {
                a: args.get_item(0)?.extract::<f64>()?,
                b: args.get_item(1)?.extract::<f64>()?,
                c: args.get_item(2)?.extract::<f64>()?,
                d: args.get_item(3)?.extract::<f64>()?,
            }),
            _ => Err(PyValueError::new_err(
                "IMatrix2d requires () or (m11, m12, m21, m22)",
            )),
        }
    }
    #[getter]
    fn m11(&self) -> f64 {
        self.a
    }
    #[getter]
    fn m12(&self) -> f64 {
        self.b
    }
    #[getter]
    fn m21(&self) -> f64 {
        self.c
    }
    #[getter]
    fn m22(&self) -> f64 {
        self.d
    }
    fn m(&self, row: usize, column: usize) -> f64 {
        match (row, column) {
            (0, 0) => self.a,
            (0, 1) => self.b,
            (1, 0) => self.c,
            (1, 1) => self.d,
            _ => 0.0,
        }
    }
    fn trans(&self, value: (f64, f64)) -> (f64, f64) {
        (
            self.a * value.0 + self.b * value.1,
            self.c * value.0 + self.d * value.1,
        )
    }
    fn dup(&self) -> Self {
        *self
    }
    fn assign(&mut self, other: &PyMatrix2d) {
        *self = *other;
    }
    fn to_s(&self) -> String {
        format!("({},{}) ({},{})", self.a, self.b, self.c, self.d)
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

/// A 3x3 homogeneous integer matrix transformation.
#[pyclass(
    name = "IMatrix3d",
    module = "gdsfactory._gdsf.kernel",
    eq,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PyMatrix3d {
    m: [f64; 9],
}

#[pymethods]
impl PyMatrix3d {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let mut m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        match args.len() {
            0 => {}
            4 => {
                m = [
                    args.get_item(0)?.extract::<f64>()?,
                    args.get_item(1)?.extract::<f64>()?,
                    0.0,
                    args.get_item(2)?.extract::<f64>()?,
                    args.get_item(3)?.extract::<f64>()?,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                ];
            }
            6 => {
                m = [
                    args.get_item(0)?.extract::<f64>()?,
                    args.get_item(1)?.extract::<f64>()?,
                    args.get_item(4)?.extract::<f64>()?,
                    args.get_item(2)?.extract::<f64>()?,
                    args.get_item(3)?.extract::<f64>()?,
                    args.get_item(5)?.extract::<f64>()?,
                    0.0,
                    0.0,
                    1.0,
                ];
            }
            9 => {
                for i in 0..9 {
                    m[i] = args.get_item(i)?.extract::<f64>()?;
                }
            }
            _ => {
                return Err(PyValueError::new_err(
                    "IMatrix3d requires 0, 4, 6 or 9 coefficients",
                ))
            }
        }
        Ok(Self { m })
    }
    fn m(&self, row: usize, column: usize) -> f64 {
        if row < 3 && column < 3 {
            self.m[row * 3 + column]
        } else {
            0.0
        }
    }
    #[getter]
    fn m11(&self) -> f64 {
        self.m[0]
    }
    #[getter]
    fn m12(&self) -> f64 {
        self.m[1]
    }
    #[getter]
    fn m21(&self) -> f64 {
        self.m[3]
    }
    #[getter]
    fn m22(&self) -> f64 {
        self.m[4]
    }
    fn trans(&self, value: (f64, f64)) -> PyResult<(f64, f64)> {
        let x = self.m[0] * value.0 + self.m[1] * value.1 + self.m[2];
        let y = self.m[3] * value.0 + self.m[4] * value.1 + self.m[5];
        let w = self.m[6] * value.0 + self.m[7] * value.1 + self.m[8];
        if w == 0.0 {
            return Err(PyValueError::new_err("singular perspective matrix"));
        }
        Ok((x / w, y / w))
    }
    fn dup(&self) -> Self {
        *self
    }
    fn to_s(&self) -> String {
        format!(
            "({},{},{}) ({},{},{}) ({},{},{})",
            self.m[0],
            self.m[1],
            self.m[2],
            self.m[3],
            self.m[4],
            self.m[5],
            self.m[6],
            self.m[7],
            self.m[8]
        )
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

/// A directed segment between two integer points.
#[pyclass(name = "Edge", module = "gdsfactory._gdsf.kernel", eq, from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PyEdge(pub ModelEdge);

#[pymethods]
impl PyEdge {
    #[new]
    #[pyo3(signature = (*args))]
    fn new(args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        match args.len() {
            2 => {
                let p1 = args.get_item(0)?.extract::<(Scalar, Scalar)>()?;
                let p2 = args.get_item(1)?.extract::<(Scalar, Scalar)>()?;
                Ok(Self(ModelEdge::new(point(p1), point(p2))))
            }
            4 => {
                let x1 = to_scalar(args.get_item(0)?.extract::<i128>()?)?;
                let y1 = to_scalar(args.get_item(1)?.extract::<i128>()?)?;
                let x2 = to_scalar(args.get_item(2)?.extract::<i128>()?)?;
                let y2 = to_scalar(args.get_item(3)?.extract::<i128>()?)?;
                Ok(Self(ModelEdge::new(Vec2::new(x1, y1), Vec2::new(x2, y2))))
            }
            _ => Err(PyValueError::new_err(
                "Edge requires (p1, p2) or (x1, y1, x2, y2)",
            )),
        }
    }

    #[getter]
    fn x1(&self) -> Scalar {
        self.0.start.x
    }
    #[getter]
    fn y1(&self) -> Scalar {
        self.0.start.y
    }
    #[getter]
    fn x2(&self) -> Scalar {
        self.0.end.x
    }
    #[getter]
    fn y2(&self) -> Scalar {
        self.0.end.y
    }
    #[getter]
    fn p1(&self) -> (Scalar, Scalar) {
        (self.0.start.x, self.0.start.y)
    }
    #[getter]
    fn p2(&self) -> (Scalar, Scalar) {
        (self.0.end.x, self.0.end.y)
    }
    fn length(&self) -> i128 {
        klayout_integer(self.0.length())
    }
    fn bbox(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }
    fn is_degenerate(&self) -> bool {
        self.0.start == self.0.end
    }
    fn swapped(&self) -> Self {
        Self(self.0.reversed())
    }
    /// Returns a translated copy, raising `ValueError` if either endpoint would
    /// overflow or leave the kernel's arithmetic contract.
    fn moved(&self, dx: i128, dy: i128) -> PyResult<Self> {
        let dx = to_scalar(dx)?;
        let dy = to_scalar(dy)?;
        self.0
            .moved(dx, dy)
            .map(Self)
            .ok_or_else(|| PyValueError::new_err("translated edge coordinate is out of range"))
    }
    /// Whether the two closed segments share at least one point.
    fn intersects(&self, other: &PyEdge) -> bool {
        self.0.intersects(other.0)
    }
    /// The collinear positive-length overlap, or `None` when there is none.
    fn overlap(&self, other: &PyEdge) -> Option<Self> {
        self.0.overlap(other.0).map(Self)
    }
    /// The intersection point, or `None` if the edges are disjoint.
    fn intersection_point(&self, other: &PyEdge) -> Option<(Scalar, Scalar)> {
        self.0.intersection_point(other.0).map(vertex)
    }
    fn to_s(&self) -> String {
        format!(
            "({},{};{},{})",
            self.0.start.x, self.0.start.y, self.0.end.x, self.0.end.y
        )
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

fn edge_iter(py: Python<'_>, edges: Vec<PyEdge>) -> PyResult<Py<PyAny>> {
    let list = PyList::new(py, edges)?;
    Ok(list.call_method0("__iter__")?.unbind())
}

/// A collection of directed edges.
#[pyclass(name = "Edges", module = "gdsfactory._gdsf.kernel", from_py_object)]
#[derive(Clone, Debug, Default)]
pub struct PyEdges(pub ModelEdges);

#[pymethods]
impl PyEdges {
    #[new]
    #[pyo3(signature = (edges = Vec::new()))]
    fn new(edges: Vec<PyEdge>) -> Self {
        Self(ModelEdges::new(
            edges.into_iter().map(|edge| edge.0).collect(),
        ))
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
    fn count(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn edges(&self) -> Vec<PyEdge> {
        self.0.iter().copied().map(PyEdge).collect()
    }
    fn each(&self) -> Vec<PyEdge> {
        self.edges()
    }
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        edge_iter(slf.py(), slf.edges())
    }
    fn bbox(&self) -> PyBbox {
        PyBbox(self.0.bbox())
    }
    fn length(&self) -> i128 {
        klayout_integer(self.0.length())
    }
    fn to_s(&self) -> String {
        self.edges()
            .iter()
            .map(PyEdge::to_s)
            .collect::<Vec<_>>()
            .join(";")
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
    fn moved(&self, dx: Scalar, dy: Scalar) -> Self {
        Self(self.0.moved_by(dx, dy))
    }
}

/// A pair of edges marking one check result.
#[pyclass(
    name = "EdgePair",
    module = "gdsfactory._gdsf.kernel",
    eq,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyEdgePair(pub ModelEdgePair);

#[pymethods]
impl PyEdgePair {
    #[new]
    fn new(first: &PyEdge, second: &PyEdge) -> Self {
        Self(ModelEdgePair::new(first.0, second.0))
    }
    #[getter]
    fn first(&self) -> PyEdge {
        PyEdge(self.0.first)
    }
    #[getter]
    fn second(&self) -> PyEdge {
        PyEdge(self.0.second)
    }
    fn bbox(&self) -> PyBbox {
        PyBbox(
            self.0
                .first
                .bounding_box()
                .union(self.0.second.bounding_box()),
        )
    }
    fn distance(&self) -> i128 {
        klayout_integer(edge_pair_min_distance(self.0.first, self.0.second))
    }
    fn symmetric(&self) -> Self {
        Self(ModelEdgePair::new(self.0.second, self.0.first))
    }
    fn swapped(&self) -> Self {
        self.symmetric()
    }
    fn to_s(&self) -> String {
        format!(
            "{}/{}",
            PyEdge(self.0.first).to_s(),
            PyEdge(self.0.second).to_s()
        )
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

/// A collection of DRC edge pairs.
#[pyclass(name = "EdgePairs", module = "gdsfactory._gdsf.kernel", from_py_object)]
#[derive(Clone, Debug, Default)]
pub struct PyEdgePairs(pub ModelEdgePairs);

#[pymethods]
impl PyEdgePairs {
    #[new]
    #[pyo3(signature = (pairs = Vec::new()))]
    fn new(pairs: Vec<PyEdgePair>) -> Self {
        Self(ModelEdgePairs::new(
            pairs.into_iter().map(|p| p.0).collect(),
        ))
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
    fn count(&self) -> usize {
        self.0.len()
    }
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    fn each(&self) -> Vec<PyEdgePair> {
        self.0.iter().copied().map(PyEdgePair).collect()
    }
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let list = PyList::new(py, slf.each())?;
        Ok(list.call_method0("__iter__")?.unbind())
    }
    fn first_edges(&self) -> PyEdges {
        PyEdges(self.0.first_edges())
    }
    fn second_edges(&self) -> PyEdges {
        PyEdges(self.0.second_edges())
    }
    fn bbox(&self) -> PyBbox {
        PyBbox(self.0.bbox())
    }
    fn moved(&self, dx: Scalar, dy: Scalar) -> Self {
        Self(self.0.moved_by(dx, dy))
    }
    fn to_s(&self) -> String {
        self.0
            .iter()
            .map(|pair| PyEdgePair(*pair).to_s())
            .collect::<Vec<_>>()
            .join(";")
    }
    fn __repr__(&self) -> String {
        self.to_s()
    }
}

/// KLayout's Python geometry API returns unsigned integer area/perimeter/
/// length/distance values rounded to nearest integer (ties to even).
fn klayout_integer(value: f64) -> i128 {
    value.round_ties_even() as i128
}

fn klayout_polygon_area(polygon: &ModelPolygon) -> i128 {
    // KLayout floors the outer and each hole contour independently before
    // subtracting hole areas.
    let outer = (polygon.outer.signed_area2().unsigned_abs() / 2) as i128;
    let holes: i128 = polygon
        .holes
        .iter()
        .map(|hole| (hole.signed_area2().unsigned_abs() / 2) as i128)
        .sum();
    outer - holes
}

fn klayout_polygon_perimeter(polygon: &ModelPolygon) -> i128 {
    // KLayout rounds the outer and each hole perimeter independently before
    // summing.
    let outer = klayout_integer(polygon.outer.perimeter());
    let holes: i128 = polygon
        .holes
        .iter()
        .map(|hole| klayout_integer(hole.perimeter()))
        .sum();
    outer + holes
}

fn klayout_effective_polygons(region: &ModelRegion) -> &[ModelPolygon] {
    if region.merged_semantics() {
        region.each_merged()
    } else {
        region.each()
    }
}

fn klayout_region_area(region: &ModelRegion) -> i128 {
    klayout_effective_polygons(region)
        .iter()
        .map(klayout_polygon_area)
        .sum()
}

fn klayout_region_perimeter(region: &ModelRegion) -> i128 {
    klayout_effective_polygons(region)
        .iter()
        .map(klayout_polygon_perimeter)
        .sum()
}

fn point_segment_distance(point: [f64; 2], start: [f64; 2], end: [f64; 2]) -> f64 {
    let dx = end[0] - start[0];
    let dy = end[1] - start[1];
    let length_squared = dx * dx + dy * dy;
    if length_squared == 0.0 {
        return (point[0] - start[0]).hypot(point[1] - start[1]);
    }
    let t = (((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared)
        .clamp(0.0, 1.0);
    let px = start[0] + t * dx;
    let py = start[1] + t * dy;
    (point[0] - px).hypot(point[1] - py)
}

fn edge_pair_min_distance(first: ModelEdge, second: ModelEdge) -> f64 {
    if !matches!(
        first.segments_relation(second),
        ModelSegmentRelation::Disjoint
    ) {
        return 0.0;
    }
    let a0 = [first.start.x as f64, first.start.y as f64];
    let a1 = [first.end.x as f64, first.end.y as f64];
    let b0 = [second.start.x as f64, second.start.y as f64];
    let b1 = [second.end.x as f64, second.end.y as f64];
    point_segment_distance(a0, b0, b1)
        .min(point_segment_distance(a1, b0, b1))
        .min(point_segment_distance(b0, a0, a1))
        .min(point_segment_distance(b1, a0, a1))
}

fn check_options(
    whole_edges: bool,
    metrics: Option<PyMetrics>,
    ignore_angle: Option<f64>,
    min_projection: Option<f64>,
    max_projection: Option<f64>,
    shielded: bool,
    negative: bool,
    zero_distance_mode: Option<PyZeroDistanceMode>,
    opposite_filter: Option<PyOppositeFilter>,
    rect_filter: Option<PyRectFilter>,
) -> ModelCheckOptions {
    let mut options = ModelCheckOptions::default();
    options.whole_edges = whole_edges;
    if let Some(metrics) = metrics {
        options.metrics = metrics.into();
    }
    options.ignore_angle = ignore_angle.or(Some(90.0));
    if let Some(min_projection) = min_projection {
        options.min_projection = min_projection;
    }
    if let Some(max_projection) = max_projection {
        options.max_projection = max_projection;
    }
    options.shielded = shielded;
    options.negative = negative;
    if let Some(mode) = zero_distance_mode {
        options.zero_distance_mode = mode.into();
    }
    if let Some(filter) = opposite_filter {
        options.opposite_filter = filter.into();
    }
    if let Some(filter) = rect_filter {
        options.rect_filter = filter.into();
    }
    options
}

fn to_scalar(value: i128) -> PyResult<Scalar> {
    Scalar::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("value {value} is out of range for Scalar")))
}

fn to_opt_scalar(value: Option<i128>) -> PyResult<Option<Scalar>> {
    value.map(to_scalar).transpose()
}

fn to_usize(value: i128) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("value {value} is not a valid count")))
}

fn to_opt_usize(value: Option<i128>) -> PyResult<Option<usize>> {
    value.map(to_usize).transpose()
}

enum IntFilter {
    Exact(i128, bool),
    Range(Option<i128>, Option<i128>, bool),
}

fn parse_int_filter(args: &Bound<'_, PyTuple>) -> PyResult<IntFilter> {
    match args.len() {
        1 => Ok(IntFilter::Exact(args.get_item(0)?.extract()?, false)),
        2 => Ok(IntFilter::Exact(
            args.get_item(0)?.extract()?,
            args.get_item(1)?.is_truthy()?,
        )),
        n if n >= 3 => Ok(IntFilter::Range(
            optional_i128(&args.get_item(0)?)?,
            optional_i128(&args.get_item(1)?)?,
            args.get_item(2)?.is_truthy()?,
        )),
        _ => Err(PyValueError::new_err(
            "expected (value[, inverse]) or (min, max, inverse)",
        )),
    }
}

fn optional_i128(value: &Bound<'_, PyAny>) -> PyResult<Option<i128>> {
    if value.is_none() {
        Ok(None)
    } else {
        Ok(Some(value.extract::<i128>()?))
    }
}

enum SplitIntFilter {
    Exact(i128),
    Range(Option<i128>, Option<i128>),
}

fn parse_split_int_filter(args: &Bound<'_, PyTuple>) -> PyResult<SplitIntFilter> {
    match args.len() {
        1 => Ok(SplitIntFilter::Exact(args.get_item(0)?.extract()?)),
        2 => Ok(SplitIntFilter::Range(
            optional_i128(&args.get_item(0)?)?,
            optional_i128(&args.get_item(1)?)?,
        )),
        _ => Err(PyValueError::new_err("expected (value) or (min, max)")),
    }
}

enum FloatFilter {
    Exact(f64, bool),
    Range(Option<f64>, Option<f64>, bool, bool, bool),
}

fn optional_f64(value: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if value.is_none() {
        Ok(None)
    } else {
        Ok(Some(value.extract::<f64>()?))
    }
}

fn parse_float_filter(args: &Bound<'_, PyTuple>) -> PyResult<FloatFilter> {
    match args.len() {
        1 => Ok(FloatFilter::Exact(args.get_item(0)?.extract()?, false)),
        2 => Ok(FloatFilter::Exact(
            args.get_item(0)?.extract()?,
            args.get_item(1)?.is_truthy()?,
        )),
        n if n >= 3 => {
            let min = optional_f64(&args.get_item(0)?)?;
            let max = optional_f64(&args.get_item(1)?)?;
            let inverse = args.get_item(2)?.is_truthy()?;
            let min_included = if n >= 4 {
                args.get_item(3)?.is_truthy()?
            } else {
                true
            };
            let max_included = if n >= 5 {
                args.get_item(4)?.is_truthy()?
            } else {
                true
            };
            Ok(FloatFilter::Range(
                min,
                max,
                inverse,
                min_included,
                max_included,
            ))
        }
        _ => Err(PyValueError::new_err(
            "expected (ratio[, inverse]) or (min, max, inverse[, min_included, max_included])",
        )),
    }
}

enum SplitFloatFilter {
    Exact(f64),
    Range(Option<f64>, Option<f64>, bool, bool),
}

fn parse_split_float_filter(args: &Bound<'_, PyTuple>) -> PyResult<SplitFloatFilter> {
    match args.len() {
        1 => Ok(SplitFloatFilter::Exact(args.get_item(0)?.extract()?)),
        n if n >= 2 => {
            let min = optional_f64(&args.get_item(0)?)?;
            let max = optional_f64(&args.get_item(1)?)?;
            let min_included = if n >= 3 {
                args.get_item(2)?.is_truthy()?
            } else {
                true
            };
            let max_included = if n >= 4 {
                args.get_item(3)?.is_truthy()?
            } else {
                true
            };
            Ok(SplitFloatFilter::Range(
                min,
                max,
                min_included,
                max_included,
            ))
        }
        _ => Err(PyValueError::new_err(
            "expected (ratio) or (min, max[, min_included, max_included])",
        )),
    }
}

fn int_filter(
    region: &ModelRegion,
    filter: IntFilter,
    exact: impl Fn(&ModelRegion, i128) -> (ModelRegion, ModelRegion),
    range: impl Fn(&ModelRegion, Option<i128>, Option<i128>) -> (ModelRegion, ModelRegion),
) -> PyRegion {
    let (yes, no) = match filter {
        IntFilter::Exact(value, _) => exact(region, value),
        IntFilter::Range(min, max, _) => range(region, min, max),
    };
    let inverse = match filter {
        IntFilter::Exact(_, inverse) | IntFilter::Range(_, _, inverse) => inverse,
    };
    PyRegion(if inverse { no } else { yes })
}

fn split_int_filter(
    region: &ModelRegion,
    filter: SplitIntFilter,
    exact: impl Fn(&ModelRegion, i128) -> (ModelRegion, ModelRegion),
    range: impl Fn(&ModelRegion, Option<i128>, Option<i128>) -> (ModelRegion, ModelRegion),
) -> (PyRegion, PyRegion) {
    let (yes, no) = match filter {
        SplitIntFilter::Exact(value) => exact(region, value),
        SplitIntFilter::Range(min, max) => range(region, min, max),
    };
    (PyRegion(yes), PyRegion(no))
}

fn float_filter(
    region: &ModelRegion,
    filter: FloatFilter,
    exact: impl Fn(&ModelRegion, f64) -> (ModelRegion, ModelRegion),
    range: impl Fn(&ModelRegion, Option<f64>, Option<f64>, bool, bool) -> (ModelRegion, ModelRegion),
) -> PyRegion {
    let inverse;
    let (yes, no) = match filter {
        FloatFilter::Exact(value, inv) => {
            inverse = inv;
            exact(region, value)
        }
        FloatFilter::Range(min, max, inv, min_included, max_included) => {
            inverse = inv;
            range(region, min, max, min_included, max_included)
        }
    };
    PyRegion(if inverse { no } else { yes })
}

fn split_float_filter(
    region: &ModelRegion,
    filter: SplitFloatFilter,
    exact: impl Fn(&ModelRegion, f64) -> (ModelRegion, ModelRegion),
    range: impl Fn(&ModelRegion, Option<f64>, Option<f64>, bool, bool) -> (ModelRegion, ModelRegion),
) -> (PyRegion, PyRegion) {
    let (yes, no) = match filter {
        SplitFloatFilter::Exact(value) => exact(region, value),
        SplitFloatFilter::Range(min, max, min_included, max_included) => {
            range(region, min, max, min_included, max_included)
        }
    };
    (PyRegion(yes), PyRegion(no))
}

fn parse_bbox(value: &Bound<'_, PyAny>) -> PyResult<BatchBbox> {
    if let Ok(bbox) = value.extract::<PyRef<'_, PyBbox>>() {
        return Ok(BatchBbox(bbox.0));
    }
    let numbers: Vec<i128> = value.extract::<Vec<i128>>()?;
    match numbers.as_slice() {
        [x0, y0, x1, y1] => Ok(BatchBbox(ModelBbox {
            min: Vec2::new(to_scalar(*x0)?, to_scalar(*y0)?),
            max: Vec2::new(to_scalar(*x1)?, to_scalar(*y1)?),
        })),
        _ => Err(PyValueError::new_err(
            "rectangle must be a Bbox or (x0, y0, x1, y1)",
        )),
    }
}

struct BatchBbox(ModelBbox);

/// A planar region: raw polygons plus the merged view selected by
/// `merged_semantics`, mirroring the KLayout `Region` surface.
#[pyclass(name = "Region", module = "gdsfactory._gdsf.kernel", from_py_object)]
#[derive(Clone, Debug, Default)]
pub struct PyRegion(pub ModelRegion);

fn region_pair(py: Python<'_>, first: PyRegion, second: PyRegion) -> PyResult<Py<PyAny>> {
    let list = PyList::new(py, [first, second])?;
    Ok(list.unbind().into_any())
}

impl PartialEq for PyRegion {
    fn eq(&self, other: &Self) -> bool {
        self.0.components() == other.0.components()
    }
}

impl Eq for PyRegion {}

fn region_from_object(value: &Bound<'_, PyAny>) -> PyResult<PyRegion> {
    if let Ok(polygon) = value.extract::<PyRef<'_, PyPolygon>>() {
        return Ok(PyRegion(ModelRegion::from_raw(vec![polygon.0.clone()])));
    }
    if let Ok(contour) = value.extract::<PyRef<'_, PyContour>>() {
        return Ok(PyRegion(ModelRegion::from_raw(vec![ModelPolygon::from(
            contour.0.clone(),
        )])));
    }
    if let Ok(bbox) = value.extract::<PyRef<'_, PyBbox>>() {
        return Ok(PyRegion(ModelRegion::from_raw(
            bbox_rectangle(bbox.0).into_iter().collect(),
        )));
    }
    if let Ok(region) = value.extract::<PyRef<'_, PyRegion>>() {
        return Ok(PyRegion(region.0.clone()));
    }
    let polygons = value.extract::<Vec<PyPolygon>>()?;
    Ok(PyRegion(ModelRegion::from_raw(
        polygons.into_iter().map(|polygon| polygon.0).collect(),
    )))
}

#[pymethods]
impl PyRegion {
    /// Builds a region from a Polygon, Contour, Bbox, Region or polygon
    /// sequence, stored unmerged as KLayout does.
    #[new]
    #[pyo3(signature = (*args, **kwargs))]
    fn new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        if args.len() > 1 {
            return Err(PyTypeError::new_err(
                "Region() takes at most 1 positional argument",
            ));
        }
        if let Some(kwargs) = kwargs {
            for (key, _) in kwargs.iter() {
                let key: String = key.extract()?;
                if key != "polygons" {
                    return Err(PyTypeError::new_err(format!(
                        "Region() got an unexpected keyword argument '{key}'"
                    )));
                }
            }
            if let Some(value) = kwargs.get_item("polygons")? {
                if !args.is_empty() {
                    return Err(PyTypeError::new_err(
                        "Region() got multiple values for argument 'polygons'",
                    ));
                }
                return region_from_object(&value);
            }
        }
        if args.is_empty() {
            Ok(Self(ModelRegion::from_raw(Vec::new())))
        } else {
            let value = args.get_item(0)?;
            region_from_object(&value)
        }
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

    fn dup(&self) -> Self {
        self.clone()
    }

    /// Inserts a polygon, contour, box, region or point sequence.
    fn insert<'py>(
        mut slf: PyRefMut<'py, Self>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if let Ok(polygon) = value.extract::<PyRef<'_, PyPolygon>>() {
            slf.0.insert(polygon.0.clone());
            return Ok(slf);
        }
        if let Ok(contour) = value.extract::<PyRef<'_, PyContour>>() {
            slf.0.insert(ModelPolygon::from(contour.0.clone()));
            return Ok(slf);
        }
        if let Ok(bbox) = value.extract::<PyRef<'_, PyBbox>>() {
            if let Some(polygon) = bbox_rectangle(bbox.0) {
                slf.0.insert(polygon);
            }
            return Ok(slf);
        }
        if let Ok(region) = value.extract::<PyRef<'_, PyRegion>>() {
            slf.0.join_with(&region.0);
            return Ok(slf);
        }
        if let Ok(polygons) = value.extract::<Vec<PyPolygon>>() {
            for polygon in polygons {
                slf.0.insert(polygon.0);
            }
            return Ok(slf);
        }
        if let Ok(points) = value.extract::<Vec<(Scalar, Scalar)>>() {
            slf.0
                .insert(ModelPolygon::from(ModelContour::new(self::points(points))));
            return Ok(slf);
        }
        Err(PyValueError::new_err(
            "insert expects a Polygon, Contour, Bbox, Region, polygon list or point list",
        ))
    }

    /// Inserts all polygons of another region (raw join).
    fn insert_region(&mut self, other: &PyRegion) {
        self.0.join_with(&other.0);
    }

    fn clear<'py>(mut slf: PyRefMut<'py, Self>) -> PyRefMut<'py, Self> {
        slf.0.clear();
        slf
    }

    /// The raw polygons (`each()` in KLayout).
    fn each(&self) -> Vec<PyPolygon> {
        self.0.each().iter().cloned().map(PyPolygon).collect()
    }

    /// The effective polygons (`each_merged()` in KLayout).
    fn each_merged(&self) -> Vec<PyPolygon> {
        self.0
            .each_merged()
            .iter()
            .cloned()
            .map(PyPolygon)
            .collect()
    }

    /// The merged polygon components.
    fn components(&self) -> Vec<PyPolygon> {
        self.0.components().iter().cloned().map(PyPolygon).collect()
    }

    fn __len__(&self) -> usize {
        self.0.len()
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let items: Vec<PyPolygon> = slf.0.each().iter().cloned().map(PyPolygon).collect();
        let list = PyList::new(py, items)?;
        Ok(list.call_method0("__iter__")?.unbind())
    }

    fn count(&self) -> usize {
        self.0.count()
    }

    fn __repr__(&self) -> String {
        self.to_s()
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }

    #[pyo3(signature = (memo=None))]
    fn __deepcopy__(&self, memo: Option<&Bound<'_, PyAny>>) -> Self {
        let _ = memo;
        self.clone()
    }

    fn __eq__(&self, other: &PyRegion) -> bool {
        self.0.components() == other.0.components()
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn is_merged(&self) -> bool {
        self.0.is_merged()
    }

    #[getter]
    fn merged_semantics(&self) -> bool {
        self.0.merged_semantics()
    }

    #[setter]
    fn set_merged_semantics(&mut self, enabled: bool) {
        self.0.set_merged_semantics(enabled);
    }

    /// Merges the region in place; optional `min_wc` selects wraps covered by
    /// at least that many polygons.
    #[pyo3(signature = (*args))]
    fn merge<'py>(
        mut slf: PyRefMut<'py, Self>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let options = parse_merge_args(args)?;
        if let Some(min_coherence) = options.min_coherence {
            slf.0.merge_with_options(min_coherence, options.min_wc);
        } else if options.min_wc <= 1 {
            slf.0.merge();
        } else {
            let result = slf.0.merged_with(options.min_wc);
            slf.0 = result;
        }
        Ok(slf)
    }

    /// Returns a merged copy; optional `min_wc` selects overlap wraps.
    #[pyo3(signature = (*args))]
    fn merged(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let options = parse_merge_args(args)?;
        if let Some(min_coherence) = options.min_coherence {
            Ok(Self(
                self.0.merged_with_options(min_coherence, options.min_wc),
            ))
        } else if options.min_wc <= 1 {
            Ok(Self(self.0.merged()))
        } else {
            Ok(Self(self.0.merged_with(options.min_wc)))
        }
    }

    /// Twice the signed area.
    fn signed_area2(&self) -> i128 {
        self.0.signed_area2()
    }

    /// The integer area, optionally restricted to a rectangle.
    #[pyo3(signature = (*args))]
    fn area(&self, args: &Bound<'_, PyTuple>) -> PyResult<i128> {
        match args.len() {
            0 => Ok(klayout_region_area(&self.0)),
            1 => {
                let rect = parse_bbox(&args.get_item(0)?)?;
                Ok(self.0.area_in(rect.0).floor() as i128)
            }
            _ => Err(PyValueError::new_err("area() takes zero or one rectangle")),
        }
    }

    /// The integer boundary length, optionally restricted to a rectangle.
    #[pyo3(signature = (*args))]
    fn perimeter(&self, args: &Bound<'_, PyTuple>) -> PyResult<i128> {
        match args.len() {
            0 => Ok(klayout_region_perimeter(&self.0)),
            1 => {
                let rect = parse_bbox(&args.get_item(0)?)?;
                Ok(klayout_integer(self.0.perimeter_in(rect.0)))
            }
            _ => Err(PyValueError::new_err(
                "perimeter() takes zero or one rectangle",
            )),
        }
    }

    /// The smallest box containing every component.
    fn bounding_box(&self) -> PyBbox {
        PyBbox(self.0.bounding_box())
    }

    fn bbox(&self) -> PyBbox {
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

    /// A region of each effective polygon's bounding box, optionally enlarged.
    #[pyo3(signature = (*args))]
    fn extents(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        match args.len() {
            0 => Ok(Self(self.0.extents())),
            1 => {
                let d = to_scalar(args.get_item(0)?.extract::<i128>()?)?;
                Ok(Self(self.0.extents_by(d, d)))
            }
            2 => Ok(Self(self.0.extents_by(
                to_scalar(args.get_item(0)?.extract::<i128>()?)?,
                to_scalar(args.get_item(1)?.extract::<i128>()?)?,
            ))),
            _ => Err(PyValueError::new_err(
                "extents() takes zero, one or two integers",
            )),
        }
    }

    /// The holes of the region as filled polygons.
    fn holes(&self) -> Self {
        Self(self.0.holes())
    }

    /// The hulls of the region with holes removed.
    fn hulls(&self) -> Self {
        Self(self.0.hulls())
    }

    fn rectangles(&self) -> Self {
        Self(self.0.rectangles())
    }
    fn non_rectangles(&self) -> Self {
        Self(self.0.non_rectangles())
    }
    fn rectilinear(&self) -> Self {
        Self(self.0.rectilinear())
    }
    fn non_rectilinear(&self) -> Self {
        Self(self.0.non_rectilinear())
    }
    fn squares(&self) -> Self {
        Self(self.0.squares())
    }
    fn non_squares(&self) -> Self {
        Self(self.0.non_squares())
    }
    fn split_rectangles(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (a, b) = self.0.split_rectangles();
        region_pair(py, Self(a), Self(b))
    }
    fn split_rectilinear(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (a, b) = self.0.split_rectilinear();
        region_pair(py, Self(a), Self(b))
    }
    fn split_squares(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (a, b) = self.0.split_squares();
        region_pair(py, Self(a), Self(b))
    }

    /// `split_with_area`: exact or `(min, max)`.
    #[pyo3(signature = (*args))]
    fn split_with_area(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_area(v),
            |r, min, max| r.split_with_area_range(min, max),
        );
        region_pair(py, yes, no)
    }

    /// Filter polygons by area.
    #[pyo3(signature = (*args))]
    fn with_area(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(int_filter(
            &self.0,
            parse_int_filter(args)?,
            |r, v| r.split_with_area(v),
            |r, min, max| r.split_with_area_range(min, max),
        ))
    }

    #[pyo3(signature = (*args))]
    fn split_with_perimeter(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_perimeter(v),
            |r, min, max| r.split_with_perimeter_range(min, max),
        );
        region_pair(py, yes, no)
    }

    #[pyo3(signature = (*args))]
    fn with_perimeter(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(int_filter(
            &self.0,
            parse_int_filter(args)?,
            |r, v| r.split_with_perimeter(v),
            |r, min, max| r.split_with_perimeter_range(min, max),
        ))
    }

    #[pyo3(signature = (*args))]
    fn split_with_bbox_width(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_width(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_width_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_bbox_width(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let filter = parse_int_filter(args)?;
        check_filter_bounds(&filter)?;
        Ok(int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_width(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_width_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        ))
    }
    #[pyo3(signature = (*args))]
    fn split_with_bbox_height(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_height(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_height_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_bbox_height(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let filter = parse_int_filter(args)?;
        check_filter_bounds(&filter)?;
        Ok(int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_height(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_height_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        ))
    }
    #[pyo3(signature = (*args))]
    fn split_with_bbox_min(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_min(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_min_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_bbox_min(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let filter = parse_int_filter(args)?;
        check_filter_bounds(&filter)?;
        Ok(int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_min(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_min_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        ))
    }
    #[pyo3(signature = (*args))]
    fn split_with_bbox_max(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_max(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_max_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_bbox_max(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let filter = parse_int_filter(args)?;
        check_filter_bounds(&filter)?;
        Ok(int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_bbox_max(to_scalar(v).unwrap()),
            |r, min, max| {
                r.split_with_bbox_max_range(
                    to_opt_scalar(min).unwrap(),
                    to_opt_scalar(max).unwrap(),
                )
            },
        ))
    }
    #[pyo3(signature = (*args))]
    fn split_with_holes(&self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        let filter = parse_split_int_filter(args)?;
        let (yes, no) = split_int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_holes(to_usize(v).unwrap()),
            |r, min, max| {
                r.split_with_holes_range(to_opt_usize(min).unwrap(), to_opt_usize(max).unwrap())
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_holes(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let filter = parse_int_filter(args)?;
        check_filter_bounds(&filter)?;
        Ok(int_filter(
            &self.0,
            filter,
            |r, v| r.split_with_holes(to_usize(v).unwrap()),
            |r, min, max| {
                r.split_with_holes_range(to_opt_usize(min).unwrap(), to_opt_usize(max).unwrap())
            },
        ))
    }

    #[pyo3(signature = (*args))]
    fn split_with_area_ratio(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let (yes, no) = split_float_filter(
            &self.0,
            parse_split_float_filter(args)?,
            |r, v| r.split_with_area_ratio(v),
            |r, min, max, min_inc, max_inc| {
                r.split_with_area_ratio_range(min, max, min_inc, max_inc)
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_area_ratio(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(float_filter(
            &self.0,
            parse_float_filter(args)?,
            |r, v| r.split_with_area_ratio(v),
            |r, min, max, min_inc, max_inc| {
                r.split_with_area_ratio_range(min, max, min_inc, max_inc)
            },
        ))
    }
    #[pyo3(signature = (*args))]
    fn split_with_bbox_aspect_ratio(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let (yes, no) = split_float_filter(
            &self.0,
            parse_split_float_filter(args)?,
            |r, v| r.split_with_bbox_aspect_ratio(v),
            |r, min, max, min_inc, max_inc| {
                r.split_with_bbox_aspect_ratio_range(min, max, min_inc, max_inc)
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_bbox_aspect_ratio(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(float_filter(
            &self.0,
            parse_float_filter(args)?,
            |r, v| r.split_with_bbox_aspect_ratio(v),
            |r, min, max, min_inc, max_inc| {
                r.split_with_bbox_aspect_ratio_range(min, max, min_inc, max_inc)
            },
        ))
    }
    #[pyo3(signature = (*args))]
    fn split_with_relative_height(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<Py<PyAny>> {
        let (yes, no) = split_float_filter(
            &self.0,
            parse_split_float_filter(args)?,
            |r, v| r.split_with_relative_height(v),
            |r, min, max, min_inc, max_inc| {
                r.split_with_relative_height_range(min, max, min_inc, max_inc)
            },
        );
        region_pair(py, yes, no)
    }
    #[pyo3(signature = (*args))]
    fn with_relative_height(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        Ok(float_filter(
            &self.0,
            parse_float_filter(args)?,
            |r, v| r.split_with_relative_height(v),
            |r, min, max, min_inc, max_inc| {
                r.split_with_relative_height_range(min, max, min_inc, max_inc)
            },
        ))
    }

    fn inside(&self, other: &PyRegion) -> Self {
        Self(self.0.inside(&other.0))
    }
    fn not_inside(&self, other: &PyRegion) -> Self {
        Self(self.0.not_inside(&other.0))
    }
    fn outside(&self, other: &PyRegion) -> Self {
        Self(self.0.outside(&other.0))
    }
    fn not_outside(&self, other: &PyRegion) -> Self {
        Self(self.0.not_outside(&other.0))
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn overlapping(&self, other: &PyRegion, min_count: usize, max_count: Option<usize>) -> Self {
        Self(
            self.0
                .overlapping_range(&other.0, min_count, max_count.unwrap_or(usize::MAX)),
        )
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn not_overlapping(
        &self,
        other: &PyRegion,
        min_count: usize,
        max_count: Option<usize>,
    ) -> Self {
        Self(
            self.0
                .not_overlapping_range(&other.0, min_count, max_count.unwrap_or(usize::MAX)),
        )
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn overlapping_range(
        &self,
        other: &PyRegion,
        min_count: usize,
        max_count: Option<usize>,
    ) -> Self {
        Self(
            self.0
                .overlapping_range(&other.0, min_count, max_count.unwrap_or(usize::MAX)),
        )
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn interacting(
        &self,
        other: &Bound<'_, PyAny>,
        min_count: usize,
        max_count: Option<usize>,
    ) -> PyResult<Self> {
        let max = max_count.unwrap_or(usize::MAX);
        if let Ok(region) = other.extract::<PyRef<'_, PyRegion>>() {
            return Ok(Self(self.0.interacting_range(&region.0, min_count, max)));
        }
        if let Ok(edges) = other.extract::<PyRef<'_, PyEdges>>() {
            return Ok(Self(self.0.interacting_edges(&edges.0, min_count, max)));
        }
        Err(PyValueError::new_err(
            "interacting expects a Region or Edges",
        ))
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn not_interacting(
        &self,
        other: &Bound<'_, PyAny>,
        min_count: usize,
        max_count: Option<usize>,
    ) -> PyResult<Self> {
        let max = max_count.unwrap_or(usize::MAX);
        if let Ok(region) = other.extract::<PyRef<'_, PyRegion>>() {
            return Ok(Self(
                self.0.not_interacting_range(&region.0, min_count, max),
            ));
        }
        if let Ok(edges) = other.extract::<PyRef<'_, PyEdges>>() {
            return Ok(Self(self.0.not_interacting_edges(&edges.0, min_count, max)));
        }
        Err(PyValueError::new_err(
            "not_interacting expects a Region or Edges",
        ))
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn interacting_range(
        &self,
        other: &PyRegion,
        min_count: usize,
        max_count: Option<usize>,
    ) -> Self {
        Self(
            self.0
                .interacting_range(&other.0, min_count, max_count.unwrap_or(usize::MAX)),
        )
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn covering(&self, other: &PyRegion, min_count: usize, max_count: Option<usize>) -> Self {
        Self(
            self.0
                .covering(&other.0, min_count, max_count.unwrap_or(usize::MAX)),
        )
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn not_covering(&self, other: &PyRegion, min_count: usize, max_count: Option<usize>) -> Self {
        Self(
            self.0
                .not_covering(&other.0, min_count, max_count.unwrap_or(usize::MAX)),
        )
    }
    fn members_of(&self, other: &PyRegion) -> Self {
        Self(self.0.members_of(&other.0))
    }
    fn not_members_of(&self, other: &PyRegion) -> Self {
        Self(self.0.not_members_of(&other.0))
    }
    fn in_(&self, other: &PyRegion) -> Self {
        Self(self.0.in_(&other.0))
    }
    fn not_in(&self, other: &PyRegion) -> Self {
        Self(self.0.not_in(&other.0))
    }
    fn in_and_out(&self, py: Python<'_>, other: &PyRegion) -> PyResult<Py<PyAny>> {
        let (a, b) = self.0.in_and_out(&other.0);
        region_pair(py, Self(a), Self(b))
    }
    fn split_inside(&self, py: Python<'_>, other: &PyRegion) -> PyResult<Py<PyAny>> {
        let (a, b) = self.0.split_inside(&other.0);
        region_pair(py, Self(a), Self(b))
    }
    fn split_outside(&self, py: Python<'_>, other: &PyRegion) -> PyResult<Py<PyAny>> {
        let (a, b) = self.0.split_outside(&other.0);
        region_pair(py, Self(a), Self(b))
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn split_overlapping(
        &self,
        py: Python<'_>,
        other: &PyRegion,
        min_count: usize,
        max_count: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b) = self
            .0
            .split_overlapping(&other.0, min_count, max_count.unwrap_or(usize::MAX));
        region_pair(py, Self(a), Self(b))
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn split_interacting(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        min_count: usize,
        max_count: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let max = max_count.unwrap_or(usize::MAX);
        if let Ok(region) = other.extract::<PyRef<'_, PyRegion>>() {
            let (a, b) = self.0.split_interacting(&region.0, min_count, max);
            return region_pair(py, Self(a), Self(b));
        }
        if let Ok(edges) = other.extract::<PyRef<'_, PyEdges>>() {
            let (a, b) = self.0.split_interacting_edges(&edges.0, min_count, max);
            return region_pair(py, Self(a), Self(b));
        }
        Err(PyValueError::new_err(
            "split_interacting expects a Region or Edges",
        ))
    }
    #[pyo3(signature = (other, min_count=1, max_count=None))]
    fn split_covering(
        &self,
        py: Python<'_>,
        other: &PyRegion,
        min_count: usize,
        max_count: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let (a, b) = self
            .0
            .split_covering(&other.0, min_count, max_count.unwrap_or(usize::MAX));
        region_pair(py, Self(a), Self(b))
    }
    fn pull_inside(&self, other: &PyRegion) -> Self {
        Self(self.0.pull_inside(&other.0))
    }
    fn pull_interacting(&self, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        if let Ok(region) = other.extract::<PyRef<'_, PyRegion>>() {
            return Ok(Py::new(other.py(), Self(self.0.pull_interacting(&region.0)))?.into_any());
        }
        if let Ok(edges) = other.extract::<PyRef<'_, PyEdges>>() {
            return Ok(
                Py::new(other.py(), PyEdges(self.0.pull_interacting_edges(&edges.0)))?.into_any(),
            );
        }
        Err(PyValueError::new_err(
            "pull_interacting expects a Region or Edges",
        ))
    }
    fn pull_overlapping(&self, other: &PyRegion) -> Self {
        Self(self.0.pull_overlapping(&other.0))
    }

    fn select_inside<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0.select_inside(&other.0);
        slf
    }
    fn select_not_inside<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_not_inside(&other.0);
        slf
    }
    fn select_outside<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0.select_outside(&other.0);
        slf
    }
    fn select_not_outside<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_not_outside(&other.0);
        slf
    }
    fn select_overlapping<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_overlapping(&other.0);
        slf
    }
    fn select_not_overlapping<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_not_overlapping(&other.0);
        slf
    }
    fn select_interacting<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_interacting(&other.0);
        slf
    }
    fn select_not_interacting<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_not_interacting(&other.0);
        slf
    }
    fn select_covering<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0.select_covering(&other.0);
        slf
    }
    fn select_not_covering<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
    ) -> PyRefMut<'py, Self> {
        slf.0.select_not_covering(&other.0);
        slf
    }

    #[allow(non_upper_case_globals)]
    #[classattr]
    const All: PyEdgeMode = PyEdgeMode::All;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const Convex: PyEdgeMode = PyEdgeMode::Convex;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const Concave: PyEdgeMode = PyEdgeMode::Concave;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const Step: PyEdgeMode = PyEdgeMode::Step;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const StepIn: PyEdgeMode = PyEdgeMode::StepIn;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const StepOut: PyEdgeMode = PyEdgeMode::StepOut;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NotConvex: PyEdgeMode = PyEdgeMode::NotConvex;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NotConcave: PyEdgeMode = PyEdgeMode::NotConcave;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NotStep: PyEdgeMode = PyEdgeMode::NotStep;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NotStepIn: PyEdgeMode = PyEdgeMode::NotStepIn;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NotStepOut: PyEdgeMode = PyEdgeMode::NotStepOut;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const Euclidian: PyMetrics = PyMetrics::Euclidian;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const Square: PyMetrics = PyMetrics::Square;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const Projection: PyMetrics = PyMetrics::Projection;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const IncludeZeroDistanceWhenTouching: PyZeroDistanceMode =
        PyZeroDistanceMode::IncludeZeroDistanceWhenTouching;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const AlwaysIncludeZeroDistance: PyZeroDistanceMode =
        PyZeroDistanceMode::IncludeZeroDistanceWhenTouching;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const IncludeZeroDistanceWhenOverlapping: PyZeroDistanceMode =
        PyZeroDistanceMode::IncludeZeroDistanceWhenOverlapping;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const IncludeZeroDistanceWhenCollinearAndTouching: PyZeroDistanceMode =
        PyZeroDistanceMode::IncludeZeroDistanceWhenCollinearAndTouching;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NeverIncludeZeroDistance: PyZeroDistanceMode =
        PyZeroDistanceMode::NeverIncludeZeroDistance;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NoOppositeFilter: PyOppositeFilter = PyOppositeFilter::NoOppositeFilter;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const OnlyOpposite: PyOppositeFilter = PyOppositeFilter::OnlyOpposite;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NotOpposite: PyOppositeFilter = PyOppositeFilter::NotOpposite;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const OppositeFilter: PyOppositeFilter = PyOppositeFilter::NoOppositeFilter;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NoRectFilter: PyRectFilter = PyRectFilter::NoRectFilter;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const OneSideAllowed: PyRectFilter = PyRectFilter::OneSideAllowed;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const TwoConnectedSidesAllowed: PyRectFilter = PyRectFilter::TwoConnectedSidesAllowed;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const TwoOppositeSidesAllowed: PyRectFilter = PyRectFilter::TwoOppositeSidesAllowed;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const TwoSidesAllowed: PyRectFilter = PyRectFilter::TwoSidesAllowed;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const ThreeSidesAllowed: PyRectFilter = PyRectFilter::ThreeSidesAllowed;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const FourSidesAllowed: PyRectFilter = PyRectFilter::FourSidesAllowed;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const RectFilter: PyRectFilter = PyRectFilter::NoRectFilter;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const IgnoreProperties: PyPropertyConstraint = PyPropertyConstraint::IgnoreProperties;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const IgnorePropertiesDrop: PyPropertyConstraint = PyPropertyConstraint::IgnorePropertiesDrop;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const NoPropertyConstraint: PyPropertyConstraint = PyPropertyConstraint::NoPropertyConstraint;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const SamePropertiesConstraint: PyPropertyConstraint =
        PyPropertyConstraint::SamePropertiesConstraint;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const SamePropertiesConstraintDrop: PyPropertyConstraint =
        PyPropertyConstraint::SamePropertiesConstraintDrop;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const DifferentPropertiesConstraint: PyPropertyConstraint =
        PyPropertyConstraint::DifferentPropertiesConstraint;
    #[allow(non_upper_case_globals)]
    #[classattr]
    const DifferentPropertiesConstraintDrop: PyPropertyConstraint =
        PyPropertyConstraint::DifferentPropertiesConstraintDrop;

    /// Moves the region in place and returns it.
    #[pyo3(name = "move", signature = (*args))]
    fn move_<'py>(
        mut slf: PyRefMut<'py, Self>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let (dx, dy) = parse_translation_args(args)?;
        slf.0.move_by(dx, dy);
        Ok(slf)
    }

    /// Returns a translated copy.
    #[pyo3(signature = (*args))]
    fn moved(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let (dx, dy) = parse_translation_args(args)?;
        Ok(Self(self.0.moved_by(dx, dy)))
    }

    /// Snaps to the grid in place and returns the region.
    fn snap<'py>(
        mut slf: PyRefMut<'py, Self>,
        gx: Scalar,
        gy: Scalar,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if gx < 0 || gy < 0 {
            return Err(PyValueError::new_err(
                "Grid snap requires a positive grid value",
            ));
        }
        slf.0.snap_grid(gx, gy);
        Ok(slf)
    }

    /// Returns a snapped copy.
    fn snapped(&self, gx: Scalar, gy: Scalar) -> PyResult<Self> {
        if gx < 0 || gy < 0 {
            return Err(PyValueError::new_err(
                "Grid snap requires a positive grid value",
            ));
        }
        Ok(Self(self.0.snapped_to_grid(gx, gy)))
    }

    /// Applies isotropic or anisotropic sizing in place. With no arguments,
    /// returns the deprecated polygon count like KLayout's `size()`.
    #[pyo3(signature = (*args))]
    fn size<'py>(mut slf: PyRefMut<'py, Self>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        if args.is_empty() {
            let py = slf.py();
            let count = slf.0.len();
            return Ok(count.into_pyobject(py)?.into_any().unbind());
        }
        let (dx, dy, mode) = parse_size_args(args)?;
        slf.0.size_xy(dx, dy, mode);
        let py = slf.py();
        Ok(slf.into_pyobject(py)?.into_any().unbind())
    }

    /// Returns an isotropically or anisotropically sized copy.
    #[pyo3(signature = (*args))]
    fn sized(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let (dx, dy, mode) = parse_size_args(args)?;
        Ok(Self(self.0.sized_xy(dx, dy, mode)))
    }

    /// Incremental sizing that stays inside another region.
    #[pyo3(name = "size_inside", signature = (*args))]
    fn size_inside<'py>(
        mut slf: PyRefMut<'py, Self>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let inside = args.get_item(0)?.extract::<PyRef<'_, PyRegion>>()?;
        let (dx, dy, steps, mode) = parse_inside_args(args, 1)?;
        let result = slf
            .0
            .sized_inside(&inside.0, dx, dy, steps, mode)
            .map_err(PyValueError::new_err)?;
        slf.0 = result;
        Ok(slf)
    }

    /// Returns an incrementally inside-sized copy.
    #[pyo3(name = "sized_inside", signature = (*args))]
    fn sized_inside_py(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let inside = args.get_item(0)?.extract::<PyRef<'_, PyRegion>>()?;
        let (dx, dy, steps, mode) = parse_inside_args(args, 1)?;
        self.0
            .sized_inside(&inside.0, dx, dy, steps, mode)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    /// Incremental sizing that stays outside another region.
    #[pyo3(name = "size_outside", signature = (*args))]
    fn size_outside<'py>(
        mut slf: PyRefMut<'py, Self>,
        args: &Bound<'_, PyTuple>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let outside = args.get_item(0)?.extract::<PyRef<'_, PyRegion>>()?;
        let (dx, dy, steps, mode) = parse_inside_args(args, 1)?;
        let result = slf
            .0
            .sized_outside(&outside.0, dx, dy, steps, mode)
            .map_err(PyValueError::new_err)?;
        slf.0 = result;
        Ok(slf)
    }

    /// Returns an incrementally outside-sized copy.
    #[pyo3(name = "sized_outside", signature = (*args))]
    fn sized_outside_py(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let outside = args.get_item(0)?.extract::<PyRef<'_, PyRegion>>()?;
        let (dx, dy, steps, mode) = parse_inside_args(args, 1)?;
        self.0
            .sized_outside(&outside.0, dx, dy, steps, mode)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    /// Applies a Boolean operation to two regions.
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
    fn join(&self, other: &PyRegion) -> PyRegion {
        PyRegion(self.0.join(&other.0))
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

    fn __and__(&self, other: &PyRegion) -> Self {
        Self(self.0.intersection(&other.0))
    }
    fn __or__(&self, other: &PyRegion) -> Self {
        Self(self.0.union(&other.0))
    }
    fn __sub__(&self, other: &PyRegion) -> Self {
        Self(self.0.difference(&other.0))
    }
    fn __xor__(&self, other: &PyRegion) -> Self {
        Self(self.0.xor(&other.0))
    }
    fn __add__(&self, other: &PyRegion) -> Self {
        Self(self.0.join(&other.0))
    }
    fn __iand__(&mut self, other: &PyRegion) {
        self.0.and_with(&other.0);
    }
    fn __ior__(&mut self, other: &PyRegion) {
        self.0.or_with(&other.0);
    }
    fn __isub__(&mut self, other: &PyRegion) {
        self.0.not_with(&other.0);
    }
    fn __ixor__(&mut self, other: &PyRegion) {
        self.0.xor_with(&other.0);
    }
    fn __iadd__(&mut self, other: &PyRegion) {
        self.0.join_with(&other.0);
    }

    /// The region's edges, optionally filtered by edge mode.
    #[pyo3(signature = (mode = None))]
    fn edges(&self, mode: Option<PyEdgeMode>) -> PyEdges {
        PyEdges(self.0.edges(mode.unwrap_or(PyEdgeMode::All).into()))
    }

    /// Reports vertices not on the `(gx, gy)` grid.
    fn grid_check(&self, gx: Scalar, gy: Scalar) -> PyEdgePairs {
        PyEdgePairs(self.0.grid_check(gx, gy))
    }

    #[pyo3(signature = (d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, negative=false, property_constraint=None, zero_distance_mode=None, opposite_filter=None, rect_filter=None))]
    fn width_check(
        &self,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.width_check(
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn space_check(
        &self,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.space_check(
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn isolated_check(
        &self,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.isolated_check(
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, negative=false, property_constraint=None, zero_distance_mode=None, opposite_filter=None, rect_filter=None))]
    fn notch_check(
        &self,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.notch_check(
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (other, d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn separation_check(
        &self,
        other: &PyRegion,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.separation_check(
            &other.0,
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (other, d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn inside_check(
        &self,
        other: &PyRegion,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.inside_check(
            &other.0,
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (other, d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn enclosed_check(
        &self,
        other: &PyRegion,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.enclosed_check(
            &other.0,
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (other, d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn enclosing_check(
        &self,
        other: &PyRegion,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.enclosing_check(
            &other.0,
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    #[pyo3(signature = (other, d, whole_edges=false, metrics=None, ignore_angle=None, min_projection=None, max_projection=None, shielded=true, opposite_filter=None, rect_filter=None, negative=false, property_constraint=None, zero_distance_mode=None))]
    fn overlap_check(
        &self,
        other: &PyRegion,
        d: u64,
        whole_edges: bool,
        metrics: Option<PyMetrics>,
        ignore_angle: Option<f64>,
        min_projection: Option<f64>,
        max_projection: Option<f64>,
        shielded: bool,
        opposite_filter: Option<PyOppositeFilter>,
        rect_filter: Option<PyRectFilter>,
        negative: bool,
        property_constraint: Option<&Bound<'_, PyAny>>,
        zero_distance_mode: Option<PyZeroDistanceMode>,
    ) -> PyEdgePairs {
        let _ = property_constraint;
        PyEdgePairs(self.0.overlap_check(
            &other.0,
            d,
            check_options(
                whole_edges,
                metrics,
                ignore_angle,
                min_projection,
                max_projection,
                shielded,
                negative,
                zero_distance_mode,
                opposite_filter,
                rect_filter,
            ),
        ))
    }

    /// Returns a transformed copy; `transform` accepts Trans or ICplxTrans.
    fn transformed(&self, transform: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(trans) = transform.extract::<PyRef<'_, PyTrans>>() {
            Ok(Self(self.0.transform_trans(
                trans.mirror,
                trans.rot,
                trans.dx,
                trans.dy,
            )))
        } else if let Ok(trans) = transform.extract::<PyRef<'_, PyCplxTrans>>() {
            Ok(Self(self.0.transformed_cplx(
                trans.mag,
                trans.angle,
                trans.mirror,
                trans.dx,
                trans.dy,
            )))
        } else if let Ok(matrix) = transform.extract::<PyRef<'_, PyMatrix2d>>() {
            Ok(Self(self.0.transformed_matrix2(
                matrix.a, matrix.b, matrix.c, matrix.d,
            )))
        } else if let Ok(matrix) = transform.extract::<PyRef<'_, PyMatrix3d>>() {
            Ok(Self(self.0.transformed_matrix3(matrix.m)))
        } else {
            Err(PyValueError::new_err(
                "transform must be a Trans, ICplxTrans, IMatrix2d or IMatrix3d",
            ))
        }
    }

    /// Applies a transform in place; accepts Trans or ICplxTrans.
    fn transform<'py>(
        mut slf: PyRefMut<'py, Self>,
        transform: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if let Ok(trans) = transform.extract::<PyRef<'_, PyTrans>>() {
            slf.0 = slf
                .0
                .transform_trans(trans.mirror, trans.rot, trans.dx, trans.dy);
        } else if let Ok(trans) = transform.extract::<PyRef<'_, PyCplxTrans>>() {
            slf.0 =
                slf.0
                    .transformed_cplx(trans.mag, trans.angle, trans.mirror, trans.dx, trans.dy);
        } else if let Ok(matrix) = transform.extract::<PyRef<'_, PyMatrix2d>>() {
            slf.0 = slf
                .0
                .transformed_matrix2(matrix.a, matrix.b, matrix.c, matrix.d);
        } else if let Ok(matrix) = transform.extract::<PyRef<'_, PyMatrix3d>>() {
            slf.0 = slf.0.transformed_matrix3(matrix.m);
        } else {
            return Err(PyValueError::new_err(
                "transform must be a Trans, ICplxTrans, IMatrix2d or IMatrix3d",
            ));
        }
        Ok(slf)
    }

    /// Scales by rational factors and snaps to the given grids.
    fn scaled_and_snapped(
        &self,
        gx: Scalar,
        mx: Scalar,
        dx: Scalar,
        gy: Scalar,
        my: Scalar,
        dy: Scalar,
    ) -> PyResult<Self> {
        self.0
            .scaled_and_snapped(gx, mx, dx, gy, my, dy)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    /// Scales and snaps in place.
    fn scale_and_snap<'py>(
        mut slf: PyRefMut<'py, Self>,
        gx: Scalar,
        mx: Scalar,
        dx: Scalar,
        gy: Scalar,
        my: Scalar,
        dy: Scalar,
    ) -> PyResult<PyRefMut<'py, Self>> {
        slf.0 = slf
            .0
            .scaled_and_snapped(gx, mx, dx, gy, my, dy)
            .map_err(PyValueError::new_err)?;
        Ok(slf)
    }

    /// Whether the region is a single box.
    fn is_box(&self) -> bool {
        self.0.is_box()
    }

    /// Swaps the contents of two regions.
    fn swap<'py>(mut slf: PyRefMut<'py, Self>, other: &mut PyRegion) -> PyRefMut<'py, Self> {
        slf.0.swap(&mut other.0);
        slf
    }

    /// Rounds inner and outer corners in place.
    fn round_corners<'py>(
        mut slf: PyRefMut<'py, Self>,
        r_inner: f64,
        r_outer: f64,
        n: u32,
    ) -> PyRefMut<'py, Self> {
        slf.0.round_corners(r_inner, r_outer, n);
        slf
    }

    /// Returns a corner-rounded copy.
    fn rounded_corners(&self, r_inner: f64, r_outer: f64, n: u32) -> Self {
        Self(self.0.rounded_corners(r_inner, r_outer, n))
    }

    /// A `ny x nx` area-coverage map, row 0 at the bottom.
    ///
    /// `rasterize(origin, pixel_size, nx, ny)` or
    /// `rasterize(origin, pixel_distance, pixel_size, nx, ny)`.
    #[pyo3(signature = (*args))]
    fn rasterize(&self, args: &Bound<'_, PyTuple>) -> PyResult<Vec<Vec<f64>>> {
        match args.len() {
            4 => {
                let origin = parse_scalar_vector(args.get_item(0)?.as_any())?;
                let size = parse_float_pair(args.get_item(1)?.as_any())?;
                let nx = args.get_item(2)?.extract::<usize>()?;
                let ny = args.get_item(3)?.extract::<usize>()?;
                Ok(self.0.rasterize(point(origin), size, nx, ny))
            }
            5 => {
                let origin = parse_scalar_vector(args.get_item(0)?.as_any())?;
                let distance = parse_float_pair(args.get_item(1)?.as_any())?;
                let size = parse_float_pair(args.get_item(2)?.as_any())?;
                let nx = args.get_item(3)?.extract::<usize>()?;
                let ny = args.get_item(4)?.extract::<usize>()?;
                Ok(self
                    .0
                    .rasterize_with_distance(point(origin), distance, size, nx, ny))
            }
            _ => Err(PyValueError::new_err(
                "rasterize expects (origin, pixel_size, nx, ny) or (origin, pixel_distance, pixel_size, nx, ny)",
            )),
        }
    }

    /// Boxes around corners matching a signed angle range.
    #[pyo3(signature = (angle_min=-180.0, angle_max=180.0, dim=1, include_min_angle=true, include_max_angle=true, inverse=false, absolute=false))]
    fn corners(
        &self,
        angle_min: f64,
        angle_max: f64,
        dim: Scalar,
        include_min_angle: bool,
        include_max_angle: bool,
        inverse: bool,
        absolute: bool,
    ) -> Self {
        Self(self.0.corners(
            angle_min,
            angle_max,
            dim,
            include_min_angle,
            include_max_angle,
            inverse,
            absolute,
        ))
    }

    #[pyo3(signature = (angle_start=-180.0, angle_end=180.0, include_min_angle=true, include_max_angle=true, inverse=false, absolute=false))]
    fn corners_dots(
        &self,
        angle_start: f64,
        angle_end: f64,
        include_min_angle: bool,
        include_max_angle: bool,
        inverse: bool,
        absolute: bool,
    ) -> PyEdges {
        PyEdges(self.0.corners_dots(
            angle_start,
            angle_end,
            include_min_angle,
            include_max_angle,
            inverse,
            absolute,
        ))
    }

    #[pyo3(signature = (angle_start=-180.0, angle_end=180.0, include_min_angle=true, include_max_angle=true, inverse=false, absolute=false))]
    fn corners_edge_pairs(
        &self,
        angle_start: f64,
        angle_end: f64,
        include_min_angle: bool,
        include_max_angle: bool,
        inverse: bool,
        absolute: bool,
    ) -> PyEdgePairs {
        PyEdgePairs(self.0.corners_edge_pairs(
            angle_start,
            angle_end,
            include_min_angle,
            include_max_angle,
            inverse,
            absolute,
        ))
    }

    /// Edge pairs at corners with the given interior angle or range.
    #[pyo3(signature = (*args))]
    fn with_angle(&self, args: &Bound<'_, PyTuple>) -> PyResult<PyEdgePairs> {
        match args.len() {
            1 => {
                let angle = args.get_item(0)?.extract::<f64>()?;
                Ok(PyEdgePairs(self.0.with_angle(angle, false)))
            }
            2 => {
                let angle = args.get_item(0)?.extract::<f64>()?;
                let inverse = args.get_item(1)?.is_truthy()?;
                Ok(PyEdgePairs(self.0.with_angle(angle, inverse)))
            }
            n if n >= 3 => {
                let min = args.get_item(0)?.extract::<f64>()?;
                let max = args.get_item(1)?.extract::<f64>()?;
                let inverse = args.get_item(2)?.is_truthy()?;
                Ok(PyEdgePairs(self.0.with_angle_range(min, max, inverse)))
            }
            _ => Err(PyValueError::new_err(
                "with_angle expects (angle, inverse) or (min, max, inverse)",
            )),
        }
    }

    /// Minkowski sum with an Edge, Polygon, Bbox or point trace.
    fn minkowski_sum(&self, operand: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(edge) = operand.extract::<PyRef<'_, PyEdge>>() {
            return Ok(Self(self.0.minkowski_edge(edge.0)));
        }
        if let Ok(polygon) = operand.extract::<PyRef<'_, PyPolygon>>() {
            return Ok(Self(self.0.minkowski_polygon(&polygon.0)));
        }
        if let Ok(bbox) = operand.extract::<PyRef<'_, PyBbox>>() {
            return Ok(Self(self.0.minkowski_box(bbox.0)));
        }
        if let Ok(points) = operand.extract::<Vec<(Scalar, Scalar)>>() {
            let points: Vec<Vec2> = points.into_iter().map(point).collect();
            return Ok(Self(self.0.minkowski_trace(&points)));
        }
        Err(PyValueError::new_err(
            "minkowski_sum expects an Edge, Polygon, Bbox or sequence of points",
        ))
    }

    /// Simplifies polygons in place with deviation tolerance `d`.
    #[pyo3(signature = (d, keep_hv=false))]
    fn smooth<'py>(mut slf: PyRefMut<'py, Self>, d: f64, keep_hv: bool) -> PyRefMut<'py, Self> {
        slf.0.smooth(d, keep_hv);
        slf
    }

    /// Returns a smoothed copy.
    #[pyo3(signature = (d, keep_hv=false))]
    fn smoothed(&self, d: f64, keep_hv: bool) -> Self {
        Self(self.0.smoothed(d, keep_hv))
    }

    /// Convex decomposition of the region.
    fn decompose_convex_to_region(&self) -> Self {
        Self(self.0.decompose_convex_to_region())
    }

    /// Convex decomposition (Region form).
    fn decompose_convex(&self) -> Self {
        Self(self.0.decompose_convex_to_region())
    }

    /// Horizontal trapezoid decomposition of the region.
    fn decompose_trapezoids_to_region(&self) -> Self {
        Self(self.0.decompose_trapezoids_to_region())
    }

    /// Horizontal trapezoid decomposition (Region form).
    fn decompose_trapezoids(&self) -> Self {
        Self(self.0.decompose_trapezoids_to_region())
    }

    /// Constrained Delaunay triangulation.
    #[pyo3(signature = (*args))]
    fn delaunay(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        match args.len() {
            0 => Ok(Self(self.0.delaunay())),
            1 | 2 => {
                let max_area = args.get_item(0)?.extract::<f64>()?;
                let min_b = if args.len() == 2 {
                    args.get_item(1)?.extract::<f64>()?
                } else {
                    1.0
                };
                Ok(Self(self.0.delaunay_refined(max_area, min_b)))
            }
            _ => Err(PyValueError::new_err(
                "delaunay expects () or (max_area[, min_b])",
            )),
        }
    }

    /// Breaks polygons into smaller pieces in place.
    #[pyo3(signature = (max_vertex_count, max_area_ratio=0.0))]
    fn break_polygons<'py>(
        mut slf: PyRefMut<'py, Self>,
        max_vertex_count: usize,
        max_area_ratio: f64,
    ) -> PyRefMut<'py, Self> {
        slf.0.break_polygons(max_vertex_count, max_area_ratio);
        slf
    }

    /// KLayout's Python alias for `break_polygons`.
    #[pyo3(name = "break_", signature = (max_vertex_count, max_area_ratio=0.0))]
    fn break_alias<'py>(
        mut slf: PyRefMut<'py, Self>,
        max_vertex_count: usize,
        max_area_ratio: f64,
    ) -> PyRefMut<'py, Self> {
        slf.0.break_polygons(max_vertex_count, max_area_ratio);
        slf
    }

    /// Returns the non-simple (strange) parts of raw polygons.
    fn strange_polygon_check(&self) -> Self {
        Self(self.0.strange_polygon_check())
    }

    /// Forbidden-region hull for a space DRC check.
    #[pyo3(signature = (metrics, space, n_circle=64))]
    fn drc_hull(&self, metrics: PyMetrics, space: Scalar, n_circle: u32) -> Self {
        Self(self.0.drc_hull(metrics.into(), space, n_circle))
    }

    #[getter]
    fn min_coherence(&self) -> bool {
        self.0.min_coherence()
    }
    #[setter]
    fn set_min_coherence(&mut self, enabled: bool) {
        self.0.set_min_coherence(enabled);
    }
    #[getter]
    fn strict_handling(&self) -> bool {
        self.0.strict_handling()
    }
    #[setter]
    fn set_strict_handling(&mut self, enabled: bool) {
        self.0.set_strict_handling(enabled);
    }
    #[getter]
    fn join_properties_on_merge(&self) -> bool {
        self.0.join_properties_on_merge()
    }
    #[setter]
    fn set_join_properties_on_merge(&mut self, enabled: bool) {
        self.0.set_join_properties_on_merge(enabled);
    }
    #[getter]
    fn base_verbosity(&self) -> i32 {
        self.0.base_verbosity()
    }
    #[setter]
    fn set_base_verbosity(&mut self, verbosity: i32) {
        self.0.set_base_verbosity(verbosity);
    }
    fn is_deep(&self) -> bool {
        self.0.is_deep()
    }
    fn hier_count(&self) -> usize {
        self.0.hier_count()
    }
    fn has_valid_polygons(&self) -> bool {
        self.0.has_valid_polygons()
    }
    fn flatten<'py>(mut slf: PyRefMut<'py, Self>) -> PyRefMut<'py, Self> {
        slf.0.flatten();
        slf
    }
    fn enable_progress<'py>(slf: PyRef<'py, Self>, label: &str) -> PyRef<'py, Self> {
        slf.0.enable_progress(label);
        slf
    }
    fn disable_progress<'py>(slf: PyRef<'py, Self>) -> PyRef<'py, Self> {
        slf.0.disable_progress();
        slf
    }
    fn enable_properties<'py>(slf: PyRef<'py, Self>) -> PyRef<'py, Self> {
        slf
    }
    fn remove_properties<'py>(slf: PyRef<'py, Self>) -> PyRef<'py, Self> {
        slf
    }
    fn filter_properties<'py>(slf: PyRef<'py, Self>, _keys: Vec<String>) -> PyRef<'py, Self> {
        slf
    }
    fn map_properties<'py>(
        slf: PyRef<'py, Self>,
        _keys: Bound<'_, PyAny>,
    ) -> PyResult<PyRef<'py, Self>> {
        Ok(slf)
    }
    fn data_id(&self) -> usize {
        self as *const Self as usize
    }

    #[pyo3(signature = (other, property_constraint=None))]
    fn and_with<'py>(
        mut slf: PyRefMut<'py, Self>,
        other: &PyRegion,
        property_constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyRefMut<'py, Self> {
        let _ = property_constraint;
        slf.0.and_with(&other.0);
        slf
    }
    fn or_with<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0.or_with(&other.0);
        slf
    }
    #[pyo3(signature = (other, property_constraint=None))]
    fn not_with(
        &mut self,
        other: &PyRegion,
        property_constraint: Option<&Bound<'_, PyAny>>,
    ) -> Self {
        let _ = property_constraint;
        self.0.not_with(&other.0);
        Self(self.0.clone())
    }
    fn xor_with<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0.xor_with(&other.0);
        slf
    }
    fn join_with<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0.join_with(&other.0);
        slf
    }
    #[pyo3(signature = (other, property_constraint=None))]
    fn and_(&self, other: &PyRegion, property_constraint: Option<&Bound<'_, PyAny>>) -> Self {
        let _ = property_constraint;
        Self(self.0.intersection(&other.0))
    }
    fn or_(&self, other: &PyRegion) -> Self {
        Self(self.0.union(&other.0))
    }
    #[pyo3(signature = (other, property_constraint=None))]
    fn not_(&self, other: &PyRegion, property_constraint: Option<&Bound<'_, PyAny>>) -> Self {
        let _ = property_constraint;
        Self(self.0.difference(&other.0))
    }
    fn xor_(&self, other: &PyRegion) -> Self {
        Self(self.0.xor(&other.0))
    }
    #[pyo3(signature = (other, property_constraint=None))]
    fn andnot(
        &self,
        py: Python<'_>,
        other: &PyRegion,
        property_constraint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let _ = property_constraint;
        region_pair(
            py,
            Self(self.0.intersection(&other.0)),
            Self(self.0.difference(&other.0)),
        )
    }
    fn assign<'py>(mut slf: PyRefMut<'py, Self>, other: &PyRegion) -> PyRefMut<'py, Self> {
        slf.0 = other.0.clone();
        slf
    }
    fn create(&self) {}
    fn destroy(&self) {}
    fn destroyed(&self) -> bool {
        false
    }
    fn is_const_object(&self) -> bool {
        false
    }
    fn __getitem__(&self, index: isize) -> PyResult<Option<PyPolygon>> {
        let count = self.0.count() as isize;
        let index = if index < 0 { index + count } else { index };
        if index < 0 || index >= count {
            return Ok(None);
        }
        Ok(Some(PyPolygon(self.0.each()[index as usize].clone())))
    }
    #[staticmethod]
    #[pyo3(name = "new")]
    fn python_new(polygons: Vec<PyPolygon>) -> Self {
        Self(ModelRegion::from_raw(self::polygons(polygons)))
    }
    #[pyo3(name = "minkowsky_sum")]
    fn minkowsky_sum(&self, operand: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.minkowski_sum(operand)
    }
    fn transformed_icplx(&self, transform: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.transformed(transform)
    }
    fn transform_icplx<'py>(
        mut slf: PyRefMut<'py, Self>,
        transform: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        if let Ok(trans) = transform.extract::<PyRef<'_, PyCplxTrans>>() {
            slf.0 =
                slf.0
                    .transformed_cplx(trans.mag, trans.angle, trans.mirror, trans.dx, trans.dy);
            Ok(slf)
        } else {
            Err(PyValueError::new_err(
                "transform_icplx expects an ICplxTrans",
            ))
        }
    }

    #[pyo3(signature = (*args))]
    fn extent_refs(&self, args: &Bound<'_, PyTuple>) -> PyResult<Self> {
        let _ = args;
        Ok(Self(ModelRegion::empty()))
    }

    #[pyo3(signature = (*args))]
    fn extent_refs_edges(&self, args: &Bound<'_, PyTuple>) -> PyResult<PyEdges> {
        let _ = args;
        Ok(PyEdges(ModelEdges::default()))
    }

    fn texts(&self) -> Self {
        Self(ModelRegion::empty())
    }
    fn texts_dots(&self) -> PyEdges {
        PyEdges(ModelEdges::default())
    }

    fn filtered(&self, predicate: &Bound<'_, PyAny>) -> PyResult<Self> {
        let py = predicate.py();
        let mut selected = Vec::new();
        for polygon in self.0.each() {
            let object = Py::new(py, PyPolygon(polygon.clone()))?;
            if predicate.call1((object,))?.is_truthy()? {
                selected.push(polygon.clone());
            }
        }
        Ok(Self(ModelRegion::from_raw(selected)))
    }
    fn filter<'py>(
        mut slf: PyRefMut<'py, Self>,
        predicate: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let result = slf.filtered(predicate)?;
        slf.0 = result.0;
        Ok(slf)
    }
    fn split_filter(&self, py: Python<'_>, predicate: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let mut yes = Vec::new();
        let mut no = Vec::new();
        for polygon in self.0.each() {
            let object = Py::new(py, PyPolygon(polygon.clone()))?;
            if predicate.call1((object,))?.is_truthy()? {
                yes.push(polygon.clone());
            } else {
                no.push(polygon.clone());
            }
        }
        region_pair(
            py,
            Self(ModelRegion::from_raw(yes)),
            Self(ModelRegion::from_raw(no)),
        )
    }
    fn process<'py>(
        mut slf: PyRefMut<'py, Self>,
        processor: &Bound<'_, PyAny>,
    ) -> PyResult<PyRefMut<'py, Self>> {
        let py = processor.py();
        let mut polygons = Vec::new();
        for polygon in slf.0.each() {
            let object = Py::new(py, PyPolygon(polygon.clone()))?;
            let result = processor.call1((object,))?;
            if let Ok(new_polygon) = result.extract::<PyRef<'_, PyPolygon>>() {
                polygons.push(new_polygon.0.clone());
            } else if result.is_none() {
                continue;
            } else {
                return Err(PyValueError::new_err(
                    "processor must return a Polygon or None",
                ));
            }
        }
        slf.0 = ModelRegion::from_raw(polygons);
        Ok(slf)
    }
    fn processed(&self, processor: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = processor.py();
        let mut polygons = Vec::new();
        let mut edges = Vec::new();
        let mut pairs = Vec::new();
        let mut kind = 0;
        for polygon in self.0.each() {
            let object = Py::new(py, PyPolygon(polygon.clone()))?;
            let result = processor.call1((object,))?;
            if let Ok(new_polygon) = result.extract::<PyRef<'_, PyPolygon>>() {
                kind = kind.max(1);
                polygons.push(new_polygon.0.clone());
            } else if let Ok(edge) = result.extract::<PyRef<'_, PyEdge>>() {
                kind = kind.max(2);
                edges.push(edge.0);
            } else if let Ok(pair) = result.extract::<PyRef<'_, PyEdgePair>>() {
                kind = kind.max(3);
                pairs.push(pair.0);
            } else if result.is_none() {
                continue;
            } else {
                return Err(PyValueError::new_err(
                    "processor must return Polygon, Edge, EdgePair or None",
                ));
            }
        }
        match kind {
            2 => Ok(Py::new(py, PyEdges(ModelEdges::new(edges)))?.into_any()),
            3 => Ok(Py::new(py, PyEdgePairs(ModelEdgePairs::new(pairs)))?.into_any()),
            _ => Ok(Py::new(py, Self(ModelRegion::from_raw(polygons)))?.into_any()),
        }
    }

    /// Writes the merged polygons as a flat GDSII cell (layer 0/0).
    ///
    /// Holes are not represented yet in this debug writer (to improve).
    fn write(&self, filename: &str) -> PyResult<()> {
        let bytes = region_gds(&self.0);
        std::fs::write(filename, bytes).map_err(PyIOError::new_err)
    }

    /// Flat-region peel is a no-op copy (no child cells exist in the kernel).
    #[pyo3(signature = (complexity_factor = f64::INFINITY))]
    fn peel(&self, complexity_factor: f64) -> Self {
        let _ = complexity_factor;
        self.clone()
    }

    fn begin_shapes_rec(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let iterator = Py::new(py, PyRecursiveShapeIterator::new(self.0.each().to_vec()))?;
        let trans = Py::new(py, PyCplxTrans::identity())?;
        let result = PyList::empty(py);
        result.append(iterator)?;
        result.append(trans)?;
        Ok(result.unbind().into_any())
    }

    fn begin_merged_shapes_rec(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let iterator = Py::new(
            py,
            PyRecursiveShapeIterator::new(self.0.each_merged().to_vec()),
        )?;
        let trans = Py::new(py, PyCplxTrans::identity())?;
        let result = PyList::empty(py);
        result.append(iterator)?;
        result.append(trans)?;
        Ok(result.unbind().into_any())
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn complex_op(
        &self,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let _ = (args, kwargs);
        Err(PyNotImplementedError::new_err(
            "complex_op needs CompoundRegionOperationNode, which gdsf-kernel does not provide",
        ))
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn fill(&self, args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let _ = (args, kwargs);
        Err(PyNotImplementedError::new_err(
            "Region.fill needs a Layout/Cell, which gdsf-kernel does not provide",
        ))
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn fill_multi(
        &self,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let _ = (args, kwargs);
        Err(PyNotImplementedError::new_err(
            "Region.fill_multi needs a Layout/Cell, which gdsf-kernel does not provide",
        ))
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn insert_into(
        &self,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let _ = (args, kwargs);
        Err(PyNotImplementedError::new_err(
            "Region.insert_into needs a Layout/Cell, which gdsf-kernel does not provide",
        ))
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn nets(&self, args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let _ = (args, kwargs);
        Err(PyNotImplementedError::new_err(
            "Region.nets needs a LayoutToNetlist database, which gdsf-kernel does not provide",
        ))
    }

    /// A KLayout-style string of the raw polygons.
    fn to_s(&self) -> String {
        self.0
            .each()
            .iter()
            .map(klayout_polygon_text)
            .collect::<Vec<_>>()
            .join(";")
    }

    fn __str__(&self) -> String {
        self.to_s()
    }
}

fn klayout_contour_text(contour: &ModelContour, outer: bool) -> String {
    let mut points = contour.points().to_vec();
    let area = contour.signed_area2();
    let is_cw = area < 0;
    if area != 0 && is_cw != outer {
        points.reverse();
    }
    if let Some(index) = points
        .iter()
        .enumerate()
        .min_by_key(|(_, point)| (point.y, point.x))
        .map(|(index, _)| index)
    {
        points.rotate_left(index);
    }
    points
        .iter()
        .map(|point| format!("{},{}", point.x, point.y))
        .collect::<Vec<_>>()
        .join(";")
}

fn klayout_polygon_text(polygon: &ModelPolygon) -> String {
    let outer = klayout_contour_text(&polygon.outer, true);
    if polygon.holes.is_empty() {
        format!("({outer})")
    } else {
        let holes = polygon
            .holes
            .iter()
            .map(|hole| klayout_contour_text(hole, false))
            .collect::<Vec<_>>()
            .join("/");
        format!("({outer}/{holes})")
    }
}

fn bbox_rectangle(bbox: ModelBbox) -> Option<ModelPolygon> {
    if bbox.min.x >= bbox.max.x || bbox.min.y >= bbox.max.y {
        return None;
    }
    Some(ModelPolygon::new(
        ModelContour(vec![
            Vec2::new(bbox.min.x, bbox.min.y),
            Vec2::new(bbox.max.x, bbox.min.y),
            Vec2::new(bbox.max.x, bbox.max.y),
            Vec2::new(bbox.min.x, bbox.max.y),
        ]),
        Vec::new(),
    ))
}

fn parse_int_vector(value: &Bound<'_, PyAny>) -> PyResult<(i128, i128)> {
    if let Ok((x, y)) = value.extract::<(i128, i128)>() {
        return Ok((x, y));
    }
    if let Ok(values) = value.extract::<Vec<i128>>() {
        if values.len() == 2 {
            return Ok((values[0], values[1]));
        }
    }
    let x = value.getattr("x")?.extract::<i128>()?;
    let y = value.getattr("y")?.extract::<i128>()?;
    Ok((x, y))
}

fn parse_scalar_vector(value: &Bound<'_, PyAny>) -> PyResult<(Scalar, Scalar)> {
    let (x, y) = parse_int_vector(value)?;
    Ok((to_scalar(x)?, to_scalar(y)?))
}

fn parse_float_pair(value: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    if let Ok((x, y)) = value.extract::<(f64, f64)>() {
        return Ok((x, y));
    }
    let x = value.getattr("x")?.extract::<f64>()?;
    let y = value.getattr("y")?.extract::<f64>()?;
    Ok((x, y))
}

fn parse_translation_args(args: &Bound<'_, PyTuple>) -> PyResult<(Scalar, Scalar)> {
    match args.len() {
        0 => Ok((0, 0)),
        1 => parse_scalar_vector(args.get_item(0)?.as_any()),
        2 => Ok((
            to_scalar(args.get_item(0)?.extract::<i128>()?)?,
            to_scalar(args.get_item(1)?.extract::<i128>()?)?,
        )),
        _ => Err(PyValueError::new_err("expected (), (vector,) or (dx, dy)")),
    }
}

struct MergeArgs {
    min_coherence: Option<bool>,
    min_wc: usize,
}

fn parse_merge_args(args: &Bound<'_, PyTuple>) -> PyResult<MergeArgs> {
    match args.len() {
        0 => Ok(MergeArgs {
            min_coherence: None,
            min_wc: 1,
        }),
        1 => {
            let item = args.get_item(0)?;
            if item.is_instance_of::<pyo3::types::PyBool>() {
                Ok(MergeArgs {
                    min_coherence: None,
                    min_wc: 1,
                })
            } else {
                Ok(MergeArgs {
                    min_coherence: None,
                    min_wc: item.extract::<usize>().map_err(|_| {
                        PyValueError::new_err(
                            "merged expects a minimum wrap count or min_coherence flag",
                        )
                    })?,
                })
            }
        }
        n if n >= 2 => {
            let first = args.get_item(0)?;
            let min_coherence = if first.is_instance_of::<pyo3::types::PyBool>() {
                Some(first.is_truthy()?)
            } else {
                None
            };
            let second = args.get_item(1)?;
            let min_wc = if second.is_none() {
                1
            } else {
                second.extract::<usize>()?
            };
            Ok(MergeArgs {
                min_coherence,
                min_wc,
            })
        }
        _ => Err(PyValueError::new_err("invalid merged arguments")),
    }
}
fn parse_inside_args(
    args: &Bound<'_, PyTuple>,
    offset: usize,
) -> PyResult<(Scalar, Scalar, usize, u32)> {
    // args after the region: (d, steps[, mode]), (vector, steps[, mode]) or
    // (dx, dy, steps, mode)
    let n = args.len() - offset;
    let size_pair = |item: &Bound<'_, PyAny>| -> PyResult<(Scalar, Scalar)> {
        if let Ok(d) = item.extract::<i128>() {
            let d = to_scalar(d)?;
            Ok((d, d))
        } else {
            parse_scalar_vector(item.as_any())
        }
    };
    match n {
        2 => {
            let (dx, dy) = size_pair(&args.get_item(offset)?)?;
            Ok((dx, dy, args.get_item(offset + 1)?.extract::<usize>()?, 2))
        }
        3 => {
            let (dx, dy) = size_pair(&args.get_item(offset)?)?;
            Ok((
                dx,
                dy,
                args.get_item(offset + 1)?.extract::<usize>()?,
                args.get_item(offset + 2)?.extract::<u32>()?,
            ))
        }
        4 => Ok((
            to_scalar(args.get_item(offset)?.extract::<i128>()?)?,
            to_scalar(args.get_item(offset + 1)?.extract::<i128>()?)?,
            args.get_item(offset + 2)?.extract::<usize>()?,
            args.get_item(offset + 3)?.extract::<u32>()?,
        )),
        _ => Err(PyValueError::new_err(
            "expected (inside, d|vector, steps[, mode]) or (inside, dx, dy, steps, mode)",
        )),
    }
}

fn parse_size_args(args: &Bound<'_, PyTuple>) -> PyResult<(Scalar, Scalar, u32)> {
    match args.len() {
        1 => {
            let item = args.get_item(0)?;
            if let Ok(d) = item.extract::<i128>() {
                let d = to_scalar(d)?;
                Ok((d, d, 2))
            } else {
                let (dx, dy) = parse_scalar_vector(item.as_any())?;
                Ok((dx, dy, 2))
            }
        }
        2 => {
            let first = args.get_item(0)?;
            let mode = args.get_item(1)?.extract::<u32>()?;
            if let Ok(d) = first.extract::<i128>() {
                let d = to_scalar(d)?;
                Ok((d, d, mode))
            } else {
                let (dx, dy) = parse_scalar_vector(first.as_any())?;
                Ok((dx, dy, mode))
            }
        }
        3 => Ok((
            to_scalar(args.get_item(0)?.extract::<i128>()?)?,
            to_scalar(args.get_item(1)?.extract::<i128>()?)?,
            args.get_item(2)?.extract::<u32>()?,
        )),
        _ => Err(PyValueError::new_err(
            "expected (d[, mode]) or (vector[, mode]) or (dx, dy, mode)",
        )),
    }
}

fn check_filter_bounds(filter: &IntFilter) -> PyResult<()> {
    match filter {
        IntFilter::Exact(value, _) => {
            to_scalar(*value)?;
        }
        IntFilter::Range(min, max, _) => {
            to_opt_scalar(*min)?;
            to_opt_scalar(*max)?;
        }
    }
    Ok(())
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
