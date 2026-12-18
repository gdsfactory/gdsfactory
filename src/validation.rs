//! Compiled scalar metadata shared by all calls to a decorated function.

use gdsf_sdk::gdsf_units::{Annotation, Expression};
use numpy::PyReadonlyArrayDyn;
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass(name = "_ScalarAnnotation", frozen)]
pub(crate) struct ScalarAnnotation(Annotation);

#[pymethods]
impl ScalarAnnotation {
    #[new]
    fn new(metadata: Vec<String>) -> PyResult<Self> {
        Annotation::from_metadata(metadata.iter().map(String::as_str))
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn unit(&self) -> Option<String> {
        self.0.unit().map(|unit| unit.to_string())
    }

    fn has_predicates(&self) -> bool {
        self.0.has_predicates()
    }

    /// Logical row-major order also for transposed and reversed views.
    fn first_invalid(&self, values: PyReadonlyArrayDyn<'_, f64>) -> Option<usize> {
        values.as_array().iter().position(|&v| !self.0.accepts(v))
    }

    fn accepts(&self, value: f64) -> bool {
        self.0.accepts(value)
    }
}

#[pyclass(name = "_DefaultExpression", frozen)]
pub(crate) struct DefaultExpression(Expression);

#[pymethods]
impl DefaultExpression {
    #[new]
    fn new(source: &str) -> PyResult<Self> {
        source
            .parse::<Expression>()
            .map(Self)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn names(&self) -> Vec<String> {
        self.0.names().to_vec()
    }

    fn evaluate(&self, inputs: Vec<f64>) -> PyResult<f64> {
        self.0
            .evaluate(&inputs)
            .ok_or_else(|| PyValueError::new_err("undefined or non-finite arithmetic"))
    }
}
