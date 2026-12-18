//! Compiled scalar metadata shared by all calls to a decorated function.

use gdsf_sdk::gdsf_units::Annotation;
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

    fn has_predicates(&self) -> bool {
        self.0.has_predicates()
    }

    fn accepts(&self, value: f64) -> bool {
        self.0.accepts(value)
    }
}
