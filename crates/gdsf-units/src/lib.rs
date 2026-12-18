//! Physical units and scalar predicates for numeric parameter metadata.
//!
//! The dot denotes the input, in the declared unit. Conversion is explicit:
//! a bare number carries no information about its source unit.
//!
//! ```
//! use gdsf_units::{Annotation, Unit};
//!
//! let width = Annotation::from_metadata(["um", "0.2 <= . <= 0.8"])?;
//! let nm: Unit = "nm".parse()?;
//! assert!(width.accepts(nm.convert(450.0, width.unit().unwrap())?));
//! assert!(!width.accepts(450.0));
//!
//! // Without a standalone dot the input is the implicit first operand.
//! let count = Annotation::from_metadata([">= 2", "% 2 == 0"])?;
//! assert!(count.accepts(64.0));
//! assert!(!count.accepts(63.0));
//! # Ok::<(), gdsf_units::Error>(())
//! ```

mod predicate;
mod unit;

pub use predicate::Expression;
use predicate::Predicate;
use std::str::FromStr;
pub use unit::Unit;

/// Invalid metadata or an impossible scalar conversion.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum Error {
    #[error("unknown unit {0:?}")]
    UnknownUnit(String),
    #[error("cannot convert {0} to {1}")]
    Incompatible(Unit, Unit),
    #[error("conflicting declared units: {0} and {1}")]
    Conflict(Unit, Unit),
    #[error("conversion requires finite values and must not underflow to zero")]
    OutOfRange,
    #[error("invalid predicate at byte {offset}: {reason}")]
    Syntax { offset: usize, reason: &'static str },
    #[error("invalid expression at byte {offset}: {reason}")]
    ExpressionSyntax { offset: usize, reason: &'static str },
}

/// One optional unit and a conjunction of predicates, parsed once per parameter.
#[derive(Debug)]
pub struct Annotation {
    unit: Option<Unit>,
    predicates: Vec<Predicate>,
}

impl Annotation {
    /// Combine strings as in nested `Annotated` aliases. Repeated units must agree:
    /// even two compatible units would give a bare number two different meanings.
    pub fn from_metadata<'a>(strings: impl IntoIterator<Item = &'a str>) -> Result<Self, Error> {
        let mut unit = None;
        let mut predicates = Vec::new();
        for text in strings {
            let text = text.trim();
            // Only predicates contain comparisons. Give the unit parser the
            // entire string, without assumptions about unit spelling.
            if text.contains(['<', '>', '=', '!']) {
                predicates.push(Predicate::parse(text)?);
            } else {
                let declared = text.parse()?;
                if let Some(previous) = unit {
                    if previous != declared {
                        return Err(Error::Conflict(previous, declared));
                    }
                }
                unit = Some(declared);
            }
        }
        Ok(Self { unit, predicates })
    }

    /// The unit of the input, if specified.
    pub fn unit(&self) -> Option<Unit> {
        self.unit
    }

    /// Unit declarations alone describe values without constraining them.
    pub fn has_predicates(&self) -> bool {
        !self.predicates.is_empty()
    }

    /// With predicates, non-finite inputs and undefined arithmetic fail closed.
    pub fn accepts(&self, value: f64) -> bool {
        !self.has_predicates()
            || (value.is_finite() && self.predicates.iter().all(|p| p.accepts(value)))
    }
}

impl FromStr for Annotation {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self, Error> {
        Self::from_metadata([text])
    }
}
