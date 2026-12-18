use crate::Error;
use std::{fmt, str::FromStr};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quantity {
    Length,
    Angle,
    Time,
    Frequency,
    Voltage,
    Current,
    Power,
    Resistance,
}

/// A physical unit, independent of the layout database grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unit {
    symbol: &'static str,
    quantity: Quantity,
    exponent: i32,
}

impl FromStr for Unit {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self, Error> {
        use Quantity::*;
        let (symbol, quantity, exponent) = match text.trim() {
            "m" => ("m", Length, 0),
            "cm" => ("cm", Length, -2),
            "mm" => ("mm", Length, -3),
            "um" | "µm" | "μm" => ("um", Length, -6),
            "nm" => ("nm", Length, -9),
            "deg" | "°" => ("deg", Angle, 0),
            "rad" => ("rad", Angle, 0),
            "s" => ("s", Time, 0),
            "ms" => ("ms", Time, -3),
            "us" | "µs" | "μs" => ("us", Time, -6),
            "ns" => ("ns", Time, -9),
            "ps" => ("ps", Time, -12),
            "fs" => ("fs", Time, -15),
            "Hz" => ("Hz", Frequency, 0),
            "kHz" => ("kHz", Frequency, 3),
            "MHz" => ("MHz", Frequency, 6),
            "GHz" => ("GHz", Frequency, 9),
            "THz" => ("THz", Frequency, 12),
            "V" => ("V", Voltage, 0),
            "mV" => ("mV", Voltage, -3),
            "A" => ("A", Current, 0),
            "mA" => ("mA", Current, -3),
            "W" => ("W", Power, 0),
            "mW" => ("mW", Power, -3),
            "ohm" | "Ohm" | "Ω" => ("ohm", Resistance, 0),
            _ => return Err(Error::UnknownUnit(text.into())),
        };
        Ok(Self {
            symbol,
            quantity,
            exponent,
        })
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol)
    }
}

impl Unit {
    /// Convert a finite value to another unit of the same quantity.
    pub fn convert(self, value: f64, target: Self) -> Result<f64, Error> {
        if self.quantity != target.quantity {
            return Err(Error::Incompatible(self, target));
        }
        // Use one operation on the value: going through SI can move a value
        // across an inclusive endpoint (e.g. 200 nm at a 0.2 um threshold).
        let result = match (self.symbol, target.symbol) {
            ("deg", "rad") => value.to_radians(),
            ("rad", "deg") => value.to_degrees(),
            _ => {
                let power = self.exponent - target.exponent;
                let factor = 10_f64.powi(power.abs());
                if power < 0 {
                    value / factor
                } else {
                    value * factor
                }
            }
        };
        if !result.is_finite() || (result == 0.0 && value != 0.0) {
            return Err(Error::OutOfRange);
        }
        Ok(result)
    }
}
