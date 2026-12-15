//! A material's refractive-index data: **data**, not
//! a function, so a process entry names it by construction.
//!

/// A material, as gdsfactory's `materials_index` value: a name, the reference
/// wavelengths (µm) and its refractive index there.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Material {
    /// The material's name.
    pub name: String,
    /// The reference wavelengths, in µm.
    pub wavelengths: Vec<f64>,
    /// The refractive index at `wavelengths`.
    pub refractive_indices: Vec<f64>,
}

impl Material {
    /// A material named `name` over the given grids.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        wavelengths: Vec<f64>,
        refractive_indices: Vec<f64>,
    ) -> Self {
        Material {
            name: name.into(),
            wavelengths,
            refractive_indices,
        }
    }

    /// The index at `wav`, interpolated linearly **outside** the range as its
    /// endpoints, exactly as `np.interp` (the behaviour gdsfactory10's PDK relied on).
    #[must_use]
    pub fn index_at(&self, wav: f64) -> f64 {
        let (Some(first), Some(last)) = (self.wavelengths.first(), self.wavelengths.last()) else {
            return 0.0;
        };
        if wav <= *first {
            return self.refractive_indices.first().copied().unwrap_or(0.0);
        }
        if wav >= *last {
            return self.refractive_indices.last().copied().unwrap_or(0.0);
        }
        for window in self.wavelengths.windows(2).enumerate() {
            let (index, pair) = window;
            let (x0, x1) = (pair[0], pair[1]);
            if wav <= x1 {
                let (y0, y1) = (
                    self.refractive_indices[index],
                    self.refractive_indices[index + 1],
                );
                let t = if x1 == x0 {
                    0.0
                } else {
                    (wav - x0) / (x1 - x0)
                };
                return y0 + (y1 - y0) * t;
            }
        }
        0.0
    }
}
