//! The format a project or a PDK declares its own material constants in.
//!
//! A project declares a `MaterialLibrary` in its tech: a name-keyed table of
//! [`DeclaredMaterial`]. This module is the structure only: reading and writing
//! the table. What a name resolves to, and how a declaration is laid over a
//! database of builtin materials, is the consumer's (gsim's) business.

use serde::{Deserialize, Serialize};

/// One declared material: the field names and defaults of the Python
/// `gdsfactory.technology.materials.LibraryMaterial`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DeclaredMaterial {
    /// Real refractive index at [`wavelength`](Self::wavelength).
    pub n: f64,
    /// Extinction coefficient at that wavelength.
    pub k: f64,
    /// Wavelength `n` and `k` are quoted at, in µm.
    pub wavelength: f64,
    /// Thermal conductivity, in W/(m·K).
    pub thermal_conductivity: f64,
    /// Static relative permittivity. Absent for a conductor.
    pub dielectric_constant: Option<f64>,
    /// Electrical conductivity, in S/m. Absent for an insulator.
    pub conductivity: Option<f64>,
    /// Other names the material is looked up by, case-insensitively.
    pub aliases: Vec<String>,
    /// Where the numbers come from.
    pub note: String,
}

impl Default for DeclaredMaterial {
    fn default() -> Self {
        Self {
            n: 1.0,
            k: 0.0,
            wavelength: 1.55,
            thermal_conductivity: 0.0,
            dielectric_constant: None,
            conductivity: None,
            aliases: Vec::new(),
            note: String::new(),
        }
    }
}

/// A project's declared materials, in declaration order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProjectMaterials {
    entries: Vec<(String, DeclaredMaterial)>,
}

impl ProjectMaterials {
    /// The declaration from its JSON body, `{name: {field: value}}`.
    ///
    /// # Errors
    /// A body that is not an object of declared materials (an unknown field
    /// included).
    pub fn from_json(body: &serde_json::Value) -> Result<Self, serde_json::Error> {
        let map: serde_json::Map<String, serde_json::Value> = serde_json::from_value(body.clone())?;
        let mut entries = Vec::with_capacity(map.len());
        for (name, value) in map {
            entries.push((name, serde_json::from_value(value)?));
        }
        Ok(Self { entries })
    }

    /// The JSON body `from_json` reads.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        let mut map = serde_json::Map::new();
        for (name, material) in &self.entries {
            map.insert(
                name.clone(),
                serde_json::to_value(material).unwrap_or(serde_json::Value::Null),
            );
        }
        serde_json::Value::Object(map)
    }

    /// The declared entries, in order.
    #[must_use]
    pub fn entries(&self) -> &[(String, DeclaredMaterial)] {
        &self.entries
    }

    /// Whether nothing is declared.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project() -> ProjectMaterials {
        ProjectMaterials::from_json(&serde_json::json!({
            "Si": {"n": 3.45, "dielectric_constant": 11.7, "thermal_conductivity": 148.0},
            "lithium niobate": {"n": 2.21, "aliases": ["LN"], "dielectric_constant": 28.0},
        }))
        .unwrap()
    }

    #[test]
    fn entries_keep_their_declaration_order_and_fields() {
        let project = project();
        assert!(!project.is_empty());
        let names: Vec<&str> = project.entries().iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["Si", "lithium niobate"]);
        let silicon = &project.entries()[0].1;
        assert_eq!(silicon.n, 3.45);
        assert_eq!(silicon.dielectric_constant, Some(11.7));
        assert_eq!(silicon.thermal_conductivity, 148.0);
        assert_eq!(silicon.conductivity, None);
        assert_eq!(project.entries()[1].1.aliases, ["LN"]);
    }

    #[test]
    fn a_field_a_declaration_omits_takes_the_default() {
        let project = ProjectMaterials::from_json(&serde_json::json!({"x": {}})).unwrap();
        assert_eq!(project.entries()[0].1, DeclaredMaterial::default());
        assert!(ProjectMaterials::default().is_empty());
    }

    #[test]
    fn the_json_body_round_trips_and_rejects_unknown_fields() {
        let project = project();
        assert_eq!(
            ProjectMaterials::from_json(&project.to_json()).unwrap(),
            project
        );
        assert!(ProjectMaterials::from_json(&serde_json::json!({"x": {"colour": 1}})).is_err());
        assert!(ProjectMaterials::from_json(&serde_json::json!({"x": 1.5})).is_err());
    }
}
