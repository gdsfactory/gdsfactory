//! A named layer map: `name -> (layer, datatype)`.
//!
//! This is gdsfactory10's own shape, not gdsfactory9's: a map owns a project's layer
//! **names**, so it is the one place a name is defined. It was
//! Python-only (`gdsfactory.technology.layer_map`) and a host parsed it into a
//! `BTreeMap`; it is the canonical type now.
//!

use crate::model::LayerKey;

/// A foundry's named layers, `name -> (layer, datatype)`.
///
/// The pairs keep their **declaration order**, because `to_source` writes the
/// declaration back and a reordered map is a diff nobody made.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LayerMap {
    /// The map's own name, as `LayerMap('demo', …)`.
    pub name: String,
    /// The `(name, (layer, datatype))` pairs, in declaration order.
    pub layers: Vec<(String, LayerKey)>,
}

impl LayerMap {
    /// A map named `name` over `layers`, in order.
    #[must_use]
    pub fn new(name: impl Into<String>, layers: Vec<(String, LayerKey)>) -> Self {
        LayerMap {
            name: name.into(),
            layers,
        }
    }

    /// The key a name resolves to.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<LayerKey> {
        self.layers
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, key)| *key)
    }

    /// Whether the map defines `name`.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// The `(name, key)` pairs, in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, LayerKey)> {
        self.layers.iter().map(|(name, key)| (name.as_str(), *key))
    }

    /// The layer names, in declaration order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.layers.iter().map(|(name, _)| name.as_str())
    }

    /// The number of names.
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Whether the map defines no names.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Binds `name` to `key`, replacing an existing binding **in place** and
    /// appending a new one, so the order is the author's.
    pub fn insert(&mut self, name: impl Into<String>, key: LayerKey) {
        let name = name.into();
        if let Some((_, existing)) = self.layers.iter_mut().find(|(key, _)| key == &name) {
            *existing = key;
        } else {
            self.layers.push((name, key));
        }
    }

    /// Removes `name`, returning its key.
    pub fn remove(&mut self, name: &str) -> Option<LayerKey> {
        let index = self.layers.iter().position(|(key, _)| key == name)?;
        Some(self.layers.remove(index).1)
    }

    /// The map as gdsfactory10's interchange: `{"name": …, "layers": {name: [l, d]}}`,
    /// in declaration order (the typed entry, a host's read, and
    /// the Python `_layer_map_dict`).
    ///
    #[must_use]
    pub fn to_interchange(&self) -> serde_json::Value {
        let mut layers = serde_json::Map::new();
        for (name, key) in &self.layers {
            layers.insert(
                name.clone(),
                serde_json::Value::Array(vec![key.layer.into(), key.datatype.into()]),
            );
        }
        let mut out = serde_json::Map::new();
        out.insert("name".to_owned(), self.name.clone().into());
        out.insert("layers".to_owned(), layers.into());
        serde_json::Value::Object(out)
    }

    /// The map [`LayerMap::to_interchange`] writes, read back.
    #[must_use]
    pub fn from_interchange(value: &serde_json::Value) -> Option<Self> {
        let name = value.get("name")?.as_str()?.to_owned();
        let layers = value.get("layers")?.as_object()?;
        let mut out = Vec::with_capacity(layers.len());
        for (key, pair) in layers {
            let pair = pair.as_array()?;
            let layer = i16::try_from(pair.first()?.as_i64()?).ok()?;
            let datatype = i16::try_from(pair.get(1)?.as_i64()?).ok()?;
            out.push((key.clone(), LayerKey::new(layer, datatype)));
        }
        Some(LayerMap::new(name, out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(layer: i16) -> LayerKey {
        LayerKey::new(layer, 0)
    }

    #[test]
    fn order_is_the_author_s_and_a_rebind_keeps_it() {
        let mut map = LayerMap::new("demo", vec![("WG".into(), key(1)), ("SLAB".into(), key(2))]);
        map.insert("WG", key(7));
        assert_eq!(map.get("WG"), Some(key(7)));
        assert_eq!(map.names().collect::<Vec<_>>(), vec!["WG", "SLAB"]);
        assert_eq!(map.remove("WG"), Some(key(7)));
        assert_eq!(map.names().collect::<Vec<_>>(), vec!["SLAB"]);
    }

    #[test]
    fn the_interchange_round_trips_in_order() {
        let map = LayerMap::new("demo", vec![("WG".into(), key(1)), ("SLAB".into(), key(2))]);
        let value = map.to_interchange();
        assert_eq!(value["name"], "demo");
        assert_eq!(value["layers"]["WG"], serde_json::json!([1, 0]));
        assert_eq!(LayerMap::from_interchange(&value), Some(map));
        assert!(LayerMap::from_interchange(&serde_json::json!({})).is_none());
    }
}
