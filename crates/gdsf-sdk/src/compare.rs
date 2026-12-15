//! Comparing two components: the XOR/union/intersection areas, the IOU and a
//! per-layer breakdown.
//!
//! A geometry comparison's **similarity row** — the absolute XOR area (µm²)
//! primary, the polygon count, and IOU (`|A ∩ B| / |A ∪ B|`) as the
//! normalized companion, per layer and over all layers. It is what the test
//! browser reports beside `difftest.classify`'s verdict, here in the SDK so any caller can measure how far two layouts are apart.
//!

use std::collections::BTreeMap;

use gdsf_types::Element;
use serde::{Deserialize, Serialize};

use crate::boolean::{combine_components, Op};
use crate::Component;

/// The comparison's similarity row and its per-layer breakdown.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct XorMetrics {
    /// The XOR area in µm² (the primary number).
    pub xor_area: f64,
    /// The union area in µm².
    pub union_area: f64,
    /// The intersection area in µm².
    pub intersection_area: f64,
    /// The intersection over union, in `[0, 1]`.
    pub iou: f64,
    /// The number of XOR polygons.
    pub xor_polygons: usize,
    /// The per-layer breakdown.
    pub layers: Vec<LayerMetric>,
}

/// One layer's worth of the similarity row.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LayerMetric {
    /// The layer.
    pub layer: i16,
    /// The datatype.
    pub datatype: i16,
    /// The XOR area on this layer, µm².
    pub xor_area: f64,
    /// The union area on this layer, µm².
    pub union_area: f64,
    /// The intersection over union on this layer.
    pub iou: f64,
}

/// The XOR/union metrics between two components (each already flattened),
/// with areas converted from database units by `db_in_user`.
#[must_use]
pub fn xor_metrics(a: &Component, b: &Component, db_in_user: f64) -> XorMetrics {
    let xor = combine_components(a, b, Op::Xor, None, None, None);
    let union = combine_components(a, b, Op::Or, None, None, None);
    let intersection = combine_components(a, b, Op::And, None, None, None);
    let scale = db_in_user * db_in_user;

    let xor_by = area_by_layer(&xor, scale);
    let union_by = area_by_layer(&union, scale);
    let intersection_by = area_by_layer(&intersection, scale);

    let xor_area: f64 = xor_by.values().sum();
    let union_area: f64 = union_by.values().sum();
    let intersection_area: f64 = intersection_by.values().sum();
    // The intersection is its own boolean, not `a + b - union`: a component's
    // own overlapping boundaries would otherwise be counted twice and push the
    // ratio above 1.
    let iou = if union_area > 0.0 {
        (intersection_area / union_area).min(1.0)
    } else {
        1.0
    };

    let mut keys: Vec<(i16, i16)> = xor_by.keys().chain(union_by.keys()).copied().collect();
    keys.sort_unstable();
    keys.dedup();
    let layers = keys
        .into_iter()
        .map(|(layer, datatype)| {
            let xor_area = xor_by.get(&(layer, datatype)).copied().unwrap_or(0.0);
            let union_area = union_by.get(&(layer, datatype)).copied().unwrap_or(0.0);
            let intersection = intersection_by
                .get(&(layer, datatype))
                .copied()
                .unwrap_or(0.0);
            LayerMetric {
                layer,
                datatype,
                xor_area,
                union_area,
                iou: if union_area > 0.0 {
                    (intersection / union_area).min(1.0)
                } else {
                    1.0
                },
            }
        })
        .collect();

    let xor_polygons = xor
        .elements()
        .iter()
        .filter(|element| matches!(element, Element::Boundary(_)))
        .count();

    XorMetrics {
        xor_area,
        union_area,
        intersection_area,
        iou,
        xor_polygons,
        layers,
    }
}

/// The area of each `(layer, datatype)` of a component, in µm².
fn area_by_layer(component: &Component, scale: f64) -> BTreeMap<(i16, i16), f64> {
    let mut map: BTreeMap<(i16, i16), f64> = BTreeMap::new();
    for element in component.elements() {
        match element {
            Element::Boundary(boundary) => {
                *map.entry((boundary.layer, boundary.datatype)).or_default() +=
                    shoelace(&boundary.xy) * scale;
            }
            Element::Path(path) => {
                for stroked in path.stroked_boundaries() {
                    *map.entry((path.layer, path.datatype)).or_default() +=
                        shoelace(&stroked.xy) * scale;
                }
            }
            _ => {}
        }
    }
    map
}

/// The polygon area by the shoelace formula, over `i32` database-unit pairs.
fn shoelace(xy: &[i32]) -> f64 {
    let count = xy.len() / 2;
    if count < 3 {
        return 0.0;
    }
    let mut sum: i64 = 0;
    for i in 0..count {
        let j = (i + 1) % count;
        let x0 = i64::from(xy[2 * i]);
        let y0 = i64::from(xy[2 * i + 1]);
        let x1 = i64::from(xy[2 * j]);
        let y1 = i64::from(xy[2 * j + 1]);
        sum += x0 * y1 - x1 * y0;
    }
    (sum.abs() as f64) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_components_are_exact() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [-5000, -5000], [5000, 5000]);
        let metrics = xor_metrics(&a, &a.clone(), 1e-3);
        assert!(metrics.xor_area.abs() < 1e-9);
        assert!((metrics.iou - 1.0).abs() < 1e-9);
        assert_eq!(metrics.xor_polygons, 0);
    }

    #[test]
    fn a_small_difference_is_a_high_iou_with_a_small_xor_area() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [0, 0], [10_000, 10_000]);
        let mut b = Component::new("b");
        b.add_rectangle((1, 0), [0, 0], [10_000, 9_990]);
        let metrics = xor_metrics(&a, &b, 1e-3);
        // 10 µm x 0.01 µm = 0.1 µm².
        assert!((metrics.xor_area - 0.1).abs() < 1e-6, "{metrics:?}");
        assert!(metrics.iou > 0.99, "{metrics:?}");
    }
}
