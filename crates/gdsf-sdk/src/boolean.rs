//! Component booleans over the native gdsf-types contour operations.
//!
//! The **component API**: `difference`, `union`, `combine_components`, `clip`,
//! `buffer_layers` and `rings_on`, over `gdsf-sdk`'s [`Component`]. The ring
//! core they build on is [`gdsf_types::boolean`], re-exported here.
//!

use std::collections::BTreeMap;

use gdsf_types::Element;

use crate::Component;

pub use gdsf_types::boolean::{buffer, combine, merge_elements, union_rings, Layer, Op, Ring};
pub use gdsf_types::{
    boolean::{
        buffer_polygons, combine_polygons, combine_unsettled, fix_width_polygons, union_polygons,
    },
    select::{select_polygons, Relation},
    Contours,
};

/// Rebakes every region on each of `layers` through the buffer: grown by
/// `outward`, then by `inward`, in database units.
///
/// `outward == -inward` is the morphological **closing** (`over_under`): it
/// welds a gap narrower than the distance and drops a feature narrower than it,
/// because the dilation joins the first and the erosion cannot reopen it. The
/// buffer merges the layer's regions, so a rebake leaves **one** region set on
/// the layer and drops any other element type on it.
///
pub fn buffer_layers(
    component: &mut Component,
    layers: &[Layer],
    outward: f64,
    inward: f64,
    replace: bool,
) {
    for &key in layers {
        let rings = polygons_by_layer(component, Some(key))
            .remove(&key)
            .unwrap_or_default();
        let mut buffered = buffer_polygons(&rings, outward);
        if inward != 0.0 {
            buffered = buffer_polygons(&buffered, inward);
        }
        if replace {
            component.remove_layers(&[key]);
        }
        for ring in buffered {
            component.add_contours(key, ring);
        }
    }
}

/// Clips every region to the box `min`..`max`, in database units: the intersection with the box, per layer. A region already inside
/// the box is returned unchanged.
///
pub fn clip(component: &mut Component, min: [i32; 2], max: [i32; 2]) {
    let box_ring: Ring = vec![
        [min[0], min[1]],
        [max[0], min[1]],
        [max[0], max[1]],
        [min[0], max[1]],
    ];
    let clip_box = Contours::from(
        box_ring
            .into_iter()
            .chain([min])
            .flatten()
            .collect::<Vec<_>>(),
    );
    component.clip_labels(min, max);
    let layers: Vec<Layer> = polygons_by_layer(component, None).into_keys().collect();
    for key in layers {
        let rings = polygons_by_layer(component, Some(key))
            .remove(&key)
            .unwrap_or_default();
        let clipped = combine_polygons(&rings, std::slice::from_ref(&clip_box), Op::And);
        component.replace_region(key, clipped);
    }
}

/// `a`'s boundaries on `layer1` (all layers when `None`) minus `b`'s on
/// `layer2` (the same layer when `None`), written on `layer` (the result's own
/// layer when `None`).
pub fn difference(
    a: &Component,
    b: &Component,
    layer1: Option<Layer>,
    layer2: Option<Layer>,
    layer: Option<Layer>,
) -> Component {
    combine_components(a, b, Op::Not, layer1, layer2, layer)
}

/// `a` combined with `b` by `op`, per shared layer; for `Or`/`Xor`, layers only
/// `b` has are copied too.
#[must_use]
pub fn combine_components(
    a: &Component,
    b: &Component,
    op: Op,
    layer1: Option<Layer>,
    layer2: Option<Layer>,
    layer: Option<Layer>,
) -> Component {
    let a_rings = polygons_by_layer(a, layer1);
    let b_rings = polygons_by_layer(b, layer2.or(layer1));
    let mut result = Component::new("boolean");
    // Each key identifies a left-hand layer to evaluate. A selected right
    // layer supplies its operand, not a second operation of its own: union
    // would duplicate it, and XOR would put the intersection back.
    let mut keys = match layer1 {
        Some(key) => vec![key],
        None => a_rings.keys().copied().collect(),
    };
    if layer1.is_none() && (layer2.is_none() || keys.is_empty()) && matches!(op, Op::Or | Op::Xor) {
        keys.extend(
            b_rings
                .keys()
                .filter(|key| !a_rings.contains_key(key))
                .copied(),
        );
    }
    for key in keys {
        let empty = Vec::new();
        let a_polys = a_rings.get(&key).unwrap_or(&empty);
        let b_key = layer2.unwrap_or(key);
        let b_polys = b_rings.get(&b_key).unwrap_or(&empty);
        for ring in combine_polygons(a_polys, b_polys, op) {
            result.add_contours(layer.unwrap_or(key), ring);
        }
    }
    result
}

/// Select whole source islands on each layer, without clipping them to the mask.
/// As in `combine_components`, a fixed right layer overrides same-layer pairing.
#[must_use]
pub fn select_components(
    source: &Component,
    mask: &Component,
    relation: Relation,
    layer1: Option<Layer>,
    layer2: Option<Layer>,
    layer: Option<Layer>,
    invert: bool,
) -> Component {
    let masks = polygons_by_layer(mask, layer2.or(layer1));
    let mut result = Component::new("select");
    // Only the source can contribute geometry, even under inversion.
    for (key, polygons) in polygons_by_layer(source, layer1) {
        let against = masks
            .get(&layer2.unwrap_or(key))
            .map_or(&[][..], Vec::as_slice);
        for island in select_polygons(&polygons, against, relation, invert) {
            result.add_contours(layer.unwrap_or(key), island);
        }
    }
    result
}

/// Every boundary of `component`, unioned per layer. With
/// `layer`, only that `(layer, datatype)` pair is merged and every other layer
/// is copied unchanged.
///
pub fn union(component: &Component, layer: Option<Layer>) -> Component {
    let mut result = Component::new("merge");
    for (key, polygons) in &polygons_by_layer(component, None) {
        match layer {
            Some(only) if only != *key => {
                for ring in polygons {
                    result.add_contours(*key, ring.clone());
                }
            }
            _ => {
                for ring in union_polygons(polygons, false) {
                    result.add_contours(*key, ring);
                }
            }
        }
    }
    result
}

/// The component's own boundaries, grouped by layer.
/// `component`'s boundaries on `layer`, as grouped contours (database units).
///
/// The read half of a region op: **pure**, so a caller can ask what a layer
/// holds without anything being written (the internal deferred-decisions log entry 23).
///
#[must_use]
pub fn polygons_on(component: &Component, layer: Layer) -> Vec<Contours> {
    polygons_by_layer(component, Some(layer))
        .remove(&layer)
        .unwrap_or_default()
}

fn polygons_by_layer(
    component: &Component,
    layer: Option<Layer>,
) -> BTreeMap<Layer, Vec<Contours>> {
    let mut map: BTreeMap<Layer, Vec<Contours>> = BTreeMap::new();
    for element in component.elements() {
        match element {
            Element::Boundary(boundary) => {
                let key = (boundary.layer, boundary.datatype);
                if layer.is_some_and(|only| only != key) {
                    continue;
                }
                map.entry(key).or_default().push(boundary.geometry.clone());
            }
            // A `PATH` is geometry by its stroked width, not its centreline; the boolean sees the same region KLayout does.
            Element::Path(path) => {
                let key = (path.layer, path.datatype);
                if layer.is_some_and(|only| only != key) {
                    continue;
                }
                for stroked in path.stroked_boundaries() {
                    map.entry(key).or_default().push(stroked.geometry);
                }
            }
            _ => {}
        }
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(component: &Component) -> i64 {
        let mut total = 0i64;
        for element in component.elements() {
            if let Element::Boundary(boundary) = element {
                total += (boundary.geometry.twice_area() / 2) as i64;
            }
        }
        total
    }

    #[test]
    fn selected_layers_are_paired_only_once() {
        let mut a = Component::new("a");
        let mut b = Component::new("b");
        let left = (10, 1);
        let right = (20, 2);
        a.add_rectangle(left, [0, 0], [10, 10]);
        b.add_rectangle(right, [5, 0], [15, 10]);
        for (op, expected) in [(Op::Or, 150), (Op::Xor, 100), (Op::Not, 50), (Op::And, 50)] {
            let result = combine_components(&a, &b, op, Some(left), Some(right), None);
            assert_eq!(area(&result), expected, "{op:?}");
            assert!(polygons_on(&result, right).is_empty());
        }
        // Without selectors the two source layers remain independent.
        assert_eq!(
            area(&combine_components(&a, &b, Op::Xor, None, None, None)),
            200
        );
    }

    #[test]
    fn an_empty_selected_layer_does_not_change_the_destination() {
        let a = Component::new("a");
        let mut b = Component::new("b");
        b.add_rectangle((2, 0), [0, 0], [10, 10]);
        for op in [Op::Or, Op::Xor] {
            let result = combine_components(&a, &b, op, Some((1, 0)), Some((2, 0)), None);
            assert_eq!(polygons_on(&result, (1, 0)).len(), 1);
            assert_eq!(area(&result), 100);
            let same = combine_components(&a, &b, op, Some((1, 0)), None, None);
            assert!(same.elements().is_empty());
        }
    }

    #[test]
    fn native_chain_does_not_project_until_the_point_list_query() {
        use gdsf_types::boolean::{projection_count, walks};
        let start = projection_count();
        let layer = (1, 0);
        let mut plate = Component::new("plate");
        plate.add_rectangle(layer, [0, 0], [7000, 7000]);
        let mut openings = Component::new("openings");
        for x in [1000, 3000, 5000] {
            for y in [1000, 3000, 5000] {
                openings.add_rectangle(layer, [x, y], [x + 1000, y + 1000]);
            }
        }
        let cell = difference(&plate, &openings, None, None, None).to_cell();
        let bytes = gdsf_db::encode_cell(&cell);
        let reopened = Component::from_cell(gdsf_db::decode_cell(cell.id, &bytes).unwrap());
        let polygons = polygons_on(&reopened, layer);
        assert_eq!(polygons.len(), 1);
        let g = &polygons[0];
        assert_eq!(g.hole_count(), 9);
        assert_eq!(g.twice_area(), 80_000_000);
        let perimeter: u32 = g
            .real_edges()
            .map(|(a, b)| a[0].abs_diff(b[0]) + a[1].abs_diff(b[1]))
            .sum();
        assert_eq!(perimeter, 64_000);
        let mut placed = Component::new("placed");
        placed.add_contours(layer, g.transform(|[x, y]| [7000. - x, y]));
        buffer_layers(&mut placed, &[layer], 100., 0., true);
        let merged = union(&placed, None);
        let region = crate::fill::region(&merged, &[crate::fill::FillLayer { layer, keepout: 0 }]);
        assert_eq!(region[0].hole_count(), 9);
        assert_eq!(
            crate::compare::xor_metrics(&placed, &merged, 0.001).xor_area,
            0.
        );
        assert_eq!(projection_count(), start);
        let walk = walks(g).unwrap();
        assert_eq!(projection_count(), start + 1);
        let length: u32 = walk[0]
            .windows(2)
            .map(|p| p[0][0].abs_diff(p[1][0]) + p[0][1].abs_diff(p[1][1]))
            .sum();
        assert_eq!(length, 82_000);
    }

    #[test]
    fn difference_subtracts_a_hole() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [-5000, -5000], [5000, 5000]);
        let mut b = Component::new("b");
        b.add_rectangle((1, 0), [-2000, -2000], [2000, 2000]);
        let result = difference(&a, &b, None, None, None);
        assert_eq!(area(&result), 84_000_000, "10x10 minus 4x4");
    }

    #[test]
    fn difference_without_overlap_is_a() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [0, 0], [1000, 1000]);
        let mut b = Component::new("b");
        b.add_rectangle((1, 0), [5000, 5000], [6000, 6000]);
        assert_eq!(area(&difference(&a, &b, None, None, None)), 1_000_000);
    }

    #[test]
    fn union_merges_touching_and_overlapping() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [0, 0], [1000, 1000]);
        a.add_rectangle((1, 0), [1000, 0], [2000, 1000]);
        let result = union(&a, None);
        assert_eq!(area(&result), 2_000_000);
        assert_eq!(result.elements().len(), 1, "touching squares weld");

        let mut b = Component::new("b");
        b.add_rectangle((1, 0), [0, 0], [1000, 1000]);
        b.add_rectangle((1, 0), [500, 0], [1500, 1000]);
        let overlapped = union(&b, None);
        assert_eq!(area(&overlapped), 1_500_000);
        assert_eq!(overlapped.elements().len(), 1, "overlap counts as inside");
    }

    #[test]
    fn union_of_one_layer_leaves_another() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [0, 0], [1000, 1000]);
        a.add_rectangle((1, 0), [1000, 0], [2000, 1000]);
        a.add_rectangle((2, 0), [0, 0], [1000, 1000]);
        assert_eq!(union(&a, Some((1, 0))).elements().len(), 2);
    }

    #[test]
    fn merge_elements_preserves_a_lone_boundary() {
        let mut a = Component::new("a");
        a.add_rectangle((1, 0), [0, 0], [1000, 1000]);
        let mut elements = a.elements().to_vec();
        merge_elements(&mut elements, None);
        assert_eq!(elements.len(), 1);
        let Element::Boundary(boundary) = &elements[0] else {
            panic!("expected a boundary");
        };
        assert_eq!(
            boundary.geometry.exterior().xy,
            vec![0, 0, 1000, 0, 1000, 1000, 0, 1000, 0, 0]
        );
    }

    #[test]
    fn a_path_is_geometry_by_its_stroke() {
        // `add_path` stays a `Path`; the boolean sees its stroked width, not
        // its centreline. The flush stroke of a 4000-long
        // 1000-wide line is a 4:1 rectangle.
        let mut a = Component::new("a");
        a.add_path((1, 0), 1000, &[[0, 0], [4000, 0]]);
        assert!(matches!(a.elements()[0], Element::Path(_)));
        assert_eq!(polygons_on(&a, (1, 0)).len(), 1);
        assert_eq!(area(&union(&a, None)), 4_000_000);

        // Equal to the hand-built boundary, as far as the boolean can tell.
        let mut b = Component::new("b");
        b.add_rectangle((1, 0), [0, -500], [4000, 500]);
        assert_eq!(area(&difference(&a, &b, None, None, None)), 0);

        // And it subtracts: the right half overlaps a mid rectangle.
        let mut c = Component::new("c");
        c.add_rectangle((1, 0), [0, -500], [2000, 500]);
        assert_eq!(area(&difference(&a, &c, None, None, None)), 2_000_000);
    }
}
