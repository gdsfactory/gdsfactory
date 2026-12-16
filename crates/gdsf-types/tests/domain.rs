//! Geometry predicates.

use gdsf_types::{geometry, Bbox, Port, Reference};

const SQUARE: &[i32] = &[0, 0, 10, 0, 10, 10, 0, 10];

#[test]
fn polygons_overlap_detects_intersection_and_touching() {
    let overlapping = [5, 5, 15, 5, 15, 15, 5, 15];
    assert!(geometry::polygons_overlap(SQUARE, &overlapping));

    let disjoint = [20, 0, 30, 0, 30, 10, 20, 10];
    assert!(!geometry::polygons_overlap(SQUARE, &disjoint));

    // Sharing an edge counts as touching.
    let touching = [10, 0, 20, 0, 20, 10, 10, 10];
    assert!(geometry::polygons_overlap(SQUARE, &touching));

    // One wholly inside the other.
    let inside = [2, 2, 4, 2, 4, 4, 2, 4];
    assert!(geometry::polygons_overlap(SQUARE, &inside));
    assert!(geometry::polygons_overlap(&inside, SQUARE));
}

#[test]
fn point_in_polygon_works() {
    assert!(geometry::point_in_polygon([5, 5], SQUARE));
    assert!(geometry::point_in_polygon([0, 0], SQUARE));
    assert!(!geometry::point_in_polygon([20, 20], SQUARE));
    assert!(!geometry::point_in_polygon([-1, 5], SQUARE));
}

#[test]
fn bboxes_overlap_works() {
    let a = Bbox {
        min: [0, 0],
        max: [10, 10],
    };
    let b = Bbox {
        min: [10, 10],
        max: [20, 20],
    };
    let c = Bbox {
        min: [11, 11],
        max: [20, 20],
    };
    assert!(geometry::bboxes_overlap(a, b));
    assert!(!geometry::bboxes_overlap(a, c));
}

#[test]
fn port_touch_uses_tolerance() {
    let a = Port {
        name: "a".to_owned(),
        position: [0, 0],
        exact: None,
        angle: 0.0,
        profile: None,
        cross_section: Reference::builtin(1, 0, 0),
        domain: Default::default(),
        info: Default::default(),
        mirror: false,
    };
    let b = Port {
        position: [3, 4],
        name: "b".to_owned(),
        ..a.clone()
    };
    assert!(geometry::port_touch(&a, &b, 5));
    assert!(!geometry::port_touch(&a, &b, 4));
}
