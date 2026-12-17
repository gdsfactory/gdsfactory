//! A module can be importable even when one of its symbols is not.

use gdsf_migrate::edits::{analyze, apply};

#[test]
fn unsupported_symbols_leave_the_whole_statement_for_review() {
    for module in ["klayout.db", "kfactory.kdb", "gdsfactory.kdb"] {
        let src =
            format!("from {module} import (\n    Box,\n    Region as Mask,\n    Layout,\n)\n");
        let (edits, gaps) = analyze("mask.py", &src);
        assert!(edits.is_empty(), "{edits:?}");
        assert_eq!(gaps.len(), 2);
        for (gap, (line, name)) in gaps.iter().zip([(3, "Region"), (4, "Layout")]) {
            assert_eq!(gap.line, line);
            assert_eq!(gap.file, "mask.py");
            assert!(gap.reason.contains(name));
            assert!(gap.reason.contains("gdsfactory.kdb"));
        }
    }
}

#[test]
fn a_star_does_not_mean_the_same_members_in_a_stub() {
    for module in ["kfactory", "kfactory.kdb", "klayout.db"] {
        let (edits, gaps) = analyze("mask.py", &format!("from {module} import *\n"));
        assert!(edits.is_empty());
        assert_eq!(gaps.len(), 1);
        assert!(gaps[0].reason.contains("explicit"));
    }
}

#[test]
fn simple_values_still_route_with_their_aliases() {
    let members = "Box, DBox, Point, DPoint, Polygon, DPolygon as Shape, Trans, DTrans";
    let src = format!("from klayout.db import {members}\n");
    let (edits, gaps) = analyze("mask.py", &src);
    assert!(gaps.is_empty());
    let output = apply(&src, &edits);
    assert_eq!(output, format!("from gdsfactory.kdb import {members}\n"));
    let (edits, gaps) = analyze("mask.py", &output);
    assert!(edits.is_empty() && gaps.is_empty());
}
