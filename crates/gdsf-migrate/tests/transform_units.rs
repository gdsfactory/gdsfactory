//! Import routing must not silently turn a quarter turn into one degree.

use gdsf_migrate::edits::{analyze, apply};

#[test]
fn reports_transform_calls_not_just_the_import() {
    let source = "import klayout.db as db\nfrom kfactory.kdb import DTrans as Move\n\
                  p = db.Trans(1, False, 1000, 0)\nq = Move(2, True)\n";
    let (patches, gaps) = analyze("pose.py", source);
    assert_eq!(gaps.len(), 2);
    assert_eq!(gaps[0].line, 3);
    assert!(gaps[0].reason.contains("DBU"));
    assert!(gaps[0].reason.contains("degrees"));
    assert_eq!(gaps[1].line, 4);
    assert!(gaps[1].reason.contains("quarter"));
    let output = apply(source, &patches);
    assert!(output.ends_with("p = db.Trans(1, False, 1000, 0)\nq = Move(2, True)\n"));
    let (again, repeated) = analyze("pose.py", &output);
    assert!(again.is_empty());
    assert_eq!(gaps, repeated);
}

#[test]
fn follows_the_kdb_namespace_but_not_unrelated_constructors() {
    let source = "import gdsfactory as gf\nfrom kfactory import kdb as shapes\n\
                  from .other import Trans\nimport drawing as art\n\
                  gf.kdb.Trans(100, 200)\nshapes.DTrans(rotation, mirror, x, y)\n\
                  gf.kdb.Trans()\nart.Trans(3, False)\nTrans(1, False)\n";
    let (_, gaps) = analyze("pose.py", source);
    assert_eq!(gaps.iter().map(|g| g.line).collect::<Vec<_>>(), [5, 6]);
}
