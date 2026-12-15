//! The fingerprint convention's golden test. The Python
//! SDK's test (`tests/test_gdsf.py`,
//! `test_the_fingerprint_matches_the_scanner`) checks the same fixture against
//! the same values, so the scanner and the SDK agree on what is current.

use std::path::Path;

use gdsf_scan::fingerprint::{fingerprint, read_modules};

/// `fp/cells.py`: itself, `fp/helpers.py` (relative, through the
/// `from .helpers import width` fallback), `fp/sub/__init__.py` (named by
/// `from fp import sub`) and `fp/sub/deep.py` (imported inside a function) —
/// and not `fp/__init__.py` or `fp/unrelated.py`.
#[allow(dead_code)]
pub const CELLS: u64 = 17_091_483_018_092_108_343;
/// `fp/helpers.py`: imports nothing.
#[allow(dead_code)]
pub const HELPERS: u64 = 14_286_114_926_550_479_645;
/// `fp/dotted.py`: `import fp.sub.deep` with `fp.sub.deep.DEPTH` read names
/// the symbol `DEPTH` on `fp.sub.deep`, so only `fp/sub/deep.py` counts — not
/// `fp`, `fp.sub` nor `fp/__init__.py` (the packages are junctions).
#[allow(dead_code)]
pub const DOTTED: u64 = 14_645_520_337_210_194_038;

#[test]
fn the_golden_fixture_has_its_fingerprints() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fingerprint");
    let modules = read_modules(&root);
    assert_eq!(
        modules.keys().map(String::as_str).collect::<Vec<_>>(),
        vec![
            "fp/__init__.py",
            "fp/cells.py",
            "fp/dotted.py",
            "fp/helpers.py",
            "fp/sub/__init__.py",
            "fp/sub/deep.py",
            "fp/unrelated.py"
        ]
    );
    assert_eq!(fingerprint("fp/cells.py", &modules), Some(CELLS));
    assert_eq!(fingerprint("fp/helpers.py", &modules), Some(HELPERS));
    assert_eq!(fingerprint("fp/dotted.py", &modules), Some(DOTTED));
}

#[test]
fn without_a_pyproject_the_scan_root_resolves_absolute_imports() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("nslib")).unwrap();
    std::fs::write(root.join("nslib/geo.py"), "N = 1\n").unwrap();
    std::fs::write(
        root.join("nslib/cells.py"),
        "from nslib import geo\n\nN = geo.N\n",
    )
    .unwrap();
    let before = gdsf_scan::fingerprint::disk_closure(root, "nslib/cells.py", false).unwrap();
    std::fs::write(root.join("nslib/geo.py"), "N = 3\n").unwrap();
    let after = gdsf_scan::fingerprint::disk_closure(root, "nslib/cells.py", false).unwrap();
    assert_ne!(
        before.fingerprint, after.fingerprint,
        "the helper is in the closure"
    );
}
