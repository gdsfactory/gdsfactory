//! The project scan carries the fingerprint convention's golden values
//! (`crates/gdsf-scan/tests/fingerprint.rs`).

use std::path::Path;

/// `fp/cells.py`'s fingerprint in the golden fixture, the same value
/// `crates/gdsf-scan/tests/fingerprint.rs` advances (`CELLS` there): the two
/// copies of the convention's golden drift when only one is updated.
const CELLS: u64 = 17_091_483_018_092_108_343;

#[test]
fn the_scan_carries_the_module_fingerprint() {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../gdsf-scan/tests/fixtures/fingerprint");
    let project = gdsf_project::open(&root).expect("scan");
    let wire = project
        .pcells
        .iter()
        .find(|pcell| pcell.name == "fp.cells.wire")
        .expect("fp.cells.wire");
    assert_eq!(wire.code_hash, CELLS);
}
