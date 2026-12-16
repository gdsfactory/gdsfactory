//! Real kfactory `DSchematic` dumps parse.
//!
//! The fixtures under `tests/fixtures/` are `DSchematic.from_pic_yml(...)
//! .model_dump()` dumps of the demo `.pic.yml` documents that kfactory can
//! convert, so the model is checked against what kfactory actually emits
//! (`kcl`, port references, anchors, `unit`, `pins`, `constraints`, …).
//!

use std::fs;
use std::path::{Path, PathBuf};

fn fixtures() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("the fixture folder")
        .map(|entry| entry.expect("a readable entry").path())
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("dsch"))
        .collect();
    files.sort();
    files
}

#[test]
fn the_kfactory_fixtures_parse() {
    let files = fixtures();
    assert_eq!(files.len(), 37, "the kfactory-convertible documents");
    for path in files {
        let text = fs::read_to_string(&path).expect("a readable fixture");
        let schematic: gdsf_dschematic::Schematic = serde_yaml::from_str(&text)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert!(
            !schematic.instances.is_empty(),
            "{}: no instances",
            path.display()
        );
    }
}
