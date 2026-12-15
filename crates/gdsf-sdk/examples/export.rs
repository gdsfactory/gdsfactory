//! Build a small layout with the SDK and write it out as a GDSII file.
//!
//! ```sh
//! just example gdsf-sdk export
//! ```
//!
//! The SDK creates a store (`.gdsf`); `export_gds` serializes the stored
//! library back to GDS bytes, which we write to a `.gds` file.

use gdsf_sdk::{
    gdsf_types::{Bbox, Boundary, Cell, CellId, Units},
    Element, Project,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir();
    let store = dir.join("gdsf-export.gdsf");
    // The store is a small LMDB directory; start clean so reruns succeed.
    let _ = std::fs::remove_dir_all(&store);

    // Author a single cell containing one 20 x 10 um rectangle on layer 1.
    let project = Project::open(&store)?;
    let mut txn = project.transaction()?;
    txn.set_units(Units::default())?;
    txn.insert_cell(&Cell {
        id: CellId::new(0),
        name: "top".to_owned(),
        timestamps: [0; 12],
        elements: vec![Element::Boundary(Boundary {
            exact: None,
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            xy: vec![0, 0, 20_000, 0, 20_000, 10_000, 0, 10_000, 0, 0],
            props: vec![],
        })],
        ports: vec![],
        info: Default::default(),
        bbox: Bbox::EMPTY,
    })?;
    txn.commit()?;

    // Serialize the stored library to GDSII bytes and write a .gds file.
    let bytes = project.export_gds()?;
    let out = dir.join("gdsf-export.gds");
    std::fs::write(&out, &bytes)?;
    println!("wrote {} bytes to {}", bytes.len(), out.display());
    Ok(())
}
