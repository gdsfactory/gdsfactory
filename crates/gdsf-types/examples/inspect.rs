//! Read a GDSII layout and print the typed structures `gdsii` hands back.
//!
//! `gdsii` does not build a full in-memory library tree. It streams typed,
//! mostly zero-copy *events* ([`GdsEvent`]) that borrow from the input buffer;
//! assembling them into your own hierarchy is up to you. This example prints
//! those events for a layout.
//!
//! Run without arguments to generate a tiny layout in memory and read it back:
//!
//! ```sh
//! cargo run -p gdsf-types --example inspect
//! ```
//!
//! Or point it at a real file:
//!
//! ```sh
//! cargo run -p gdsf-types --example inspect -- layout.gds
//! ```

use std::process::ExitCode;

use gdsii::parser::{
    Boundary, Element, GdsEvent, GdsParser, LibraryBegin, Path, Property, Sref, StructureBegin,
    Text, XyCoords,
};
use gdsii::writer::GdsWriter;
use gdsii::{GdsPoint, I16, I32};

/// Modification/access timestamps shared by the sample library and structures.
const TIMESTAMPS: [I16; 12] = [
    I16::new(2024),
    I16::new(1),
    I16::new(1),
    I16::new(0),
    I16::new(0),
    I16::new(0),
    I16::new(2024),
    I16::new(1),
    I16::new(1),
    I16::new(0),
    I16::new(0),
    I16::new(0),
];

fn main() -> ExitCode {
    let path = std::env::args().nth(1);

    let (label, data) = match path {
        Some(path) => match std::fs::read(&path) {
            Ok(bytes) => (path, bytes),
            Err(e) => {
                eprintln!("error reading {path}: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => {
            println!("(no file given; generating a sample layout in memory)\n");
            ("<in-memory>".to_owned(), sample_layout())
        }
    };

    println!("=== {label} ({} bytes) ===", data.len());
    inspect(&data);
    ExitCode::SUCCESS
}

/// Builds a small two-cell layout with the `gdsii` writer, returning its bytes.
fn sample_layout() -> Vec<u8> {
    let mut out = Vec::new();
    let mut writer = GdsWriter::new(&mut out);

    let library = LibraryBegin {
        version: 600,
        timestamps: &TIMESTAMPS,
        lib_name: "SAMPLE",
        // 1 database unit = 1 nm.
        db_in_user: 1e-3,
        db_in_meters: 1e-9,
        reflibs: None,
        fonts: None,
        attrtable: None,
        generations: None,
    };
    writer
        .write_event(&GdsEvent::LibraryBegin(library))
        .expect("write library");

    // A leaf cell holding one filled 2um x 2um polygon (layer/datatype 1/0).
    writer
        .write_event(&GdsEvent::StructureBegin(StructureBegin {
            timestamps: &TIMESTAMPS,
            name: "PAD",
        }))
        .expect("write structure PAD");
    writer
        .write_event(&GdsEvent::Element(Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            xy: vec![
                I32::new(0),
                I32::new(0),
                I32::new(2000),
                I32::new(0),
                I32::new(2000),
                I32::new(2000),
                I32::new(0),
                I32::new(2000),
                I32::new(0),
                I32::new(0),
            ]
            .into(),
        })))
        .expect("write boundary");
    writer
        .write_event(&GdsEvent::StructureEnd)
        .expect("end PAD");

    // A top cell that instantiates PAD, adds a wire, and labels it.
    writer
        .write_event(&GdsEvent::StructureBegin(StructureBegin {
            timestamps: &TIMESTAMPS,
            name: "TOP",
        }))
        .expect("write structure TOP");
    writer
        .write_event(&GdsEvent::Element(Element::Sref(Sref {
            elflags: None,
            plex: None,
            sname: "PAD",
            strans: None,
            xy: vec![I32::new(0), I32::new(0)].into(),
        })))
        .expect("write sref");
    writer
        .write_event(&GdsEvent::Element(Element::Path(Path {
            elflags: None,
            plex: None,
            layer: 2,
            datatype: 0,
            pathtype: Some(0),
            width: Some(200),
            bgn_extn: None,
            end_extn: None,
            xy: vec![I32::new(0), I32::new(3000), I32::new(4000), I32::new(3000)].into(),
        })))
        .expect("write path");
    // Properties attach to the preceding element (the path).
    writer
        .write_event(&GdsEvent::Property(Property {
            attr: 1,
            value: "net:VDD",
        }))
        .expect("write property");
    writer
        .write_event(&GdsEvent::Element(Element::Text(Text {
            elflags: None,
            plex: None,
            layer: 3,
            texttype: 0,
            presentation: None,
            pathtype: None,
            width: None,
            strans: None,
            xy: vec![I32::new(0), I32::new(3500)].into(),
            string: "VDD",
        })))
        .expect("write text");
    writer
        .write_event(&GdsEvent::StructureEnd)
        .expect("end TOP");
    writer
        .write_event(&GdsEvent::LibraryEnd)
        .expect("end library");

    out
}

/// Streams the parser's events and prints one line per typed structure.
fn inspect(data: &[u8]) {
    let mut structures = 0usize;

    for (i, event) in GdsParser::new(data).enumerate() {
        let event = match event {
            Ok(event) => event,
            Err(e) => {
                eprintln!("parse error at event {i}: {e}");
                return;
            }
        };

        match event {
            GdsEvent::LibraryBegin(lib) => {
                println!(
                    "library {:?}  version={}  user={:e} m  dbu={:e} m",
                    lib.lib_name, lib.version, lib.db_in_meters, lib.db_in_user,
                );
            }
            GdsEvent::StructureBegin(structure) => {
                structures += 1;
                println!("structure {:?}", structure.name);
            }
            GdsEvent::Element(element) => describe(element),
            GdsEvent::Property(property) => {
                println!("    property #{} = {:?}", property.attr, property.value);
            }
            GdsEvent::StructureEnd => println!("  end structure"),
            GdsEvent::LibraryEnd => {
                println!("end library ({structures} structures)");
            }
        }
    }
}

/// Prints the fields carried by each element variant.
fn describe(element: Element<'_>) {
    match element {
        Element::Boundary(boundary) => println!(
            "    boundary  layer={} datatype={} points={} first={:?}",
            boundary.layer,
            boundary.datatype,
            boundary.xy.num_points(),
            first_point(&boundary.xy),
        ),
        Element::Path(path) => println!(
            "    path      layer={} width={:?} points={} first={:?}",
            path.layer,
            path.width,
            path.xy.num_points(),
            first_point(&path.xy),
        ),
        Element::Sref(sref) => println!(
            "    sref      -> {:?} at {:?}",
            sref.sname,
            first_point(&sref.xy),
        ),
        Element::Aref(aref) => println!(
            "    aref      -> {:?} {}x{} at {:?}",
            aref.sname,
            aref.colrow.0,
            aref.colrow.1,
            first_point(&aref.xy),
        ),
        Element::Text(text) => println!(
            "    text      layer={} {:?} at {:?}",
            text.layer,
            text.string,
            first_point(&text.xy),
        ),
        Element::Node(node) => println!(
            "    node      layer={} points={}",
            node.layer,
            node.xy.num_points(),
        ),
        Element::Box(box_) => println!(
            "    box       layer={} points={}",
            box_.layer,
            box_.xy.num_points(),
        ),
    }
}

/// Decodes the first `(x, y)` pair of an XY coordinate list.
fn first_point(xy: &XyCoords<'_>) -> Option<GdsPoint> {
    GdsPoint::iter_xy(xy).next()
}
