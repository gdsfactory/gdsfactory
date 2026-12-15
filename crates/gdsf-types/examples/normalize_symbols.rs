//! Convert reviewed SVG reference glyphs into the bundled line-art convention.
//! Usage: cargo run -p gdsf-types --example normalize_symbols -- INPUT OUTPUT
use gdsf_types::{
    parse_svg,
    symbol_edit::{import_svg, to_svg},
};
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mut count = 0;
    for entry in std::fs::read_dir(&args[1]).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("svg") {
            continue;
        }
        let source = std::fs::read_to_string(&path).unwrap();
        let mut s = match import_svg(&source) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                continue;
            }
        };
        if path
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("photonflux-")
        {
            s.ports = parse_svg("pins", &source).unwrap().ports;
        } else {
            let (min, max) = s.drawing_bounds().unwrap();
            let scale = 72. / (max[0] - min[0]).max(max[1] - min[1]).max(1.);
            for shape in &mut s.drawing {
                for p in &mut shape.points {
                    for i in 0..2 {
                        p[i] = (p[i] - min[i]) * scale + 4.;
                    }
                }
            }
            s.size = [
                (max[0] - min[0]) * scale + 8.,
                (max[1] - min[1]) * scale + 8.,
            ];
        }
        std::fs::write(
            std::path::Path::new(&args[2]).join(path.file_name().unwrap()),
            to_svg(&s),
        )
        .unwrap();
        count += 1;
    }
    println!("Normalized {count} symbols");
}
