//! Flatten text to polygons and print them, for comparing against gdsfactory.
//!
//! ```sh
//! just example gdsf-fonts render crates/gdsf-fonts/assets/OCRA.ttf a 10
//! ```

use gdsf_fonts::Font;

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: render <font> <text> [size]");
    let text = args.next().unwrap_or_else(|| "a".to_owned());
    let size: f64 = args.next().map(|s| s.parse().unwrap()).unwrap_or(10.0);

    let data = std::fs::read(&path).expect("read font");
    let font = Font::new(data).expect("parse font");
    let glyphs = font.text(&text, size).expect("render");

    println!("{}", glyphs.len());
    for glyph in &glyphs {
        println!("{}", glyph.polygons.len());
        for polygon in &glyph.polygons {
            println!("{}", polygon.len());
            for point in polygon {
                println!("{:.12}\t{:.12}", point[0], point[1]);
            }
        }
    }
}
