//! Render a layout to a PNG file, headless.
//!
//! ```sh
//! cargo run -p gdsf-render --example render -- layout.gds out.png
//! ```

use gdsf_render::{render, Options};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [path, out] = args.as_slice() else {
        eprintln!("usage: render <layout.gds> <out.png>");
        std::process::exit(2);
    };
    let scene = gdsf_scene::load(path).expect("load layout");
    let png = render(&scene, &Options::default()).expect("render");
    std::fs::write(out, png).expect("write png");
    eprintln!("wrote {out}");
}
