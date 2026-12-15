//! Rewrites circuit files in the current canonical JSON form.
//!
//! ```sh
//! cargo run -p gdsf-types --example normalize_circuit -- <file>...
//! ```

fn main() {
    for path in std::env::args().skip(1) {
        let path = std::path::Path::new(&path);
        let file = gdsf_types::CircuitFile::load(path).expect("load a circuit file");
        std::fs::write(path, file.to_json().expect("serialize")).expect("write");
        println!("normalized {}", path.display());
    }
}
