//! Print a package directory's dependency definitions as JSON.
//!
//! `just wasm-app` runs this over the SDK's `gdsfactory` package and ships the
//! result as the bundle's `gdsf-surface.json`: the browser scan cannot walk the
//! package Pyodide installs, so the built-in library surface is precomputed with
//! the same scanner a native host uses.
//!
//! ```sh
//! cargo run -q -p gdsf-project --example library-surface -- \
//!     python python/gdsfactory gdsfactory
//! ```

use std::path::PathBuf;

use gdsf_project::{scan_package, LibrarySource};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [import_root, pkg_dir, top_name] = args.as_slice() else {
        eprintln!("usage: library-surface <import-root> <pkg-dir> <top-level-name>");
        std::process::exit(2);
    };
    let definitions = scan_package(
        &PathBuf::from(import_root),
        &PathBuf::from(pkg_dir),
        top_name,
        LibrarySource::Builtin,
    );
    println!(
        "{}",
        serde_json::to_string(&definitions).expect("dependency definitions serialize")
    );
}
