//! `symbols.rs` embeds the crate's `symbols/` with `include_dir!`, which reads the
//! directory at compile time. Without this, adding, removing or renaming a
//! symbol would not rebuild the crate and the embedded library would silently
//! go stale. Cargo scans the directory recursively when a build script asks it
//! to watch it.
fn main() {
    println!("cargo:rerun-if-changed=symbols");
}
