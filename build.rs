//! macOS needs `-undefined dynamic_lookup` for a Python extension module: the
//! `extension-module` feature deliberately does not link libpython, so the
//! Python C-API symbols are resolved when the interpreter loads the dylib.
//! `maturin` sets this itself; plain `cargo build` needs it too.

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");
    }
}
