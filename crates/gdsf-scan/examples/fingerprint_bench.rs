//! Times the pieces of a module fingerprint over a project (experiment
//! `exp/rust-fingerprint`): reading, parsing with ruff, hashing, and whole
//! closures from disk, cold and cached.
//!
//! `cargo run --release -p gdsf-scan --example fingerprint_bench -- demo`

use std::time::Instant;

use gdsf_scan::fingerprint::{digest, disk_closure, disk_closure_cached, read_modules, ScanCache};

fn main() {
    let root = std::path::PathBuf::from(std::env::args().nth(1).unwrap_or_else(|| "demo".into()));
    let root = root.canonicalize().expect("root");
    let start = Instant::now();
    let modules = read_modules(&root);
    let read = start.elapsed();
    let bytes: usize = modules.values().map(Vec::len).sum();
    let start = Instant::now();
    let mut statements = 0;
    for content in modules.values() {
        if let Ok(parsed) =
            ruff_python_parser::parse_module(std::str::from_utf8(content).unwrap_or(""))
        {
            statements += parsed.syntax().body.len();
        }
    }
    let parse = start.elapsed();
    let start = Instant::now();
    let mut sum = 0u64;
    for content in modules.values() {
        sum = sum.wrapping_add(digest(content));
    }
    let hash = start.elapsed();
    let starts: Vec<&String> = modules
        .keys()
        .filter(|path| path.starts_with("demo/"))
        .collect();
    let start = Instant::now();
    for path in &starts {
        let _ = disk_closure(&root, path, true);
    }
    let uncached = start.elapsed();
    let mut cache = ScanCache::default();
    let start = Instant::now();
    for path in &starts {
        let _ = disk_closure_cached(&mut cache, &root, path, true);
    }
    let cold = start.elapsed();
    let start = Instant::now();
    for path in &starts {
        let _ = disk_closure_cached(&mut cache, &root, path, true);
    }
    let warm = start.elapsed();
    println!(
        "{} modules, {} KB, {statements} top-level statements (checksum {sum:x})",
        modules.len(),
        bytes / 1024
    );
    println!("read all (walkdir)      {read:>10.2?}");
    println!("parse all (ruff)        {parse:>10.2?}");
    println!("blake2b-64 all          {hash:>10.2?}");
    println!("{} closures, no cache   {uncached:>10.2?}", starts.len());
    println!("{} closures, cold cache {cold:>10.2?}", starts.len());
    println!("{} closures, warm cache {warm:>10.2?}", starts.len());
}
