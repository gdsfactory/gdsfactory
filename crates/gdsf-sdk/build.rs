//! Identifies this build by a hash of the sources and build configuration it
//! compiles from, so a stored result can tell which compiled code produced it.
//! A version string cannot: two builds of one version differ whenever the code
//! or its configuration changed in between.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const ENV_KEYS: &[&str] = &[
    "DEBUG",
    "HOST",
    "OPT_LEVEL",
    "PROFILE",
    "RUSTFLAGS",
    "TARGET",
    "CARGO_ENCODED_RUSTFLAGS",
];

fn collect(dir: &Path, root: &Path, files: &mut Vec<PathBuf>, watched: &mut BTreeSet<PathBuf>) {
    watched.insert(dir.to_path_buf());
    let entries =
        fs::read_dir(dir).unwrap_or_else(|error| panic!("cannot read {}: {error}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap_or_else(|error| panic!("cannot read {}: {error}", dir.display()));
        let path = entry.path();
        if path.is_dir() {
            if matches!(entry.file_name().to_str(), Some("target" | ".git" | ".jj")) {
                continue;
            }
            collect(&path, root, files, watched);
        } else if path.is_file() {
            let relative = path
                .strip_prefix(root)
                .unwrap_or_else(|_| panic!("{} is outside {}", path.display(), root.display()));
            files.push(relative.to_path_buf());
        }
    }
}

fn crate_files(root: &Path, files: &mut Vec<PathBuf>, watched: &mut BTreeSet<PathBuf>) {
    let crates = root.join("crates");
    watched.insert(crates.clone());
    let entries = fs::read_dir(&crates)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", crates.display()));
    for entry in entries {
        let entry =
            entry.unwrap_or_else(|error| panic!("cannot read {}: {error}", crates.display()));
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        watched.insert(path.clone());
        let entries = fs::read_dir(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        for entry in entries {
            let entry =
                entry.unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
            let child = entry.path();
            if child.is_dir() {
                if matches!(
                    entry.file_name().to_str(),
                    Some("target" | "tests" | "benches" | "examples" | ".git" | ".jj")
                ) {
                    continue;
                }
                collect(&child, root, files, watched);
            } else if child.is_file() {
                let relative = child.strip_prefix(root).unwrap_or_else(|_| {
                    panic!("{} is outside {}", child.display(), root.display())
                });
                files.push(relative.to_path_buf());
            }
        }
    }
}

fn main() {
    let manifest = PathBuf::from(
        env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by Cargo"),
    );
    let root = manifest.join("../..");
    let root = fs::canonicalize(&root)
        .unwrap_or_else(|error| panic!("cannot resolve {}: {error}", root.display()));
    for required in ["src", "crates"] {
        let path = root.join(required);
        assert!(path.is_dir(), "{} is missing", path.display());
    }

    let mut files = Vec::new();
    let mut watched = BTreeSet::new();
    collect(&root.join("src"), &root, &mut files, &mut watched);
    crate_files(&root, &mut files, &mut watched);
    for name in [
        "Cargo.toml",
        "Cargo.lock",
        "build.rs",
        "rust-toolchain.toml",
        ".cargo/config.toml",
    ] {
        let path = root.join(name);
        if path.is_file() {
            files.push(PathBuf::from(name));
            watched.insert(path);
        }
    }
    files.sort();
    files.dedup();

    // FNV-1a over the paths, contents and build configuration.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    for file in &files {
        feed(file.to_string_lossy().replace('\\', "/").as_bytes());
        feed(&[0]);
        let bytes = fs::read(root.join(file))
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", root.join(file).display()));
        feed(&(bytes.len() as u64).to_le_bytes());
        feed(&bytes);
    }

    let mut config: Vec<(String, String)> = ENV_KEYS
        .iter()
        .filter_map(|key| env::var(key).ok().map(|value| ((*key).to_owned(), value)))
        .collect();
    for (key, value) in env::vars() {
        if key.starts_with("CARGO_FEATURE_") || key.starts_with("CARGO_CFG_") {
            config.push((key, value));
        }
    }
    config.sort();
    config.dedup();
    for (key, value) in &config {
        feed(b"env\0");
        feed(key.as_bytes());
        feed(&[0]);
        feed(value.as_bytes());
        feed(&[0]);
    }
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let version = Command::new(&rustc)
        .args(["--version", "--verbose"])
        .output()
        .unwrap_or_else(|error| panic!("cannot run {}: {error}", rustc.to_string_lossy()));
    assert!(
        version.status.success(),
        "{} --version failed",
        rustc.to_string_lossy()
    );
    feed(b"rustc\0");
    feed(&version.stdout);

    for path in &watched {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    for key in ENV_KEYS {
        println!("cargo:rerun-if-env-changed={key}");
    }
    for (key, _) in &config {
        if key.starts_with("CARGO_FEATURE_") || key.starts_with("CARGO_CFG_") {
            println!("cargo:rerun-if-env-changed={key}");
        }
    }
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rustc-env=GDSF_BUILD_ID={hash:016x}");
}
