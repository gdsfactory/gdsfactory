//! Prints each scanned pcell and cross-section factory with its code
//! fingerprint, one `name hash` per line, to compare with what the Python SDK
//! declared (`just example gdsf-project fingerprints demo`).

fn main() {
    let root = std::env::args().nth(1).unwrap_or_else(|| ".".to_owned());
    let project = match gdsf_project::open(&root) {
        Ok(project) => project,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    for pcell in &project.pcells {
        println!("{} {}", pcell.name, pcell.code_hash);
    }
    for cross in &project.cross_sections {
        println!("{} {}", cross.name, cross.code_hash);
    }
}
