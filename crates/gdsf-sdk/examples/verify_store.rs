//! Report a store's invariant violations.
fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: verify_store <store>");
    let project = gdsf_sdk::Project::open(&path).expect("open");
    let session = project.session().expect("session");
    let found = session.verify().expect("verify");
    println!("{} violation(s)", found.len());
    for invariant in &found {
        println!("  {invariant}");
    }
}
