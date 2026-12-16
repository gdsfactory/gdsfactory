fn main() {
    let (defs, _) = gdsf_project::scan_materializers("/tmp/proj");
    for d in &defs {
        println!("{} {}", d.name, d.code_hash);
    }
}
