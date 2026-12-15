//! Test helper binary: open a store, report the cell count, wait for a line on
//! standard input, then report the count again. Used by `tests/store.rs` to
//! verify that a reader in a separate process keeps its snapshot while another
//! process commits.

use std::io::{BufRead, Write};

use gdsf_db::Store;

fn main() {
    let path = std::env::args().nth(1).expect("usage: store_probe <path>");
    let store = Store::open(&path).expect("open store");
    let session = store.read().expect("read session");

    println!("{}", session.cell_count().expect("count"));
    std::io::stdout().flush().expect("flush");

    let mut line = String::new();
    std::io::stdin()
        .lock()
        .read_line(&mut line)
        .expect("read line");

    // The snapshot must be unchanged even though the parent committed.
    println!("{}", session.cell_count().expect("count"));
    println!("{}", session.cell("b").expect("read b").is_some());
    std::io::stdout().flush().expect("flush");
}
