//! Print the QR matrix for `data`, as `.`/`X` rows, for comparing with Python's
//! `qrcode`.
//!
//! ```sh
//! just example gdsf-qr matrix mask01
//! ```

fn main() {
    let data = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "mask01".to_owned());
    for row in gdsf_qr::matrix(&data) {
        println!(
            "{}",
            row.iter()
                .map(|m| if *m { 'X' } else { '.' })
                .collect::<String>()
        );
    }
}
