# `gdsf-qr` crate

Path: `crates/gdsf-qr`. A UI-free library (`gdsf_qr`).

QR codes as a module matrix, in pure Rust. It reproduces Python's
`qrcode` library on its defaults — `ERROR_CORRECT_M`, automatic version,
automatic mask, `optimize=20` — so the demo's `qrcode` cell needs no `qrcode`
package (a demo cell may use only `gdsfactory` and `numpy`, and the web build runs
under Pyodide, which does not ship it). It holds no geometry, layers or store;
the caller turns modules into pixels.

## Dependencies

- `qrcodegen` — Project Nayuki's pure-Rust QR encoder: version selection, data
  encoding, error correction and module placement. Nothing else.

## API

`matrix(data) -> Vec<Vec<bool>>` — the QR modules as `matrix[y][x]`, `true`
dark, **including the 4-module quiet-zone border**, exactly as Python
`qrcode.QRCode.get_matrix()` returns it (so a caller's `(row, column)` index is
the same one gdsfactory uses).

## Matching Python `qrcode`

`qrcodegen` already matches Python on the version, data, error correction and
placement for a given mask. Two things are Python's own and are ported here:

- **Chunking** (`chunks`, Python's `optimal_data_chunks(data, minimum=20)`): a
  string of at most 20 bytes is one segment in its best whole-string mode
  (numeric if all digits, alphanumeric if all in
  `0-9A-Z $%*+-./:`, else byte); a longer string splits at the leftmost longest
  runs of at least 20 digits (then alphanumerics), the rest byte mode.
- **Mask choice** (`lost_point`, Python's `util.lost_point`): score each of the
  eight masks with the four ISO/IEC 18004 penalty rules — including Python's
  Horspool skip in rule 3 — on the matrix with the format information (and, for
  version >= 7, the version information) blanked, and keep the first minimum.

## Not implemented

- Error-correction levels other than the default `M`, a fixed version, a fixed
  mask, and Python's `optimize` cutoffs other than the default 20 are not
  exposed.
- Python `qrcode`'s `box_size`/`border`/`image_factory`: the matrix is returned;
  a caller decides the pixels and the border is the fixed four modules.

## Example

```sh
cargo run -p gdsf-qr --example matrix -- mask01
```

prints the matrix as `.`/`X` rows.

## Tests

Unit tests cover the demo's default (`mask01`) against Python `qrcode`'s exact
`get_matrix()` output, and the 4-module border. The example was checked against
Python `qrcode` for short, long and random strings.
