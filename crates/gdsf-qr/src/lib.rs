//! QR codes as a module matrix, matching Python's `qrcode` library.
//!
//! The demo's `qrcode` cell needs the `qrcode` package, which cannot live in a
//! demo cell (only `gdsfactory` and `numpy`) or under Pyodide.
//! This crate reproduces that library's default output in pure Rust: the
//! version, data encoding, error correction and module placement come from
//! `qrcodegen`, and the two things Python does differently are ported here —
//! [`chunks`] (its `optimal_data_chunks`) and the mask choice ([`lost_point`],
//! its penalty heuristic). The result is the same matrix, module for module.
//!

use qrcodegen::{Mask, QrCode, QrCodeEcc, QrSegment, Version};

/// The QR "alphanumeric" character set, from ISO/IEC 18004, as Python's
/// `qrcode.util.ALPHA_NUM`.
const ALPHANUM: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:";

/// Python `qrcode.QRCode.add_data`'s default `optimize` minimum: a run shorter
/// than this is not split into a more compact mode.
const MINIMUM: usize = 20;

/// The QR modules as `matrix[y][x]`, including the 4-module quiet-zone border,
/// exactly as Python's `qrcode.QRCode.get_matrix()` returns it. `true` is dark.
#[must_use]
pub fn matrix(data: &str) -> Vec<Vec<bool>> {
    let segments = chunks(data);
    let mut best: Option<(i64, Vec<Vec<bool>>)> = None;
    for mask in 0..8u8 {
        let qr = QrCode::encode_segments_advanced(
            &segments,
            QrCodeEcc::Medium,
            Version::MIN,
            Version::MAX,
            Some(Mask::new(mask)),
            false,
        )
        .expect("data fits the largest version");
        let modules = to_modules(&qr);
        let mut scored = modules.clone();
        blank(&mut scored);
        let points = lost_point(&scored);
        // Python keeps the first mask on a tie (`if i == 0 or min > lost`).
        if best
            .as_ref()
            .is_none_or(|(best_points, _)| points < *best_points)
        {
            best = Some((points, modules));
        }
    }
    let modules = best.expect("eight masks").1;
    with_border(&modules, 4)
}

/// The `count x count` module matrix without a border, from `QrCode`'s
/// column-major accessor.
fn to_modules(qr: &QrCode) -> Vec<Vec<bool>> {
    let n = qr.size();
    (0..n)
        .map(|y| (0..n).map(|x| qr.get_module(x, y)).collect())
        .collect()
}

/// Add a `quiet`-module `false` border, as `qrcode`'s `get_matrix` does.
fn with_border(modules: &[Vec<bool>], quiet: usize) -> Vec<Vec<bool>> {
    let n = modules.len() + 2 * quiet;
    (0..n)
        .map(|y| {
            (0..n)
                .map(|x| {
                    y.checked_sub(quiet)
                        .and_then(|y| x.checked_sub(quiet).map(|x| (y, x)))
                        .and_then(|(y, x)| modules.get(y).and_then(|row| row.get(x)).copied())
                        .unwrap_or(false)
                })
                .collect()
        })
        .collect()
}

/// Python's `optimal_data_chunks(data, minimum=20)`: split `data` into the same
/// QR segments the `qrcode` library uses. A string of at most `minimum` bytes
/// is one segment in its best whole-string mode; a longer one splits at runs of
/// at least `minimum` digits (numeric) or alphanumerics, the rest byte mode.
fn chunks(data: &str) -> Vec<QrSegment> {
    let data = data.as_bytes();
    let anchored = data.len() <= MINIMUM;
    let mut segments = Vec::new();
    for (numeric, chunk) in split(data, anchored, true) {
        if numeric {
            segments.push(QrSegment::make_numeric(text(&chunk)));
        } else {
            for (alphanumeric, sub) in split(&chunk, anchored, false) {
                segments.push(if alphanumeric {
                    QrSegment::make_alphanumeric(text(&sub))
                } else {
                    QrSegment::make_bytes(&sub)
                });
            }
        }
    }
    segments
}

/// `chunk` as `&str`; numeric and alphanumeric chunks are ASCII by construction.
fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).expect("numeric/alphanumeric chunk is ASCII")
}

/// Python's `_optimal_split`: the leftmost longest run of `numeric` digits (or
/// alphanumerics) of at least `minimum`, when not `anchored`; when `anchored`,
/// only the whole slice. Everything else is a `false` chunk.
fn split(data: &[u8], anchored: bool, numeric: bool) -> Vec<(bool, Vec<u8>)> {
    let mut out = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let Some((start, end)) = find(rest, anchored, numeric) else {
            break;
        };
        if start > 0 {
            out.push((false, rest[..start].to_vec()));
        }
        out.push((true, rest[start..end].to_vec()));
        rest = &rest[end..];
    }
    if !rest.is_empty() {
        out.push((false, rest.to_vec()));
    }
    out
}

/// The first match of Python's `^\d+$`/`^\w+$` (anchored) or `\d{20,}`/
/// `\w{20,}` (not): a `(start, end)` byte range.
fn find(data: &[u8], anchored: bool, numeric: bool) -> Option<(usize, usize)> {
    let matches = |byte: u8| {
        if numeric {
            byte.is_ascii_digit()
        } else {
            ALPHANUM.contains(&byte)
        }
    };
    if anchored {
        return (!data.is_empty() && data.iter().all(|byte| matches(*byte)))
            .then_some((0, data.len()));
    }
    let mut i = 0;
    while i < data.len() {
        if matches(data[i]) {
            let start = i;
            while i < data.len() && matches(data[i]) {
                i += 1;
            }
            if i - start >= MINIMUM {
                return Some((start, i));
            }
        } else {
            i += 1;
        }
    }
    None
}

/// Blank the format and version information, as Python's `makeImpl(test=True)`
/// does before scoring, so [`lost_point`] sees the same modules.
fn blank(modules: &mut [Vec<bool>]) {
    let count = modules.len() as i32;
    for (r, c) in blank_positions(count) {
        modules[r as usize][c as usize] = false;
    }
}

/// The format-information cells and, for version >= 7, the version-information
/// cells, following `qrcode`'s `setup_type_info`/`setup_type_number`.
fn blank_positions(count: i32) -> Vec<(i32, i32)> {
    let mut positions = Vec::new();
    for i in 0..15 {
        let (r, c) = if i < 6 {
            (i, 8)
        } else if i < 8 {
            (i + 1, 8)
        } else {
            (count - 15 + i, 8)
        };
        positions.push((r, c));
        let (r, c) = if i < 8 {
            (8, count - i - 1)
        } else if i < 9 {
            (8, 15 - i)
        } else {
            (8, 14 - i)
        };
        positions.push((r, c));
    }
    positions.push((count - 8, 8));
    if count >= 45 {
        let base = count - 11;
        for i in 0..18 {
            positions.push((i / 3, i % 3 + base));
            positions.push((i % 3 + base, i / 3));
        }
    }
    positions
}

/// Python's `util.lost_point`: the four ISO/IEC 18004 penalty rules, on the
/// borderless matrix with the format information blanked.
fn lost_point(modules: &[Vec<bool>]) -> i64 {
    level1(modules) + level2(modules) + level3(modules) + level4(modules)
}

/// Rule 1: runs of five or more, each run of length `n` costing `n - 2`.
fn level1(modules: &[Vec<bool>]) -> i64 {
    let n = modules.len();
    let mut container = vec![0i64; n + 1];
    for row in modules {
        let mut previous = row[0];
        let mut length = 0;
        for &module in row {
            if module == previous {
                length += 1;
            } else {
                if length >= 5 {
                    container[length] += 1;
                }
                length = 1;
                previous = module;
            }
        }
        if length >= 5 {
            container[length] += 1;
        }
    }
    for col in 0..n {
        let mut previous = modules[0][col];
        let mut length = 0;
        for row in modules {
            if row[col] == previous {
                length += 1;
            } else {
                if length >= 5 {
                    container[length] += 1;
                }
                length = 1;
                previous = row[col];
            }
        }
        if length >= 5 {
            container[length] += 1;
        }
    }
    (5..=n)
        .map(|length| container[length] * (length as i64 - 2))
        .sum()
}

/// Rule 2: every 2x2 block of one colour costs 3, with Python's skip of the
/// block after a mismatched top-right.
fn level2(modules: &[Vec<bool>]) -> i64 {
    let n = modules.len();
    let mut points = 0;
    for row in 0..n - 1 {
        let mut col = 0;
        while col < n - 1 {
            let top_right = modules[row][col + 1];
            if top_right != modules[row + 1][col + 1] {
                col += 2;
            } else if top_right != modules[row][col] || top_right != modules[row + 1][col] {
                col += 1;
            } else {
                points += 3;
                col += 1;
            }
        }
    }
    points
}

/// Rule 3: the 1:1:3:1:1 finder-like pattern with a four-module light margin,
/// in rows and columns, with Python's Horspool skip.
fn level3(modules: &[Vec<bool>]) -> i64 {
    let n = modules.len();
    let mut points = 0;
    for row in modules {
        let mut col = 0;
        while col < n.saturating_sub(10) {
            let at = |k: usize| row[col + k];
            if !at(1)
                && at(4)
                && !at(5)
                && at(6)
                && !at(9)
                && ((at(0) && at(2) && at(3) && !at(7) && !at(8) && !at(10))
                    || (!at(0) && !at(2) && !at(3) && at(7) && at(8) && at(10)))
            {
                points += 40;
            }
            col += if at(10) { 2 } else { 1 };
        }
    }
    // Columns: the same check down each column. `col` indexes every row, so
    // the range loop is clearer than an iterator over the rows.
    #[allow(clippy::needless_range_loop)]
    for col in 0..n {
        let mut row = 0;
        while row < n.saturating_sub(10) {
            let at = |k: usize| modules[row + k][col];
            if !at(1)
                && at(4)
                && !at(5)
                && at(6)
                && !at(9)
                && ((at(0) && at(2) && at(3) && !at(7) && !at(8) && !at(10))
                    || (!at(0) && !at(2) && !at(3) && at(7) && at(8) && at(10)))
            {
                points += 40;
            }
            row += if at(10) { 2 } else { 1 };
        }
    }
    points
}

/// Rule 4: each 5% the dark proportion departs from 50% costs 10.
fn level4(modules: &[Vec<bool>]) -> i64 {
    let n = modules.len();
    let dark = modules.iter().flatten().filter(|module| **module).count();
    let percent = dark as f64 / (n * n) as f64;
    let rating = ((percent * 100.0 - 50.0).abs() / 5.0) as i64;
    rating * 10
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Python `qrcode`'s `QRCode().add_data("mask01").get_matrix()`, the demo's
    /// default, with its 4-module border.
    const MASK01: &[&str] = &[
        ".............................",
        ".............................",
        ".............................",
        ".............................",
        "....XXXXXXX..X....XXXXXXX....",
        "....X.....X.X.XX..X.....X....",
        "....X.XXX.X...XX..X.XXX.X....",
        "....X.XXX.X..X.XX.X.XXX.X....",
        "....X.XXX.X.X.XXX.X.XXX.X....",
        "....X.....X...XX..X.....X....",
        "....XXXXXXX.X.X.X.XXXXXXX....",
        ".............X...............",
        "....X.X.X.X.....X...X..X.....",
        "....XXX.XX.X..XX.X.X.X.XX....",
        "......XXXXXX...X.XXX.XXXX....",
        "....X.X....X..XXXX.XX........",
        "....X.X.XXXXXXXX.XXX.X.X.....",
        "............XX....XX.X.XX....",
        "....XXXXXXX...X.X...XX.XX....",
        "....X.....X...X...X....XX....",
        "....X.XXX.X.X.X.X.X.X..XX....",
        "....X.XXX.X..XXX.X..XXXX.....",
        "....X.XXX.X.X..X.XX.XX..X....",
        "....X.....X..X.XXX.X.X.X.....",
        "....XXXXXXX.XXXX.XX.XX.XX....",
        ".............................",
        ".............................",
        ".............................",
        ".............................",
    ];

    #[test]
    fn mask01_matches_python_qrcode() {
        let got = matrix("mask01");
        let want: Vec<Vec<bool>> = MASK01
            .iter()
            .map(|row| row.chars().map(|c| c == 'X').collect())
            .collect();
        assert_eq!(got, want);
    }

    #[test]
    fn matrix_has_a_four_module_border() {
        let got = matrix("mask01");
        assert_eq!(got.len(), 29);
        for row in &got {
            assert_eq!(row.len(), 29);
        }
        for i in 0..4 {
            assert!(got[i].iter().all(|m| !m));
            assert!(got[28 - i].iter().all(|m| !m));
        }
    }
}
