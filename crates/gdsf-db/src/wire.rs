//! How a table host on the web exchanges rows with the page: keys and values as
//! lower-case hex (whose order is the bytes' order), a [`Batch`] as a JSON
//! array of `[table, "key", "value" | null]`, and scanned [`Rows`] as a JSON
//! array of `["key", "value"]`. Hosts and the Python extension both use these,
//! so the page sees one encoding.

use crate::backend::{Batch, Rows};

/// What the page returns for a key it does not hold (hex never contains `-`).
pub const ABSENT: &str = "-";

/// Bytes as lower-case hex.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

/// Hex back to bytes; `None` if it is not hex of whole bytes.
#[must_use]
pub fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    };
    text.as_bytes()
        .chunks(2)
        .map(|pair| Some(digit(pair[0])? << 4 | digit(pair[1])?))
        .collect()
}

/// A page's answer to a `get`: the value, or `None` for [`ABSENT`].
///
/// # Errors
///
/// Returns a message if the answer is neither hex nor [`ABSENT`].
pub fn value(answer: &str) -> Result<Option<Vec<u8>>, String> {
    if answer == ABSENT {
        return Ok(None);
    }
    unhex(answer)
        .map(Some)
        .ok_or_else(|| format!("the page returned a value that is not hex: {answer:.40}"))
}

/// A batch as the JSON the page applies.
#[must_use]
pub fn batch_json(batch: &Batch) -> String {
    let mut out = String::from("[");
    for (index, (table, key, value)) in batch.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('[');
        out.push_str(&table.to_string());
        out.push_str(",\"");
        out.push_str(&hex(key));
        out.push_str("\",");
        match value {
            Some(value) => {
                out.push('"');
                out.push_str(&hex(value));
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push(']');
    }
    out.push(']');
    out
}

/// Rows from the JSON the page returns for a scan: `[["key","value"],...]`.
///
/// # Errors
///
/// Returns a message if it is not that shape.
pub fn rows_from_json(json: &str) -> Result<Rows, String> {
    // Only hex strings, brackets, commas and whitespace occur: no escapes.
    let strings: Vec<&str> = json
        .split('"')
        .enumerate()
        .filter(|(index, _)| index % 2 == 1)
        .map(|(_, text)| text)
        .collect();
    let outside: String = json
        .split('"')
        .enumerate()
        .filter(|(index, _)| index % 2 == 0)
        .map(|(_, text)| text)
        .collect();
    if !strings.len().is_multiple_of(2)
        || !outside
            .chars()
            .all(|character| matches!(character, '[' | ']' | ',') || character.is_whitespace())
    {
        return Err(format!(
            "the page returned rows that are not [[key, value], ...]: {json:.60}"
        ));
    }
    strings
        .chunks(2)
        .map(|pair| match (unhex(pair[0]), unhex(pair[1])) {
            (Some(key), Some(value)) => Ok((key, value)),
            _ => Err(format!(
                "the page returned a row that is not hex: {:.40}",
                pair[0]
            )),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips_and_keeps_the_bytes_order() {
        let bytes = vec![0u8, 1, 0x7f, 0x80, 0xff];
        assert_eq!(hex(&bytes), "00017f80ff");
        assert_eq!(unhex(&hex(&bytes)), Some(bytes));
        assert_eq!(unhex("0"), None);
        assert_eq!(unhex("zz"), None);
        assert!(hex(&[0x10]) < hex(&[0x10, 0x00]) && hex(&[0x10, 0x00]) < hex(&[0x11]));
    }

    #[test]
    fn a_batch_and_rows_cross_as_json() {
        let batch: Batch = vec![(0, b"a".to_vec(), Some(Vec::new())), (7, vec![0xff], None)];
        assert_eq!(batch_json(&batch), r#"[[0,"61",""],[7,"ff",null]]"#);
        let rows = rows_from_json(r#"[["61",""], ["62","ff00"]]"#).unwrap();
        assert_eq!(
            rows,
            vec![(b"a".to_vec(), Vec::new()), (b"b".to_vec(), vec![0xff, 0])]
        );
        assert_eq!(rows_from_json("[]").unwrap(), Vec::new());
        assert!(rows_from_json(r#"[["61"]]"#).is_err());
        assert_eq!(value(ABSENT).unwrap(), None);
        assert_eq!(
            value("").unwrap(),
            Some(Vec::new()),
            "an empty value is not absent"
        );
    }
}
