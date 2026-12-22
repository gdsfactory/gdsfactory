//! KLayout's `$$$CONTEXT_INFO$$$` metadata grammar, reimplemented clean-room.
//!
//! GDSII has no property on a *structure*, so KLayout carries layout and
//! structure metadata in a magic structure named `$$$CONTEXT_INFO$$$`: a
//! `BOUNDARY` of layout-level entries and one `SREF` per structure, each with
//! `META('<key>')=<value>` properties. A value is a small, nested, typed
//! document, not free text:
//!
//! ```text
//! 'text'                       a string
//! #<int>  ##<float>            a number (`#l` prefixes an index)
//! nil  true  false
//! {'key'=>value, …}            a map
//! (value, …)                   a list
//! [trans:r<angle> <x>,<y>]     a reference transform
//! [layer:<name> (<l>/<d>)]     a layer atom
//! [layer:<l>/<d>]              an unnamed layer atom (its name empty)
//! ```
//!
//! This module is the grammar *alone*: [`parse_property`] and
//! [`serialize_property`] are inverses over [`MetaValue`], so what gdsfactory10 reads
//! it can write and vice versa. A runtime value the model does not name is
//! kept as [`MetaValue::Raw`], so a foreign entry round-trips unchanged. The
//! grammar was characterised from GDS files gdsfactory/KLayout produce, never
//! from KLayout source (which the repository bans reading).
//!

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::definition::{ParamValue, Params};
use crate::info::InfoValue;

/// The prefix of a context-cell property value, `META('key')=…`.
pub const PREFIX: &str = "META(";

/// KLayout's magic structure that carries layout and per-structure metadata:
/// GDSII has no property on a structure, so it lives here, one `SREF` per
/// structure with `META('<key>')=<value>` properties.
///
pub const CONTEXT_CELL: &str = "$$$CONTEXT_INFO$$$";

/// The `info` a structure carries, as KLayout names it.
pub const INFO_KEY: &str = "kfactory:info";

/// The frozen settings that created a structure, as kfactory names them.
pub const SETTINGS_KEY: &str = "kfactory:settings";

/// One value in KLayout's metadata grammar.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    /// `nil`.
    Nil,
    /// `true` or `false`.
    Bool(bool),
    /// `#<int>`.
    Int(i64),
    /// `#l<int>`, an index (a port index in a `kfactory:pins` entry).
    Index(i64),
    /// `##<float>`.
    Float(f64),
    /// `'text'`.
    Text(String),
    /// `(value, …)`.
    List(Vec<MetaValue>),
    /// `{'key'=>value, …}`, keys ordered so a value is stable.
    Map(BTreeMap<String, MetaValue>),
    /// `[trans:r<angle> <x>,<y>]`: an integer transform, a quarter turn.
    Transform {
        /// A reflection (`m`) rather than a rotation (`r`).
        mirror: bool,
        /// Rotation in degrees, or the mirror axis (half the turn).
        angle: i64,
        /// The x displacement, in database units.
        x: i64,
        /// The y displacement, in database units.
        y: i64,
    },
    /// `[dcplxtrans:r<angle> *<mag> <x>,<y>]`: a complex transform, for a
    /// non-orthogonal angle or a magnification. KLayout reads a plain `trans`
    /// as an integer `Trans` (quarter turns only), so anything else is written
    /// here, as gdsfactory does.
    DcplxTransform {
        /// A reflection (`m`) rather than a rotation (`r`).
        mirror: bool,
        /// Rotation or mirror axis in degrees, including fractional angles.
        angle: f64,
        /// The magnification.
        mag: f64,
        /// The x displacement.
        x: f64,
        /// The y displacement.
        y: f64,
    },
    /// `[layer:<name> (<layer>/<datatype>)]`, or `[layer:<layer>/<datatype>]`
    /// for an unnamed layer (`name` empty).
    Layer {
        /// The layer's name.
        name: String,
        /// The layer number.
        layer: i16,
        /// The datatype number.
        datatype: i16,
    },
    /// A value the model does not name, kept verbatim so it round-trips.
    Raw(String),
}

impl MetaValue {
    /// This value as an [`InfoValue`], when it maps onto one: `nil`, a bool,
    /// an integer or float, a string, or a list or map of those. A transform,
    /// a layer or a raw value is `None`.
    #[must_use]
    pub fn to_info(&self) -> Option<InfoValue> {
        match self {
            MetaValue::Nil => Some(InfoValue::Null),
            MetaValue::Bool(value) => Some(InfoValue::Bool(*value)),
            MetaValue::Int(value) => Some(InfoValue::Int(*value)),
            MetaValue::Index(value) => Some(InfoValue::Int(*value)),
            MetaValue::Float(value) => InfoValue::canonical_float(*value),
            MetaValue::Text(value) => Some(InfoValue::String(value.clone())),
            MetaValue::List(items) => items
                .iter()
                .map(MetaValue::to_info)
                .collect::<Option<Vec<_>>>()
                .map(InfoValue::List),
            MetaValue::Map(entries) => entries
                .iter()
                .map(|(key, value)| Some((key.clone(), value.to_info()?)))
                .collect::<Option<BTreeMap<_, _>>>()
                .map(InfoValue::Map),
            MetaValue::Transform { .. }
            | MetaValue::DcplxTransform { .. }
            | MetaValue::Layer { .. }
            | MetaValue::Raw(_) => None,
        }
    }
}

impl From<&InfoValue> for MetaValue {
    fn from(value: &InfoValue) -> Self {
        match value {
            InfoValue::Null => MetaValue::Nil,
            InfoValue::Bool(value) => MetaValue::Bool(*value),
            InfoValue::Int(value) => MetaValue::Int(*value),
            InfoValue::Float(value) => MetaValue::Float(*value),
            InfoValue::String(value) => MetaValue::Text(value.clone()),
            InfoValue::List(items) => MetaValue::List(items.iter().map(MetaValue::from).collect()),
            InfoValue::Map(entries) => MetaValue::Map(
                entries
                    .iter()
                    .map(|(key, value)| (key.clone(), MetaValue::from(value)))
                    .collect(),
            ),
        }
    }
}

impl From<&ParamValue> for MetaValue {
    fn from(value: &ParamValue) -> Self {
        match value {
            // An unset parameter round-trips as KLayout's `nil`.
            //
            ParamValue::None => MetaValue::Nil,
            ParamValue::Int(value) => MetaValue::Int(*value),
            ParamValue::Float(value) => MetaValue::Float(*value),
            ParamValue::Str(value) => MetaValue::Text(value.clone()),
            ParamValue::Bool(value) => MetaValue::Bool(*value),
            ParamValue::Sequence(items) => {
                MetaValue::List(items.iter().map(MetaValue::from).collect())
            }
            ParamValue::Map(map) => MetaValue::Map(
                map.iter()
                    .map(|(key, value)| (key.clone(), MetaValue::from(value)))
                    .collect(),
            ),
            ParamValue::CrossSection(reference) | ParamValue::Cell(reference) => {
                MetaValue::Map(BTreeMap::from([
                    (
                        "definition".to_owned(),
                        MetaValue::Text(reference.definition.clone()),
                    ),
                    ("params".to_owned(), MetaValue::from(&reference.params)),
                ]))
            }
        }
    }
}

impl From<&Params> for MetaValue {
    fn from(params: &Params) -> Self {
        MetaValue::Map(
            params
                .iter()
                .map(|(name, value)| (name.to_owned(), MetaValue::from(value)))
                .collect(),
        )
    }
}

/// A grammar error, with the byte offset it was found at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetaError {
    /// What went wrong.
    pub message: String,
    /// The byte offset in the parsed text.
    pub offset: usize,
}

impl std::fmt::Display for MetaError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{} (at offset {})", self.message, self.offset)
    }
}

impl std::error::Error for MetaError {}

/// Parses one context-cell property, `META('<key>')=<value>`, into its key and
/// value. A trailing NUL (GDS pads a `PROPVALUE`) and surrounding whitespace
/// are ignored.
///
/// # Errors
///
/// Returns [`MetaError`] if the text is not a `META('…')=…` property or its
/// value is malformed.
pub fn parse_property(text: &str) -> Result<(String, MetaValue), MetaError> {
    let (key, value) = parse_property_borrowed(text)?;
    Ok((key.into_owned(), value))
}

/// [`parse_property`] with a key borrowed from `text` when it has no escapes.
pub(crate) fn parse_property_borrowed<'a>(
    text: &'a str,
) -> Result<(Cow<'a, str>, MetaValue), MetaError> {
    let text = text.trim_end_matches('\0');
    let mut parser = Parser::new(text);
    parser.skip_whitespace();
    if !parser.consume(PREFIX) {
        return Err(parser.error("expected `META(`"));
    }
    let key = parser.parse_text_cow()?;
    parser.skip_whitespace();
    if !parser.consume(")=") {
        return Err(parser.error("expected `)=` after the key"));
    }
    let value = parser.parse_value()?;
    Ok((key, value))
}

/// Writes one context-cell property from its key and value. The inverse of
/// [`parse_property`].
#[must_use]
pub fn serialize_property(key: &str, value: &MetaValue) -> String {
    let mut out = String::new();
    out.push_str(PREFIX);
    write_quoted(&mut out, key).unwrap();
    out.push_str(")=");
    write_value(&mut out, value).unwrap();
    out
}

/// KLayout context properties are ASCII. Quote UTF-8 bytewise, including
/// nested map keys, so a user's apostrophe cannot terminate a port entry.
fn write_quoted(out: &mut String, text: &str) -> std::fmt::Result {
    out.push('\'');
    for byte in text.bytes() {
        match byte {
            b'\'' => out.push_str("\\'"),
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b' '..=b'~' => out.push(char::from(byte)),
            _ => {
                // Three octal digits covering the byte, leading zeros included.
                out.push('\\');
                out.push(char::from(b'0' + (byte >> 6)));
                out.push(char::from(b'0' + ((byte >> 3) & 7)));
                out.push(char::from(b'0' + (byte & 7)));
            }
        }
    }
    out.push('\'');
    Ok(())
}

/// Parses a value alone (no `META(…)` wrapper).
///
/// # Errors
///
/// Returns [`MetaError`] if the text is malformed.
pub fn parse_value(text: &str) -> Result<MetaValue, MetaError> {
    let mut parser = Parser::new(text.trim_end_matches('\0'));
    parser.parse_value()
}

/// Writes a value in the grammar.
#[must_use]
pub fn serialize_value(value: &MetaValue) -> String {
    let mut out = String::new();
    write_value(&mut out, value).unwrap();
    out
}

fn write_value(out: &mut String, value: &MetaValue) -> std::fmt::Result {
    match value {
        MetaValue::Nil => out.push_str("nil"),
        MetaValue::Bool(true) => out.push_str("true"),
        MetaValue::Bool(false) => out.push_str("false"),
        MetaValue::Int(number) => write!(out, "#{number}")?,
        MetaValue::Index(number) => write!(out, "#l{number}")?,
        MetaValue::Float(number) => write!(out, "##{number}")?,
        MetaValue::Text(text) => write_quoted(out, text)?,
        MetaValue::List(items) => {
            out.push('(');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_value(out, item)?;
            }
            out.push(')');
        }
        MetaValue::Map(entries) => {
            out.push('{');
            for (index, (key, value)) in entries.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_quoted(out, key)?;
                out.push_str("=>");
                write_value(out, value)?;
            }
            out.push('}');
        }
        MetaValue::Transform {
            mirror,
            angle,
            x,
            y,
        } => {
            let kind = if *mirror { 'm' } else { 'r' };
            write!(out, "[trans:{kind}{angle} {x},{y}]")?;
        }
        MetaValue::DcplxTransform {
            mirror,
            angle,
            mag,
            x,
            y,
        } => {
            let kind = if *mirror { 'm' } else { 'r' };
            write!(out, "[dcplxtrans:{kind}{angle} *{mag} {x},{y}]")?;
        }
        MetaValue::Layer {
            name,
            layer,
            datatype,
        } if name.is_empty() => write!(out, "[layer:{layer}/{datatype}]")?,
        MetaValue::Layer {
            name,
            layer,
            datatype,
        } => write!(out, "[layer:{name} ({layer}/{datatype})]")?,
        MetaValue::Raw(text) => out.push_str(text),
    }
    Ok(())
}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str) -> Self {
        Parser {
            bytes: text.as_bytes(),
            position: 0,
        }
    }

    fn error(&self, message: &str) -> MetaError {
        MetaError {
            message: message.to_owned(),
            offset: self.position,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.position += 1;
        }
    }

    fn consume(&mut self, literal: &str) -> bool {
        if self.bytes[self.position..].starts_with(literal.as_bytes()) {
            self.position += literal.len();
            true
        } else {
            false
        }
    }

    fn parse_value(&mut self) -> Result<MetaValue, MetaError> {
        self.skip_whitespace();
        match self.peek() {
            Some(b'\'') => Ok(MetaValue::Text(self.parse_text()?)),
            Some(b'#') => self.parse_number(),
            Some(b'{') => self.parse_map(),
            Some(b'(') => self.parse_list(),
            Some(b'[') => self.parse_atom(),
            Some(b'n') if self.consume("nil") => Ok(MetaValue::Nil),
            Some(b't') if self.consume("true") => Ok(MetaValue::Bool(true)),
            Some(b'f') if self.consume("false") => Ok(MetaValue::Bool(false)),
            Some(_) => Ok(MetaValue::Raw(self.parse_raw())),
            None => Err(self.error("expected a value")),
        }
    }

    /// Decode escaped delimiters and octal UTF-8 bytes before validating text.
    fn parse_text(&mut self) -> Result<String, MetaError> {
        Ok(self.parse_text_cow()?.into_owned())
    }

    fn parse_text_cow(&mut self) -> Result<Cow<'a, str>, MetaError> {
        if !self.consume("'") {
            return Err(self.error("expected a quote"));
        }
        let start = self.position;
        let mut end = start;
        while let Some(&byte) = self.bytes.get(end) {
            match byte {
                b'\'' => {
                    let text = std::str::from_utf8(&self.bytes[start..end])
                        .map_err(|_| self.error("a string is not UTF-8"))?;
                    self.position = end + 1;
                    return Ok(Cow::Borrowed(text));
                }
                b'\\' => break,
                _ => end += 1,
            }
        }
        if end == self.bytes.len() {
            return Err(self.error("unterminated string"));
        }
        self.position = start;
        let mut text = Vec::new();
        while let Some(byte) = self.peek() {
            self.position += 1;
            match byte {
                b'\'' => {
                    return String::from_utf8(text)
                        .map(Cow::Owned)
                        .map_err(|_| self.error("a string is not UTF-8"))
                }
                b'\\' => {
                    let escape = self.peek().ok_or_else(|| self.error("unfinished escape"))?;
                    self.position += 1;
                    text.push(match escape {
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'0'..=b'7' => {
                            let mut value = u16::from(escape - b'0');
                            for _ in 0..2 {
                                let Some(digit @ b'0'..=b'7') = self.peek() else {
                                    break;
                                };
                                self.position += 1;
                                value = value * 8 + u16::from(digit - b'0');
                            }
                            u8::try_from(value).map_err(|_| self.error("invalid octal byte"))?
                        }
                        other => other,
                    });
                }
                other => text.push(other),
            }
        }
        Err(self.error("unterminated string"))
    }

    /// `#<int>`, `#l<int>` (an index) or `##<float>`.
    fn parse_number(&mut self) -> Result<MetaValue, MetaError> {
        if !self.consume("#") {
            return Err(self.error("expected a `#`"));
        }
        if self.consume("#") {
            let text = self.take_number();
            let number: f64 = text.parse().map_err(|_| self.error("a malformed float"))?;
            return Ok(MetaValue::Float(number));
        }
        if self.consume("l") {
            let text = self.take_number();
            let number: i64 = text.parse().map_err(|_| self.error("a malformed index"))?;
            return Ok(MetaValue::Index(number));
        }
        let text = self.take_number();
        let number: i64 = text
            .parse()
            .map_err(|_| self.error("a malformed integer"))?;
        Ok(MetaValue::Int(number))
    }

    /// The digits of a number: `[-+0-9.eE]`.
    fn take_number(&mut self) -> &'a str {
        let start = self.position;
        while self.peek().is_some_and(|byte| {
            byte.is_ascii_digit() || matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E')
        }) {
            self.position += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.position]).unwrap_or_default()
    }

    /// `{'key'=>value, …}` (or `{}`).
    fn parse_map(&mut self) -> Result<MetaValue, MetaError> {
        self.consume("{");
        let mut entries = BTreeMap::new();
        self.skip_whitespace();
        if self.consume("}") {
            return Ok(MetaValue::Map(entries));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_text()?;
            self.skip_whitespace();
            if !self.consume("=>") {
                return Err(self.error("expected `=>`"));
            }
            let value = self.parse_value()?;
            entries.insert(key, value);
            self.skip_whitespace();
            if self.consume(",") {
                continue;
            }
            if self.consume("}") {
                return Ok(MetaValue::Map(entries));
            }
            return Err(self.error("expected `,` or `}`"));
        }
    }

    /// `(value, …)` (or `()`).
    fn parse_list(&mut self) -> Result<MetaValue, MetaError> {
        self.consume("(");
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.consume(")") {
            return Ok(MetaValue::List(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_whitespace();
            if self.consume(",") {
                continue;
            }
            if self.consume(")") {
                return Ok(MetaValue::List(items));
            }
            return Err(self.error("expected `,` or `)`"));
        }
    }

    /// The angle after `m` specifies a mirror axis, not a rotation.
    fn parse_transform_angle<T: std::str::FromStr>(&mut self) -> Result<(bool, T, f64), MetaError> {
        let mirror = self.consume("m");
        if !mirror && !self.consume("r") {
            return Err(self.error("expected `r` or `m` in a transform"));
        }
        let angle: T = self
            .take_number()
            .parse()
            .map_err(|_| self.error("a malformed transform angle"))?;
        self.skip_whitespace();
        let mag = if self.consume("*") {
            self.parse_float("transform magnification")?
        } else {
            1.0
        };
        self.skip_whitespace();
        Ok((mirror, angle, mag))
    }

    /// A float, for a transform coordinate.
    fn parse_float(&mut self, what: &str) -> Result<f64, MetaError> {
        let text = self.take_number();
        text.parse()
            .map_err(|_| self.error(&format!("a malformed {what}")))
    }

    /// `[trans:…]`, `[dcplxtrans:…]`, `[layer:<name> (<l>/<d>)]`,
    /// `[layer:<l>/<d>]`, or a raw atom.
    fn parse_atom(&mut self) -> Result<MetaValue, MetaError> {
        let start = self.position;
        self.consume("[");
        if self.consume("dcplxtrans:") {
            let (mirror, angle, mag) = self.parse_transform_angle()?;
            let x = self.parse_float("transform x")?;
            if !self.consume(",") {
                return Err(self.error("expected `,` in a transform"));
            }
            let y = self.parse_float("transform y")?;
            if !self.consume("]") {
                return Err(self.error("expected `]`"));
            }
            return Ok(MetaValue::DcplxTransform {
                mirror,
                angle,
                mag,
                x,
                y,
            });
        }
        if self.consume("trans:") {
            let (mirror, angle, _) = self.parse_transform_angle()?;
            let x: i64 = self
                .take_number()
                .parse()
                .map_err(|_| self.error("a malformed transform x"))?;
            if !self.consume(",") {
                return Err(self.error("expected `,` in a transform"));
            }
            let y: i64 = self
                .take_number()
                .parse()
                .map_err(|_| self.error("a malformed transform y"))?;
            if !self.consume("]") {
                return Err(self.error("expected `]`"));
            }
            return Ok(MetaValue::Transform {
                mirror,
                angle,
                x,
                y,
            });
        }
        if self.consume("layer:") {
            // A named layer is `<name> (<l>/<d>)`; an unnamed one is a bare
            // `<l>/<d>`, its name empty.
            let mut name = String::new();
            let bare = {
                let rest = &self.bytes[self.position..];
                let end = rest
                    .iter()
                    .position(|byte| *byte == b']')
                    .unwrap_or(rest.len());
                !rest[..end].contains(&b' ')
            };
            if !bare {
                name = self.take_until(b' ').to_owned();
                self.skip_whitespace();
                if !self.consume("(") {
                    return Err(self.error("expected `(` in a layer"));
                }
            }
            let layer: i16 = self
                .take_number()
                .parse()
                .map_err(|_| self.error("a malformed layer number"))?;
            if !self.consume("/") {
                return Err(self.error("expected `/` in a layer"));
            }
            let datatype: i16 = self
                .take_number()
                .parse()
                .map_err(|_| self.error("a malformed datatype number"))?;
            if !bare && !self.consume(")") {
                return Err(self.error("expected `)` in a layer"));
            }
            if !self.consume("]") {
                return Err(self.error("expected `]`"));
            }
            return Ok(MetaValue::Layer {
                name,
                layer,
                datatype,
            });
        }
        // An atom the model does not name: keep it whole, up to its `]`.
        self.position = start + 1;
        self.take_until(b']');
        if !self.consume("]") {
            return Err(self.error("expected `]`"));
        }
        Ok(MetaValue::Raw(
            std::str::from_utf8(&self.bytes[start..self.position])
                .unwrap_or_default()
                .to_owned(),
        ))
    }

    /// A run of bytes up to `stop` (or the end), advanced past it.
    fn take_until(&mut self, stop: u8) -> &'a str {
        let start = self.position;
        while self.peek().is_some_and(|byte| byte != stop) {
            self.position += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.position]).unwrap_or_default()
    }

    /// A bare run up to a structural delimiter, kept as a [`MetaValue::Raw`].
    fn parse_raw(&mut self) -> String {
        let start = self.position;
        while self
            .peek()
            .is_some_and(|byte| !matches!(byte, b',' | b')' | b'}' | b']'))
        {
            self.position += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.position])
            .unwrap_or_default()
            .to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every observed value round-trips: parse, serialize, parse again.
    fn round_trip(text: &str) -> MetaValue {
        let value = parse_value(text).expect("parses");
        assert_eq!(serialize_value(&value), text, "serializes back");
        value
    }

    #[test]
    fn scalars_round_trip() {
        assert_eq!(round_trip("nil"), MetaValue::Nil);
        assert_eq!(round_trip("true"), MetaValue::Bool(true));
        assert_eq!(round_trip("false"), MetaValue::Bool(false));
        assert_eq!(round_trip("'strip'"), MetaValue::Text("strip".to_owned()));
        assert_eq!(round_trip("#5"), MetaValue::Int(5));
        assert_eq!(round_trip("##0.5"), MetaValue::Float(0.5));
        assert_eq!(round_trip("##2.5"), MetaValue::Float(2.5));
        assert_eq!(round_trip("#l0"), MetaValue::Index(0));
    }

    #[test]
    fn escaped_context_strings_round_trip() {
        let text = r"{'chip\'s'=>'a\\b\t\r\n\316\261'}";
        let MetaValue::Map(map) = round_trip(text) else {
            panic!("expected map");
        };
        assert_eq!(map["chip's"], MetaValue::Text("a\\b\t\r\nα".into()));
        assert!(parse_value(r"'\777'").is_err());
    }

    #[test]
    fn a_map_round_trips() {
        let text = "{'cross_section'=>'strip','length'=>#5,'npoints'=>#2,'width'=>nil}";
        let MetaValue::Map(entries) = round_trip(text) else {
            panic!("a map");
        };
        assert_eq!(entries.get("length"), Some(&MetaValue::Int(5)));
        assert_eq!(entries.get("width"), Some(&MetaValue::Nil));
    }

    #[test]
    fn a_nested_value_round_trips() {
        round_trip("{'a'=>(#1,##2.5,'x'),'b'=>true,'c'=>nil}");
        round_trip("((#1,#0),(#2,#3))");
        round_trip("()");
        round_trip("{}");
    }

    #[test]
    fn the_atoms_round_trip() {
        assert_eq!(
            round_trip("[trans:r0 5000,0]"),
            MetaValue::Transform {
                mirror: false,
                angle: 0,
                x: 5000,
                y: 0
            }
        );
        // A non-orthogonal transform is a `dcplxtrans`, which KLayout reads as
        // a complex transform rather than an integer `Trans`.
        assert_eq!(
            round_trip("[dcplxtrans:r210 *1 -7.5,-4.33]"),
            MetaValue::DcplxTransform {
                mirror: false,
                angle: 210.0,
                mag: 1.0,
                x: -7.5,
                y: -4.33
            }
        );
        assert_eq!(
            round_trip("[layer:WG (1/0)]"),
            MetaValue::Layer {
                name: "WG".to_owned(),
                layer: 1,
                datatype: 0
            }
        );
        assert_eq!(
            round_trip("[layer:77/3]"),
            MetaValue::Layer {
                name: String::new(),
                layer: 77,
                datatype: 3
            }
        );
        // An atom the model does not name is kept whole.
        let raw = round_trip("[something:else]");
        assert!(matches!(raw, MetaValue::Raw(_)));
    }

    #[test]
    fn a_property_round_trips() {
        let text = "META('kfactory:info')={'answer'=>#42,'nested'=>{'b'=>true}}";
        let (key, value) = parse_property(text).expect("parses");
        assert_eq!(key, "kfactory:info");
        assert_eq!(serialize_property(&key, &value), text);
    }

    #[test]
    fn info_values_convert_both_ways() {
        let text = "{'answer'=>#42,'nested'=>{'a'=>(#1,##2.5,'x'),'b'=>true,'c'=>nil}}";
        let value = parse_value(text).expect("parses");
        let info = value.to_info().expect("maps onto info");
        assert_eq!(MetaValue::from(&info), value);
        // A transform has no `info` form.
        assert!(parse_value("[trans:r0 0,0]").unwrap().to_info().is_none());
    }

    #[test]
    fn a_malformed_value_is_an_error() {
        assert!(parse_value("{'a'=>").is_err());
        assert!(parse_value("'unterminated").is_err());
        assert!(parse_value("#notanumber").is_err());
        assert!(parse_property("INFO('a')=#1").is_err());
    }
}
