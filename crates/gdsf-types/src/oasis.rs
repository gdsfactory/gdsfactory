//! OASIS (SEMI P39) stream output for a [`Library`].
//!
//! The writer maps the same domain model the GDS writer uses onto plain,
//! uncompressed OASIS records:
//!
//! - every cell is a `CELL` record carrying its name;
//! - axis-aligned four-vertex boundaries and GDS boxes become `RECTANGLE`s,
//!   other boundaries `POLYGON`s;
//! - paths become `PATH`s (flush, half-width or explicit extensions);
//! - texts become `TEXT`s (OASIS texts have no orientation or magnification,
//!   so a text's `STRANS` is not written);
//! - references become `PLACEMENT`s, arrays a `PLACEMENT` with a lattice
//!   repetition;
//! - element properties become `S_GDS_PROPERTY` standard properties
//!   (attribute number and string value), as KLayout writes them;
//! - a cell's `info`, ports and settings become `KLAYOUT_CONTEXT` properties
//!   on its `CELL`: one `META('<key>')=…` string per entry, the same lines the
//!   GDS writer puts in `$$$CONTEXT_INFO$$$`, as KLayout writes and reads
//!   them.
//!
//! Every record states all of its fields explicitly, so no modal state
//! carries meaning between records, and no name tables, `CBLOCK`
//! compression or validation checksums are written. Element flags and
//! `PLEX` values have no OASIS equivalent and are not written. Elements
//! OASIS cannot express are errors, never silently dropped: GDS `NODE`
//! elements, round-ended (`PATHTYPE 1`) paths, paths of odd or absolute
//! (negative) width, absolute magnification/rotation flags, negative layer,
//! datatype or property attribute numbers, and arrays whose corner points are
//! not exact multiples of their counts.
//!
//! [`from_oasis`] reads OASIS streams back into a [`Library`].
//!
use crate::export::{rename_for_export, GdsWriteOptions};
use crate::info::InfoValue;
use crate::meta::{serialize_property, MetaValue, INFO_KEY, SETTINGS_KEY};
use crate::model::{Cell, Element, Library, Property, Strans};
use crate::ports::{port_to_meta_with_units, PORTS_PREFIX};

mod read;

pub use read::{from_oasis, from_oasis_with_metadata, OasisReadError};

/// The OASIS magic bytes that start every stream.
pub const MAGIC: &[u8; 13] = b"%SEMI-OASIS\r\n";

/// The property name KLayout uses for context metadata in OASIS files.
pub const CONTEXT_PROPERTY: &str = "KLAYOUT_CONTEXT";

/// The standard property carrying a GDS property (attribute, value).
pub const GDS_PROPERTY: &str = "S_GDS_PROPERTY";

/// An element or value OASIS cannot represent.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("OASIS export: {0}")]
pub struct OasisWriteError(pub String);

/// Serializes an entire library to OASIS bytes, writing a cell's metadata and
/// applying parameterized names as [`GdsWriteOptions::default`] does for GDS.
///
/// # Errors
///
/// Returns [`OasisWriteError`] for an element or value OASIS cannot
/// represent (see the module documentation).
pub fn to_oasis(library: &Library) -> Result<Vec<u8>, OasisWriteError> {
    to_oasis_with_options(library, &GdsWriteOptions::default())
}

/// Serializes an entire library to OASIS bytes, applying `options`: the same
/// parameterized cell naming, per-cell settings and metadata switch
/// [`crate::to_gds_with_options`] applies for GDS.
///
/// # Errors
///
/// Returns [`OasisWriteError`] for an element or value OASIS cannot
/// represent (see the module documentation).
pub fn to_oasis_with_options(
    library: &Library,
    options: &GdsWriteOptions,
) -> Result<Vec<u8>, OasisWriteError> {
    let renamed = rename_for_export(library, options).map_err(OasisWriteError)?;
    let (library, options) = (&*renamed.library, &*renamed.options);
    let mut out = Writer::new();
    out.ensure(MAGIC.len() + 128);
    out.extend_raw(MAGIC);
    // START: version, unit (grid steps per micrometre), table offsets in START
    // (offset-flag 0), all six tables absent.
    out.byte(1);
    out.string("1.0");
    out.real(unit(library.units.db_in_meters)?);
    out.uint(0);
    for _ in 0..12 {
        out.uint(0);
    }
    if options.metadata {
        let profiles = crate::ports::profile_lines(library);
        if !profiles.is_empty() {
            out.ensure(context_bound(&profiles));
            out.context(&profiles);
        }
    }
    write_cells(&mut out, library.cells(), options, library.units)?;
    // END: padding so that the record is 256 bytes, validation scheme 0.
    out.ensure(256);
    out.byte(2);
    out.uint(252);
    out.extend_zeros(252);
    out.uint(0);
    Ok(out.into_bytes())
}
// Below this many elements, thread-pool setup and per-cell buffers cost more
// than serial encoding.
#[cfg(not(target_family = "wasm"))]
const OASIS_PARALLEL_MIN_ELEMENTS: usize = 4096;

fn write_cells(
    out: &mut Writer,
    cells: &[Cell],
    options: &GdsWriteOptions,
    units: crate::Units,
) -> Result<(), OasisWriteError> {
    #[cfg(not(target_family = "wasm"))]
    {
        let total_elements: usize = cells.iter().map(|cell| cell.elements.len()).sum();
        if total_elements >= OASIS_PARALLEL_MIN_ELEMENTS && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            let encoded: Vec<Result<Vec<u8>, OasisWriteError>> = cells
                .par_iter()
                .map(|cell| {
                    let capacity = cell.elements.len().saturating_mul(24).saturating_add(32);
                    let mut cell_out = Writer::with_capacity(capacity);
                    write_cell(&mut cell_out, cell, options, units)?;
                    Ok(cell_out.into_bytes())
                })
                .collect();
            for bytes in encoded {
                out.extend(&bytes?);
            }
            return Ok(());
        }
    }
    for cell in cells {
        write_cell(out, cell, options, units)?;
    }
    Ok(())
}
/// Grid steps per micrometre, exact when the grid divides a micrometre.
fn unit(db_in_meters: f64) -> Result<f64, OasisWriteError> {
    if !(db_in_meters.is_finite() && db_in_meters > 0.0) {
        return Err(OasisWriteError(format!(
            "database unit {db_in_meters} m is not positive"
        )));
    }
    let unit = 1e-6 / db_in_meters;
    let rounded = unit.round();
    Ok(if (unit - rounded).abs() <= 1e-9 * rounded.max(1.0) {
        rounded
    } else {
        unit
    })
}

fn write_cell(
    out: &mut Writer,
    cell: &Cell,
    options: &GdsWriteOptions,
    units: crate::Units,
) -> Result<(), OasisWriteError> {
    let lines = if options.metadata {
        context_lines(cell, options.settings.get(&cell.name), units)
    } else {
        Vec::new()
    };
    out.ensure(
        64usize
            .saturating_add(cell.name.len())
            .saturating_add(context_bound(&lines)),
    );
    out.byte(14);
    out.string(&cell.name);
    if !lines.is_empty() {
        out.context(&lines);
    }
    for element in &cell.elements {
        match element {
            Element::Boundary(b)
                if b.props.is_empty()
                    && b.layer >= 0
                    && b.datatype >= 0
                    && b.geometry.hole_count() == 0 =>
            {
                let points = b.geometry.exterior().xy.as_chunks::<2>().0;
                let ring = if points.len() > 1 && points.first() == points.last() {
                    &points[..points.len() - 1]
                } else {
                    points
                };
                if !ring.is_empty() {
                    if let Some([x0, y0, x1, y1]) = rectangle(ring) {
                        out.ensure(32);
                        out.rectangle(b.layer as u64, b.datatype as u64, [x0, y0, x1, y1]);
                    } else {
                        out.ensure(64 + 12 * ring.len());
                        out.byte(21);
                        out.byte(0b0011_1011);
                        out.uint(b.layer as u64);
                        out.uint(b.datatype as u64);
                        out.point_list(ring);
                        out.sint(i64::from(ring[0][0]));
                        out.sint(i64::from(ring[0][1]));
                    }
                    continue;
                }
            }
            Element::Path(p) if p.props.is_empty() && p.layer >= 0 && p.datatype >= 0 => {
                let width = i64::from(p.width.unwrap_or(0));
                let scheme = match p.pathtype.unwrap_or(0) {
                    0 => Some(0b0101),
                    2 => Some(0b1010),
                    4 => Some(0b1111),
                    _ => None,
                };
                let points = p.xy.as_chunks::<2>().0;
                if let (Some(scheme), true) =
                    (scheme, width >= 0 && width % 2 == 0 && !points.is_empty())
                {
                    out.ensure(80 + 12 * points.len());
                    out.byte(22);
                    out.byte(0b1111_1011);
                    out.uint(p.layer as u64);
                    out.uint(p.datatype as u64);
                    out.uint(width.unsigned_abs() / 2);
                    out.byte(scheme);
                    if p.pathtype == Some(4) {
                        out.sint(i64::from(p.bgn_extn.unwrap_or(0)));
                        out.sint(i64::from(p.end_extn.unwrap_or(0)));
                    }
                    out.point_list(points);
                    out.sint(i64::from(points[0][0]));
                    out.sint(i64::from(points[0][1]));
                    continue;
                }
            }
            _ => {}
        }
        write_element(out, element)
            .map_err(|e| OasisWriteError(format!("cell {:?}: {}", cell.name, e.0)))?;
    }
    Ok(())
}
/// The `KLAYOUT_CONTEXT` lines a cell carries, as the GDS writer puts in
/// `$$$CONTEXT_INFO$$$`: its `info`, its ports and its frozen settings.
fn context_lines(
    cell: &Cell,
    settings: Option<&crate::definition::Params>,
    units: crate::Units,
) -> Vec<String> {
    let mut lines = Vec::new();
    if !cell.info.is_empty() {
        lines.push(serialize_property(
            INFO_KEY,
            &MetaValue::from(&InfoValue::Map(cell.info.clone())),
        ));
    }
    for (index, port) in cell.ports.iter().enumerate() {
        lines.push(serialize_property(
            &format!("{PORTS_PREFIX}{index}"),
            &port_to_meta_with_units(port, units),
        ));
    }
    if let Some(params) = settings {
        lines.push(serialize_property(SETTINGS_KEY, &MetaValue::from(params)));
    }
    lines
}

fn write_element(out: &mut Writer, element: &Element) -> Result<(), OasisWriteError> {
    out.ensure(element_bound(element));
    let props = match element {
        Element::Boundary(b) if b.geometry.hole_count() > 0 => {
            for piece in crate::boolean::project_boundary(b)
                .map_err(|err| OasisWriteError(err.to_string()))?
            {
                write_element(out, &piece)?;
            }
            return Ok(());
        }
        Element::Boundary(b) => {
            let (layer, datatype) = (layer(b.layer)?, layer(b.datatype)?);
            let points = b.geometry.exterior().xy.as_chunks::<2>().0;
            let ring = if points.len() > 1 && points.first() == points.last() {
                &points[..points.len() - 1]
            } else {
                points
            };
            if ring.is_empty() {
                return Err(OasisWriteError("boundary without vertices".into()));
            }
            if let Some([x0, y0, x1, y1]) = rectangle(ring) {
                out.rectangle(layer, datatype, [x0, y0, x1, y1]);
            } else {
                // POLYGON: P X Y D L; the first vertex is the position.
                out.byte(21);
                out.byte(0b0011_1011);
                out.uint(layer);
                out.uint(datatype);
                out.point_list(ring);
                out.sint(i64::from(ring[0][0]));
                out.sint(i64::from(ring[0][1]));
            }
            &b.props
        }
        Element::Box(b) => {
            let points = b.xy.as_chunks::<2>().0;
            let xs = points.iter().map(|p| i64::from(p[0]));
            let ys = points.iter().map(|p| i64::from(p[1]));
            let (Some(x0), Some(x1), Some(y0), Some(y1)) =
                (xs.clone().min(), xs.max(), ys.clone().min(), ys.max())
            else {
                return Err(OasisWriteError("box without vertices".into()));
            };
            out.rectangle(layer(b.layer)?, layer(b.boxtype)?, [x0, y0, x1, y1]);
            &b.props
        }
        Element::Path(p) => {
            let width = i64::from(p.width.unwrap_or(0));
            if width < 0 {
                return Err(OasisWriteError(format!(
                    "path of absolute width {width} (negative GDS width)"
                )));
            }
            if width % 2 != 0 {
                return Err(OasisWriteError(format!(
                    "path of odd width {width} DBU (OASIS stores half-widths)"
                )));
            }
            let (scheme, extensions) = match p.pathtype.unwrap_or(0) {
                0 => (0b0101, None),
                2 => (0b1010, None),
                4 => (
                    0b1111,
                    Some([
                        i64::from(p.bgn_extn.unwrap_or(0)),
                        i64::from(p.end_extn.unwrap_or(0)),
                    ]),
                ),
                other => {
                    return Err(OasisWriteError(format!(
                        "path type {other} (round or unknown ends)"
                    )))
                }
            };
            let points = p.xy.as_chunks::<2>().0;
            if points.is_empty() {
                return Err(OasisWriteError("path without vertices".into()));
            }
            // PATH: E W P X Y D L.
            out.byte(22);
            out.byte(0b1111_1011);
            out.uint(layer(p.layer)?);
            out.uint(layer(p.datatype)?);
            out.uint(width.unsigned_abs() / 2);
            out.byte(scheme);
            if let Some([start, end]) = extensions {
                out.sint(start);
                out.sint(end);
            }
            out.point_list(points);
            out.sint(i64::from(points[0][0]));
            out.sint(i64::from(points[0][1]));
            &p.props
        }
        Element::Text(t) => {
            // TEXT: C (explicit string) X Y T L.
            out.byte(19);
            out.byte(0b0101_1011);
            out.string(&t.string);
            out.uint(layer(t.layer)?);
            out.uint(layer(t.texttype)?);
            out.sint(i64::from(t.origin[0]));
            out.sint(i64::from(t.origin[1]));
            &t.props
        }
        Element::Sref(s) => {
            out.placement(&s.sname, s.strans.as_ref(), s.origin, None)?;
            &s.props
        }
        Element::Aref(a) => {
            let (columns, rows) = (i64::from(a.colrow.0), i64::from(a.colrow.1));
            let xy = a.xy.as_chunks::<2>().0;
            if columns < 1 || rows < 1 || xy.len() != 3 {
                return Err(OasisWriteError(format!(
                    "array reference to {:?} with {} x {} cells",
                    a.sname, columns, rows
                )));
            }
            let origin = [i64::from(xy[0][0]), i64::from(xy[0][1])];
            let step = |corner: [i32; 2], count: i64| -> Result<[i64; 2], OasisWriteError> {
                let d = [
                    i64::from(corner[0]) - origin[0],
                    i64::from(corner[1]) - origin[1],
                ];
                if d[0] % count != 0 || d[1] % count != 0 {
                    return Err(OasisWriteError(format!(
                        "array reference to {:?}: corner {corner:?} is not a multiple of {count} steps",
                        a.sname
                    )));
                }
                Ok([d[0] / count, d[1] / count])
            };
            let column = step(xy[1], columns)?;
            let row = step(xy[2], rows)?;
            let repetition = match (columns, rows) {
                (1, 1) => None,
                (n, 1) => Some(Repetition::Vector(n, column)),
                (1, m) => Some(Repetition::Vector(m, row)),
                (n, m) => Some(Repetition::Lattice(n, m, column, row)),
            };
            out.placement(&a.sname, a.strans.as_ref(), xy[0], repetition)?;
            &a.props
        }
        Element::Node(_) => {
            return Err(OasisWriteError(
                "GDS NODE elements have no OASIS equivalent".into(),
            ))
        }
    };
    for property in props {
        out.gds_property(property)?;
    }
    Ok(())
}

/// The box of an axis-aligned four-vertex ring.
#[inline]
fn rectangle(ring: &[[i32; 2]]) -> Option<[i64; 4]> {
    let [a, b, c, d] = ring else {
        return None;
    };
    let horizontal_first = a[1] == b[1] && b[0] == c[0] && c[1] == d[1] && d[0] == a[0];
    let vertical_first = a[0] == b[0] && b[1] == c[1] && c[0] == d[0] && d[1] == a[1];
    if !(horizontal_first || vertical_first) || a[0] == c[0] || a[1] == c[1] {
        return None;
    }
    let (x0, x1) = if a[0] <= c[0] {
        (a[0], c[0])
    } else {
        (c[0], a[0])
    };
    let (y0, y1) = if a[1] <= c[1] {
        (a[1], c[1])
    } else {
        (c[1], a[1])
    };
    Some([i64::from(x0), i64::from(y0), i64::from(x1), i64::from(y1)])
}

fn layer(value: i16) -> Result<u64, OasisWriteError> {
    u64::try_from(value)
        .map_err(|_| OasisWriteError(format!("negative layer or type number {value}")))
}

enum Repetition {
    /// `count` copies along one displacement (OASIS type 9).
    Vector(i64, [i64; 2]),
    /// `n` by `m` copies along two displacements (OASIS type 8).
    Lattice(i64, i64, [i64; 2], [i64; 2]),
}

struct Writer {
    buf: Vec<u8>,
    len: usize,
}

impl Writer {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
            len: 0,
        }
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity.max(256)),
            len: 0,
        }
    }

    fn ensure(&mut self, extra: usize) {
        let needed = self.len.saturating_add(extra);
        if needed > self.buf.capacity() {
            self.buf.reserve(needed);
        }
    }

    #[inline(always)]
    fn push_raw(&mut self, value: u8) {
        // SAFETY: the caller ensured capacity for the whole operation.
        unsafe { *self.buf.as_mut_ptr().add(self.len) = value }
        self.len += 1;
    }

    #[inline(always)]
    fn extend_raw(&mut self, value: &[u8]) {
        // SAFETY: the caller ensured capacity for the whole operation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                value.as_ptr(),
                self.buf.as_mut_ptr().add(self.len),
                value.len(),
            );
        }
        self.len += value.len();
    }

    fn extend(&mut self, value: &[u8]) {
        self.ensure(value.len());
        self.extend_raw(value);
    }

    fn extend_zeros(&mut self, count: usize) {
        // SAFETY: the caller ensured capacity for the whole operation.
        unsafe {
            std::ptr::write_bytes(self.buf.as_mut_ptr().add(self.len), 0, count);
        }
        self.len += count;
    }

    fn into_bytes(mut self) -> Vec<u8> {
        // SAFETY: len counts only initialized bytes written through this writer.
        unsafe { self.buf.set_len(self.len) }
        self.buf
    }

    #[inline(always)]
    fn byte(&mut self, value: u8) {
        self.push_raw(value);
    }

    #[inline(always)]
    fn uint(&mut self, mut value: u64) {
        if value < 0x80 {
            self.push_raw(value as u8);
            return;
        }
        loop {
            let low = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                self.push_raw(low);
                return;
            }
            self.push_raw(low | 0x80);
        }
    }

    #[inline(always)]
    fn sint(&mut self, value: i64) {
        self.uint((value.unsigned_abs() << 1) | u64::from(value < 0));
    }

    fn real(&mut self, value: f64) {
        if value.fract() == 0.0 && value.abs() < 9.007_199_254_740_992e15 {
            if value >= 0.0 {
                self.uint(0);
                self.uint(value as u64);
            } else {
                self.uint(1);
                self.uint((-value) as u64);
            }
        } else {
            self.uint(7);
            self.extend_raw(&value.to_le_bytes());
        }
    }

    fn bytes(&mut self, value: &[u8]) {
        self.uint(value.len() as u64);
        self.extend_raw(value);
    }

    fn string(&mut self, value: &str) {
        self.bytes(value.as_bytes());
    }

    /// A general displacement (g-delta, second form).
    #[inline(always)]
    fn delta(&mut self, d: [i64; 2]) {
        self.uint((d[0].unsigned_abs() << 2) | (u64::from(d[0] < 0) << 1) | 1);
        self.sint(d[1]);
    }

    /// Point-list type 4 (general deltas) of every vertex after the first.
    #[inline(always)]
    fn point_list(&mut self, points: &[[i32; 2]]) {
        let Some(&first) = points.first() else {
            return;
        };
        self.uint(4);
        self.uint((points.len() - 1) as u64);
        let mut previous = first;
        for &point in &points[1..] {
            self.delta([
                i64::from(point[0]) - i64::from(previous[0]),
                i64::from(point[1]) - i64::from(previous[1]),
            ]);
            previous = point;
        }
    }

    #[inline(always)]
    fn rectangle(&mut self, layer: u64, datatype: u64, [x0, y0, x1, y1]: [i64; 4]) {
        // RECTANGLE: W H X Y D L.
        self.byte(20);
        self.byte(0b0111_1011);
        self.uint(layer);
        self.uint(datatype);
        self.uint((x1 - x0).unsigned_abs());
        self.uint((y1 - y0).unsigned_abs());
        self.sint(x0);
        self.sint(y0);
    }

    fn placement(
        &mut self,
        name: &str,
        strans: Option<&Strans>,
        origin: [i32; 2],
        repetition: Option<Repetition>,
    ) -> Result<(), OasisWriteError> {
        let strans = strans.copied().unwrap_or_default();
        if strans.abs_mag || strans.abs_angle {
            return Err(OasisWriteError(format!(
                "reference to {name:?} with absolute magnification or rotation"
            )));
        }
        let flip = u8::from(strans.reflection);
        let r = u8::from(repetition.is_some());
        let quarter = (strans.angle / 90.0).round();
        let manhattan = (strans.angle - quarter * 90.0).abs() < 1e-12 && strans.mag == 1.0;
        if manhattan {
            // PLACEMENT (17): C X Y R AA F, explicit cell name.
            let turns = (quarter as i64).rem_euclid(4) as u8;
            self.byte(17);
            self.byte(0b1011_0000 | (r << 3) | (turns << 1) | flip);
            self.string(name);
        } else {
            // PLACEMENT (18): C X Y R M A F, explicit cell name.
            self.byte(18);
            self.byte(0b1011_0110 | (r << 3) | flip);
            self.string(name);
            self.real(strans.mag);
            self.real(strans.angle);
        }
        self.sint(i64::from(origin[0]));
        self.sint(i64::from(origin[1]));
        match repetition {
            None => {}
            Some(Repetition::Vector(count, step)) => {
                self.uint(9);
                self.uint(count.unsigned_abs() - 2);
                self.delta(step);
            }
            Some(Repetition::Lattice(n, m, column, row)) => {
                self.uint(8);
                self.uint(n.unsigned_abs() - 2);
                self.uint(m.unsigned_abs() - 2);
                self.delta(column);
                self.delta(row);
            }
        }
        Ok(())
    }

    /// A property record with an explicit name and the given value count.
    fn property_header(&mut self, name: &str, count: usize, standard: bool) {
        self.byte(28);
        let inline = count.min(15) as u8;
        // UUUU V C N S: explicit name string, values follow (no reuse).
        self.byte((inline << 4) | 0b0100 | u8::from(standard));
        self.string(name);
        if inline == 15 {
            self.uint(count as u64);
        }
    }

    fn gds_property(&mut self, property: &Property) -> Result<(), OasisWriteError> {
        let attr = u64::try_from(property.attr).map_err(|_| {
            OasisWriteError(format!("negative property attribute {}", property.attr))
        })?;
        self.property_header(GDS_PROPERTY, 2, true);
        self.uint(8);
        self.uint(attr);
        self.uint(11);
        self.string(&property.value);
        Ok(())
    }

    /// One `KLAYOUT_CONTEXT` property carrying one string per metadata entry.
    fn context(&mut self, lines: &[String]) {
        self.property_header(CONTEXT_PROPERTY, lines.len(), false);
        for line in lines {
            self.uint(11);
            self.string(line);
        }
    }
}

fn properties_bound(props: &[Property]) -> usize {
    props.iter().fold(0usize, |acc, property| {
        acc.saturating_add(80).saturating_add(property.value.len())
    })
}

fn element_bound(element: &Element) -> usize {
    match element {
        Element::Boundary(b) if b.geometry.hole_count() > 0 => 16,
        Element::Boundary(b) => {
            let points = b.geometry.exterior().xy.len() / 2;
            128usize
                .saturating_add(points.saturating_mul(20))
                .saturating_add(properties_bound(&b.props))
        }
        Element::Path(p) => 128usize
            .saturating_add((p.xy.len() / 2).saturating_mul(20))
            .saturating_add(properties_bound(&p.props)),
        Element::Text(t) => 128usize
            .saturating_add(t.string.len())
            .saturating_add(properties_bound(&t.props)),
        Element::Sref(s) => 256usize
            .saturating_add(s.sname.len().saturating_mul(2))
            .saturating_add(properties_bound(&s.props)),
        Element::Aref(a) => 320usize
            .saturating_add(a.sname.len().saturating_mul(2))
            .saturating_add(properties_bound(&a.props)),
        Element::Box(b) => 128usize
            .saturating_add(b.xy.len().saturating_mul(20))
            .saturating_add(properties_bound(&b.props)),
        Element::Node(_) => 16,
    }
}

fn context_bound(lines: &[String]) -> usize {
    lines.iter().fold(32usize, |acc, line| {
        acc.saturating_add(20).saturating_add(line.len())
    })
}
