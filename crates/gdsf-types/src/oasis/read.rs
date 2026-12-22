//! Reading OASIS streams into a [`Library`].
//!
//! The reader accepts the complete record set of OASIS 1.0: name tables
//! (implicit and explicit reference numbers, forward references), modal
//! variables, absolute and relative coordinates, all point-list and
//! repetition types, `CBLOCK` (deflate) compression, and the `END` record's
//! table offsets and validation field (the checksum is not verified).
//!
//! Records map onto the GDS-shaped model as KLayout reads them:
//!
//! - rectangles, polygons, trapezoids and compact trapezoids become
//!   boundaries;
//! - paths become paths (flush ends as type 0, half-width ends as type 2,
//!   other extensions as type 4); circles become single-point round-ended
//!   paths of the circle's diameter, as in KLayout;
//! - placements with a lattice repetition (types 1, 2, 3, 8 and 9) become
//!   array references; other repetitions, and repeated geometry and texts,
//!   become one element per position;
//! - `S_GDS_PROPERTY` standard properties become element properties;
//!   `KLAYOUT_CONTEXT` properties on cells become a cell's `info` and ports
//!   (the same lines `$$$CONTEXT_INFO$$$` carries in GDS).
//!
//! Other named properties, `LAYERNAME` records and the extension records
//! (`XNAME`, `XELEMENT`, `XGEOMETRY`) have no place in the model and are
//! skipped. The library name is `LIB` and its version 600.
use std::borrow::Cow;
use std::collections::HashMap;
#[cfg(not(target_family = "wasm"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_family = "wasm"))]
use std::sync::Mutex;

use crate::bbox::Bbox;
use crate::error::IngestError;
use crate::info::Info;
use crate::ingest::{
    assemble_with_references, foreign_profiles, metadata_from_lines, LibraryHeader,
};
use crate::model::{
    Aref, Boundary, Element, Library, Path, Port, Property, Sref, Strans, Text, Units,
};
use crate::Contours;

use super::{CONTEXT_PROPERTY, GDS_PROPERTY, MAGIC};

/// A malformed or unsupported OASIS stream.
#[derive(Debug, thiserror::Error)]
pub enum OasisReadError {
    /// The bytes are not a valid OASIS stream.
    #[error("OASIS import: {0}")]
    Invalid(String),
    /// The stream's cells do not form a valid library.
    #[error(transparent)]
    Ingest(#[from] IngestError),
}

// Keep the hot reader Result small: OasisReadError is large, and boxing only on
// the error path lets Ok values return in registers.
type Result<T> = std::result::Result<T, Box<OasisReadError>>;

#[cfg(not(target_family = "wasm"))]
struct Pipeline {
    tx: Sender<(usize, Result<ConvertedCell>)>,
    rx: Mutex<Receiver<(usize, Result<ConvertedCell>)>>,
    next_index: usize,
    active: bool,
}

// Below this size, spawning conversion tasks while parsing costs more than the overlap saves.
#[cfg(not(target_family = "wasm"))]
const OASIS_PIPELINE_MIN_BYTES: usize = 64 * 1024;

#[cold]
#[inline(never)]
fn invalid_error(message: impl Into<String>) -> Box<OasisReadError> {
    Box::new(OasisReadError::Invalid(message.into()))
}

#[cold]
#[inline(never)]
fn delta_overflow() -> Box<OasisReadError> {
    invalid_error("delta overflow")
}

#[cold]
#[inline(never)]
fn uint_error(message: &'static str) -> Box<OasisReadError> {
    invalid_error(message)
}

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(invalid_error(message))
}

impl From<IngestError> for Box<OasisReadError> {
    fn from(error: IngestError) -> Self {
        Box::new(OasisReadError::Ingest(error))
    }
}

/// Parses an OASIS stream into a [`Library`].
///
/// # Errors
///
/// Returns [`OasisReadError`] if the bytes are not a valid OASIS stream, if a
/// name reference is undefined, if a coordinate does not fit the model's
/// 32-bit coordinates, or if the cells do not form a valid library
/// (duplicate names, undefined or cyclic references).
pub fn from_oasis(bytes: &[u8]) -> std::result::Result<Library, OasisReadError> {
    from_oasis_with_metadata(bytes, true)
}

/// Geometry-only reads explicitly discard all context entries.
pub fn from_oasis_with_metadata(
    bytes: &[u8],
    metadata: bool,
) -> std::result::Result<Library, OasisReadError> {
    from_oasis_inner(bytes, metadata).map_err(|error| *error)
}

fn from_oasis_inner(bytes: &[u8], metadata: bool) -> Result<Library> {
    let Some(rest) = bytes.strip_prefix(MAGIC.as_slice()) else {
        return invalid("missing %SEMI-OASIS magic");
    };
    let mut state = State::default();
    #[cfg(not(target_family = "wasm"))]
    if rest.len() >= OASIS_PIPELINE_MIN_BYTES
        && rayon::current_num_threads() > 1
        && rayon::current_thread_index().is_none()
    {
        let (tx, rx) = mpsc::channel();
        state.pipeline = Some(Pipeline {
            tx,
            rx: Mutex::new(rx),
            next_index: 0,
            active: true,
        });
    }
    let mut cursor = Cursor { data: rest, pos: 0 };
    state.records(&mut cursor, false)?;
    if !state.ended {
        return invalid("missing END record");
    }
    state.finish(metadata)
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn at_end(&self) -> bool {
        self.pos >= self.data.len()
    }

    #[inline(always)]
    fn byte(&mut self) -> Result<u8> {
        let Some(&b) = self.data.get(self.pos) else {
            return invalid("unexpected end of data");
        };
        self.pos += 1;
        Ok(b)
    }

    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len());
        let Some(end) = end else {
            return invalid("unexpected end of data");
        };
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline(always)]
    fn uint(&mut self) -> Result<u64> {
        let data = self.data;
        let pos = self.pos;
        let Some(&first) = data.get(pos) else {
            return Err(uint_error("unexpected end of data"));
        };
        if first < 0x80 {
            self.pos = pos + 1;
            return Ok(u64::from(first));
        }
        let mut value = u64::from(first & 0x7f);
        let Some(&second) = data.get(pos + 1) else {
            self.pos = data.len();
            return Err(uint_error("unexpected end of data"));
        };
        if second < 0x80 {
            self.pos = pos + 2;
            return Ok(value | (u64::from(second) << 7));
        }
        value |= u64::from(second & 0x7f) << 7;
        let Some(&third) = data.get(pos + 2) else {
            self.pos = data.len();
            return Err(uint_error("unexpected end of data"));
        };
        if third < 0x80 {
            self.pos = pos + 3;
            return Ok(value | (u64::from(third) << 14));
        }
        value |= u64::from(third & 0x7f) << 14;
        let mut shift = 21u32;
        let mut pos = pos + 3;
        loop {
            let Some(&b) = data.get(pos) else {
                self.pos = pos;
                return Err(uint_error("unexpected end of data"));
            };
            pos += 1;
            let bits = u64::from(b & 0x7f);
            if shift < 64 {
                let shifted = bits << shift;
                if shifted >> shift != bits {
                    self.pos = pos;
                    return Err(uint_error("unsigned integer overflows 64 bits"));
                }
                value |= shifted;
            } else if bits != 0 {
                self.pos = pos;
                return Err(uint_error("unsigned integer overflows 64 bits"));
            }
            if b & 0x80 == 0 {
                self.pos = pos;
                return Ok(value);
            }
            shift += 7;
        }
    }

    #[inline(always)]
    fn sint(&mut self) -> Result<i64> {
        let raw = self.uint()?;
        // Shifting the sign bit off leaves a value that always fits i64.
        #[allow(clippy::cast_possible_wrap)]
        let magnitude = (raw >> 1) as i64;
        Ok(if raw & 1 == 1 { -magnitude } else { magnitude })
    }

    fn real(&mut self) -> Result<f64> {
        let kind = self.uint()?;
        self.real_of(kind)
    }

    fn real_of(&mut self, kind: u64) -> Result<f64> {
        Ok(match kind {
            0 => self.uint()? as f64,
            1 => -(self.uint()? as f64),
            2 => 1.0 / self.uint()? as f64,
            3 => -1.0 / self.uint()? as f64,
            4 => {
                let (n, d) = (self.uint()?, self.uint()?);
                n as f64 / d as f64
            }
            5 => {
                let (n, d) = (self.uint()?, self.uint()?);
                -(n as f64) / d as f64
            }
            6 => f64::from(f32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            7 => f64::from_le_bytes(self.take(8)?.try_into().unwrap()),
            other => return invalid(format!("unknown real type {other}")),
        })
    }

    fn bytes(&mut self) -> Result<Vec<u8>> {
        let n = usize::try_from(self.uint()?).map_err(|_| invalid_error("string length"))?;
        Ok(self.take(n)?.to_vec())
    }

    fn string(&mut self) -> Result<String> {
        let bytes = self.bytes()?;
        String::from_utf8(bytes).or_else(|e| Ok(String::from_utf8_lossy(e.as_bytes()).into_owned()))
    }

    /// A 2-delta, 3-delta or first-form g-delta direction and magnitude.
    #[inline(always)]
    fn octangular(direction: u64, magnitude: i64) -> [i64; 2] {
        match direction {
            0 => [magnitude, 0],
            1 => [0, magnitude],
            2 => [-magnitude, 0],
            3 => [0, -magnitude],
            4 => [magnitude, magnitude],
            5 => [-magnitude, magnitude],
            6 => [-magnitude, -magnitude],
            _ => [magnitude, -magnitude],
        }
    }

    #[inline(always)]
    fn magnitude(value: u64) -> Result<i64> {
        i64::try_from(value).map_err(|_| delta_overflow())
    }

    #[inline(always)]
    fn g_delta(&mut self) -> Result<[i64; 2]> {
        let first = self.uint()?;
        if first & 1 == 0 {
            Ok(Self::octangular(
                (first >> 1) & 7,
                Self::magnitude(first >> 4)?,
            ))
        } else {
            let dx = Self::magnitude(first >> 2)?;
            let dx = if first & 2 != 0 { -dx } else { dx };
            Ok([dx, self.sint()?])
        }
    }

    /// Appends a point list as vertices relative to the element position,
    /// starting with `(0, 0)`. Type 0 and 1 lists of polygons get their
    /// implied last vertex.
    fn point_list_into(&mut self, polygon: bool, points: &mut Vec<[i64; 2]>) -> Result<()> {
        let kind = self.uint()?;
        let count = usize::try_from(self.uint()?).map_err(|_| invalid_error("point count"))?;
        points.reserve(count.min(1 << 20) + 2);
        let mut p = [0i64; 2];
        points.push(p);
        let add = |p: [i64; 2], d: [i64; 2]| -> Result<[i64; 2]> {
            match (p[0].checked_add(d[0]), p[1].checked_add(d[1])) {
                (Some(x), Some(y)) => Ok([x, y]),
                _ => invalid("point list overflows"),
            }
        };
        match kind {
            0 | 1 => {
                let mut horizontal = kind == 0;
                for _ in 0..count {
                    let d = self.sint()?;
                    p = add(p, if horizontal { [d, 0] } else { [0, d] })?;
                    points.push(p);
                    horizontal = !horizontal;
                }
                if polygon {
                    points.push(if horizontal { [0, p[1]] } else { [p[0], 0] });
                }
            }
            2 => {
                for _ in 0..count {
                    let v = self.uint()?;
                    p = add(p, Self::octangular(v & 3, Self::magnitude(v >> 2)?))?;
                    points.push(p);
                }
            }
            3 => {
                for _ in 0..count {
                    let v = self.uint()?;
                    p = add(p, Self::octangular(v & 7, Self::magnitude(v >> 3)?))?;
                    points.push(p);
                }
            }
            4 => {
                for _ in 0..count {
                    p = add(p, self.g_delta()?)?;
                    points.push(p);
                }
            }
            5 => {
                let mut d = [0i64; 2];
                for _ in 0..count {
                    d = add(d, self.g_delta()?)?;
                    p = add(p, d)?;
                    points.push(p);
                }
            }
            other => return invalid(format!("unknown point-list type {other}")),
        }
        Ok(())
    }

    fn repetition(&mut self, modal: &Option<Repetition>) -> Result<Repetition> {
        let kind = self.uint()?;
        let count = |c: &mut Self| -> Result<i64> {
            c.uint()?
                .checked_add(2)
                .and_then(|v| i64::try_from(v).ok())
                .ok_or_else(|| invalid_error("repetition count"))
        };
        let space = |c: &mut Self| -> Result<i64> { Self::magnitude(c.uint()?) };
        Ok(match kind {
            0 => match modal {
                Some(r) => r.clone(),
                None => return invalid("repetition reuses an undefined modal repetition"),
            },
            1 => {
                let (n, m) = (count(self)?, count(self)?);
                let (sx, sy) = (space(self)?, space(self)?);
                Repetition::Lattice(n, m, [sx, 0], [0, sy])
            }
            2 => {
                let n = count(self)?;
                Repetition::Lattice(n, 1, [space(self)?, 0], [0, 0])
            }
            3 => {
                let m = count(self)?;
                Repetition::Lattice(1, m, [0, 0], [0, space(self)?])
            }
            4..=7 => {
                let n = count(self)?;
                let grid = if kind == 5 || kind == 7 {
                    space(self)?
                } else {
                    1
                };
                let mut at = 0i64;
                let mut positions = vec![[0, 0]];
                for _ in 1..n {
                    at = at
                        .checked_add(space(self)?.saturating_mul(grid))
                        .ok_or_else(|| invalid_error("repetition overflow"))?;
                    positions.push(if kind <= 5 { [at, 0] } else { [0, at] });
                }
                Repetition::Positions(positions)
            }
            8 => {
                let (n, m) = (count(self)?, count(self)?);
                let (a, b) = (self.g_delta()?, self.g_delta()?);
                Repetition::Lattice(n, m, a, b)
            }
            9 => {
                let n = count(self)?;
                Repetition::Lattice(n, 1, self.g_delta()?, [0, 0])
            }
            10 | 11 => {
                let n = count(self)?;
                let grid = if kind == 11 { space(self)? } else { 1 };
                let mut at = [0i64; 2];
                let mut positions = vec![at];
                for _ in 1..n {
                    let d = self.g_delta()?;
                    at = [
                        at[0].saturating_add(d[0].saturating_mul(grid)),
                        at[1].saturating_add(d[1].saturating_mul(grid)),
                    ];
                    positions.push(at);
                }
                Repetition::Positions(positions)
            }
            other => return invalid(format!("unknown repetition type {other}")),
        })
    }
}

const ORIGIN: [[i64; 2]; 1] = [[0, 0]];

// Below this many elements, thread-pool setup and per-cell buffers cost more than serial conversion.
#[cfg(not(target_family = "wasm"))]
const READ_PARALLEL_MIN_ELEMENTS: usize = 4096;

/// Element positions relative to the first.
#[derive(Clone, Debug)]
enum Repetition {
    /// `n` columns along `a`, `m` rows along `b`.
    Lattice(i64, i64, [i64; 2], [i64; 2]),
    /// Arbitrary displacements (the first is `(0, 0)`).
    Positions(Vec<[i64; 2]>),
}

impl Repetition {
    fn positions(&self) -> Vec<[i64; 2]> {
        match self {
            Repetition::Positions(p) => p.clone(),
            Repetition::Lattice(n, m, a, b) => {
                let mut out = Vec::new();
                for j in 0..*m {
                    for i in 0..*n {
                        out.push([i * a[0] + j * b[0], i * a[1] + j * b[1]]);
                    }
                }
                out
            }
        }
    }
}

/// A name given inline or by reference number.
#[derive(Clone, Debug)]
enum Name {
    Inline(String),
    Ref(u64),
}

#[derive(Clone, Debug)]
enum Value {
    Real(f64),
    UInt(u64),
    SInt(i64),
    Bytes(Vec<u8>),
    Ref(u64),
}

#[derive(Clone, Debug)]
struct RawProperty {
    name: Name,
    standard: bool,
    values: Vec<Value>,
}

#[derive(Clone, Copy, Debug)]
enum Extension {
    Flush,
    Half,
    Explicit(i64),
}

// Keep RawElement within one cache line: the large variants live behind boxes.
#[derive(Debug)]
enum Shape {
    Placement(Box<PlacementShape>),
    Rectangle {
        layer: u64,
        datatype: u64,
        width: i64,
        height: i64,
    },
    Polygon {
        layer: u64,
        datatype: u64,
        points: PointSpan,
    },
    Path(Box<PathShape>),
    Circle {
        layer: u64,
        datatype: u64,
        radius: i64,
    },
    Text(Box<TextShape>),
}

#[derive(Debug)]
struct PlacementShape {
    cell: Name,
    mag: f64,
    angle: f64,
    flip: bool,
}

#[derive(Debug)]
struct PathShape {
    layer: u64,
    datatype: u64,
    half_width: i64,
    start: Extension,
    end: Extension,
    points: PointSpan,
}

#[derive(Debug)]
struct TextShape {
    layer: u64,
    texttype: u64,
    string: Name,
}

#[derive(Debug)]
struct RawExtras {
    repetition: Option<Box<Repetition>>,
    properties: Vec<RawProperty>,
}

#[derive(Debug)]
struct RawElement {
    shape: Shape,
    at: [i64; 2],
    extras: Option<Box<RawExtras>>,
}

impl RawElement {
    #[inline]
    fn new(shape: Shape, at: [i64; 2], repetition: Option<Repetition>) -> Self {
        let extras = repetition.map(|repetition| {
            Box::new(RawExtras {
                repetition: Some(Box::new(repetition)),
                properties: Vec::new(),
            })
        });
        Self { shape, at, extras }
    }

    fn repetition(&self) -> Option<&Repetition> {
        self.extras.as_ref()?.repetition.as_deref()
    }

    fn properties(&self) -> &[RawProperty] {
        self.extras
            .as_ref()
            .map_or(&[], |extras| extras.properties.as_slice())
    }

    fn push_property(&mut self, property: RawProperty) {
        let extras = self.extras.get_or_insert_with(|| {
            Box::new(RawExtras {
                repetition: None,
                properties: Vec::new(),
            })
        });
        extras.properties.push(property);
    }
}

#[derive(Debug)]
struct RawCell {
    name: Name,
    elements: Vec<RawElement>,
    points: Vec<[i64; 2]>,
    properties: Vec<RawProperty>,
}

type ConvertedCell = (String, Option<(Info, Vec<Port>)>, Vec<Element>, usize, Bbox);

/// Where a `PROPERTY` record attaches.
#[derive(Clone, Copy, Debug, Default)]
enum Target {
    #[default]
    File,
    Cell,
    Element,
    /// A name record or other record that cannot carry model properties.
    Ignored,
}

#[derive(Clone, Copy, Debug, Default)]
struct PointSpan {
    start: u32,
    len: u32,
}

#[derive(Default)]
struct Modal {
    repetition: Option<Repetition>,
    placement_x: i64,
    placement_y: i64,
    placement_cell: Option<Name>,
    layer: Option<u64>,
    datatype: Option<u64>,
    textlayer: Option<u64>,
    texttype: Option<u64>,
    text_x: i64,
    text_y: i64,
    text_string: Option<Name>,
    geometry_x: i64,
    geometry_y: i64,
    relative: bool,
    geometry_w: Option<i64>,
    geometry_h: Option<i64>,
    polygon_points: Option<PointSpan>,
    path_half_width: Option<i64>,
    path_points: Option<PointSpan>,
    path_start: Option<i64>,
    path_end: Option<i64>,
    ctrapezoid_type: Option<u64>,
    circle_radius: Option<i64>,
    property_name: Option<Name>,
    property_values: Option<Vec<Value>>,
    property_standard: bool,
}

#[derive(Default)]
struct State {
    unit: f64,
    has_references: bool,
    table_offsets_in_end: bool,
    started: bool,
    ended: bool,
    cell_names: HashMap<u64, String>,
    text_strings: HashMap<u64, String>,
    property_names: HashMap<u64, String>,
    property_strings: HashMap<u64, Vec<u8>>,
    next_cell_name: u64,
    next_text_string: u64,
    next_property_name: u64,
    next_property_string: u64,
    file_properties: Vec<RawProperty>,
    cells: Vec<RawCell>,
    #[cfg(not(target_family = "wasm"))]
    pipeline: Option<Pipeline>,
    cell_requires_state: bool,
    target: Target,
    modal: Modal,
}

fn need<T: Clone>(value: &Option<T>, what: &str) -> Result<T> {
    value
        .clone()
        .ok_or_else(|| invalid_error(format!("undefined modal {what}")))
}

impl State {
    #[cfg(not(target_family = "wasm"))]
    fn dispatch_completed_cell(&mut self) {
        let Some(pipeline) = self.pipeline.as_mut() else {
            return;
        };
        if !pipeline.active {
            return;
        }
        if self.cell_requires_state {
            pipeline.active = false;
            return;
        }
        let Some(cell) = self.cells.pop() else {
            return;
        };
        let index = pipeline.next_index;
        pipeline.next_index += 1;
        let tx = pipeline.tx.clone();
        rayon::spawn(move || {
            let worker = State::default();
            let result = worker.convert_cell_geometry(&cell);
            let _ = tx.send((index, result));
        });
    }

    #[cfg(target_family = "wasm")]
    fn dispatch_completed_cell(&mut self) {}

    fn records(&mut self, c: &mut Cursor<'_>, in_cblock: bool) -> Result<()> {
        while !c.at_end() {
            if self.ended {
                return invalid("data after END record");
            }
            let id = c.uint()?;
            if !self.started && id != 1 && id != 0 {
                return invalid("missing START record");
            }
            match id {
                0 => {}
                1 => self.start(c)?,
                2 => {
                    if in_cblock {
                        return invalid("END inside CBLOCK");
                    }
                    self.end(c)?;
                    return Ok(());
                }
                3 | 4 => {
                    let name = c.string()?;
                    let number = self.number(c, id == 4, |s| &mut s.next_cell_name)?;
                    self.cell_names.insert(number, name);
                    self.target = Target::Ignored;
                }
                5 | 6 => {
                    let name = c.string()?;
                    let number = self.number(c, id == 6, |s| &mut s.next_text_string)?;
                    self.text_strings.insert(number, name);
                    self.target = Target::Ignored;
                }
                7 | 8 => {
                    let name = c.string()?;
                    let number = self.number(c, id == 8, |s| &mut s.next_property_name)?;
                    self.property_names.insert(number, name);
                    self.target = Target::Ignored;
                }
                9 | 10 => {
                    let value = c.bytes()?;
                    let number = self.number(c, id == 10, |s| &mut s.next_property_string)?;
                    self.property_strings.insert(number, value);
                    self.target = Target::Ignored;
                }
                11 | 12 => {
                    c.bytes()?;
                    for _ in 0..2 {
                        let kind = c.uint()?;
                        match kind {
                            0 => {}
                            1..=3 => {
                                c.uint()?;
                            }
                            4 => {
                                c.uint()?;
                                c.uint()?;
                            }
                            other => return invalid(format!("unknown interval type {other}")),
                        }
                    }
                    self.target = Target::Ignored;
                }
                13 | 14 => {
                    let (element_hint, point_hint) = self
                        .cells
                        .last()
                        .map_or((0, 0), |cell| (cell.elements.len(), cell.points.len()));
                    self.dispatch_completed_cell();
                    let name = if id == 13 {
                        Name::Ref(c.uint()?)
                    } else {
                        Name::Inline(c.string()?)
                    };
                    self.cell_requires_state = matches!(name, Name::Ref(_));
                    self.cells.push(RawCell {
                        name,
                        elements: Vec::with_capacity(element_hint),
                        points: Vec::with_capacity(point_hint),
                        properties: Vec::new(),
                    });
                    self.modal = Modal::default();
                    self.target = Target::Cell;
                }
                15 => self.modal.relative = false,
                16 => self.modal.relative = true,
                17 | 18 => self.placement(c, id == 18)?,
                19 => self.text(c)?,
                20 => self.rectangles(c)?,
                21 => self.polygon(c)?,
                22 => self.path(c)?,
                23..=25 => self.trapezoid(c, id)?,
                26 => self.ctrapezoid(c)?,
                27 => self.circle(c)?,
                28 => self.property(c)?,
                29 => {
                    let property = RawProperty {
                        name: need(&self.modal.property_name, "property name")?,
                        standard: self.modal.property_standard,
                        values: need(&self.modal.property_values, "property value list")?,
                    };
                    self.attach(property);
                }
                30 | 31 => {
                    c.uint()?;
                    c.bytes()?;
                    if id == 31 {
                        c.uint()?;
                    }
                    self.target = Target::Ignored;
                }
                32 => {
                    c.uint()?;
                    c.bytes()?;
                    self.target = Target::Ignored;
                }
                33 => self.xgeometry(c)?,
                34 => {
                    if in_cblock {
                        return invalid("nested CBLOCK");
                    }
                    let method = c.uint()?;
                    if method != 0 {
                        return invalid(format!("unknown CBLOCK compression {method}"));
                    }
                    let size =
                        usize::try_from(c.uint()?).map_err(|_| invalid_error("CBLOCK size"))?;
                    let compressed =
                        usize::try_from(c.uint()?).map_err(|_| invalid_error("CBLOCK size"))?;
                    let raw = c.take(compressed)?;
                    let data = miniz_oxide::inflate::decompress_to_vec_with_limit(raw, size)
                        .map_err(|e| invalid_error(format!("CBLOCK: {e:?}")))?;
                    if data.len() != size {
                        return invalid("CBLOCK size mismatch");
                    }
                    self.records(
                        &mut Cursor {
                            data: &data,
                            pos: 0,
                        },
                        true,
                    )?;
                }
                other => return invalid(format!("unknown record type {other}")),
            }
        }
        Ok(())
    }

    fn number(
        &mut self,
        c: &mut Cursor<'_>,
        explicit: bool,
        counter: fn(&mut Self) -> &mut u64,
    ) -> Result<u64> {
        if explicit {
            c.uint()
        } else {
            let slot = counter(self);
            let number = *slot;
            *slot += 1;
            Ok(number)
        }
    }

    fn start(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        if self.started {
            return invalid("second START record");
        }
        let version = c.string()?;
        if version != "1.0" {
            return invalid(format!("unsupported OASIS version {version:?}"));
        }
        self.unit = c.real()?;
        if !(self.unit.is_finite() && self.unit > 0.0) {
            return invalid("unit is not positive");
        }
        self.table_offsets_in_end = c.uint()? != 0;
        if !self.table_offsets_in_end {
            for _ in 0..12 {
                c.uint()?;
            }
        }
        self.started = true;
        self.target = Target::File;
        Ok(())
    }

    fn end(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        if self.table_offsets_in_end {
            for _ in 0..12 {
                c.uint()?;
            }
        }
        c.bytes()?;
        let scheme = c.uint()?;
        match scheme {
            0 => {}
            1 | 2 => {
                c.take(4)?;
            }
            other => return invalid(format!("unknown validation scheme {other}")),
        }
        self.ended = true;
        Ok(())
    }

    #[inline(always)]
    fn cell(&mut self) -> Result<&mut RawCell> {
        match self.cells.last_mut() {
            Some(cell) => Ok(cell),
            None => invalid("element outside a CELL"),
        }
    }

    #[inline(always)]
    fn coordinate(&mut self, c: &mut Cursor<'_>, present: bool, modal: Axis) -> Result<i64> {
        let relative = self.modal.relative;
        let slot = match modal {
            Axis::PlacementX => &mut self.modal.placement_x,
            Axis::PlacementY => &mut self.modal.placement_y,
            Axis::TextX => &mut self.modal.text_x,
            Axis::TextY => &mut self.modal.text_y,
            Axis::GeometryX => &mut self.modal.geometry_x,
            Axis::GeometryY => &mut self.modal.geometry_y,
        };
        if present {
            let v = c.sint()?;
            *slot = if relative {
                slot.checked_add(v)
                    .ok_or_else(|| invalid_error("coordinate overflow"))?
            } else {
                v
            };
        }
        Ok(*slot)
    }

    #[inline(always)]
    fn repetition(&mut self, c: &mut Cursor<'_>, present: bool) -> Result<Option<Repetition>> {
        if !present {
            return Ok(None);
        }
        let repetition = c.repetition(&self.modal.repetition)?;
        self.modal.repetition = Some(repetition.clone());
        Ok(Some(repetition))
    }

    #[inline(always)]
    fn push(&mut self, shape: Shape, at: [i64; 2], repetition: Option<Repetition>) -> Result<()> {
        self.cell()?
            .elements
            .push(RawElement::new(shape, at, repetition));
        self.target = Target::Element;
        Ok(())
    }

    #[inline(always)]
    fn layer_pair(&mut self, c: &mut Cursor<'_>, info: u8) -> Result<(u64, u64)> {
        let layer = if info & 1 != 0 {
            let value = c.uint()?;
            self.modal.layer = Some(value);
            value
        } else {
            self.modal
                .layer
                .ok_or_else(|| invalid_error("undefined modal layer"))?
        };
        let datatype = if info & 2 != 0 {
            let value = c.uint()?;
            self.modal.datatype = Some(value);
            value
        } else {
            self.modal
                .datatype
                .ok_or_else(|| invalid_error("undefined modal datatype"))?
        };
        Ok((layer, datatype))
    }

    fn placement(&mut self, c: &mut Cursor<'_>, general: bool) -> Result<()> {
        let info = c.byte()?;
        if info & 0x80 != 0 {
            self.modal.placement_cell = Some(if info & 0x40 != 0 {
                Name::Ref(c.uint()?)
            } else {
                Name::Inline(c.string()?)
            });
        }
        let cell = need(&self.modal.placement_cell, "placement cell")?;
        if matches!(cell, Name::Ref(_)) {
            self.cell_requires_state = true;
        }
        let (mag, angle) = if general {
            let mag = if info & 0x04 != 0 { c.real()? } else { 1.0 };
            let angle = if info & 0x02 != 0 { c.real()? } else { 0.0 };
            (mag, angle)
        } else {
            (1.0, f64::from((info >> 1) & 3) * 90.0)
        };
        let x = self.coordinate(c, info & 0x20 != 0, Axis::PlacementX)?;
        let y = self.coordinate(c, info & 0x10 != 0, Axis::PlacementY)?;
        let repetition = self.repetition(c, info & 0x08 != 0)?;
        self.has_references = true;
        self.push(
            Shape::Placement(Box::new(PlacementShape {
                cell,
                mag,
                angle,
                flip: info & 1 != 0,
            })),
            [x, y],
            repetition,
        )
    }

    fn text(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        if info & 0x40 != 0 {
            self.modal.text_string = Some(if info & 0x20 != 0 {
                Name::Ref(c.uint()?)
            } else {
                Name::Inline(c.string()?)
            });
        }
        let string = need(&self.modal.text_string, "text string")?;
        if matches!(string, Name::Ref(_)) {
            self.cell_requires_state = true;
        }
        if info & 1 != 0 {
            self.modal.textlayer = Some(c.uint()?);
        }
        if info & 2 != 0 {
            self.modal.texttype = Some(c.uint()?);
        }
        let layer = need(&self.modal.textlayer, "text layer")?;
        let texttype = need(&self.modal.texttype, "text type")?;
        let x = self.coordinate(c, info & 0x10 != 0, Axis::TextX)?;
        let y = self.coordinate(c, info & 0x08 != 0, Axis::TextY)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        self.push(
            Shape::Text(Box::new(TextShape {
                layer,
                texttype,
                string,
            })),
            [x, y],
            repetition,
        )
    }

    #[inline(always)]
    fn geometry_position(&mut self, c: &mut Cursor<'_>, info: u8) -> Result<[i64; 2]> {
        let x = self.coordinate(c, info & 0x10 != 0, Axis::GeometryX)?;
        let y = self.coordinate(c, info & 0x08 != 0, Axis::GeometryY)?;
        Ok([x, y])
    }

    fn store_points(&mut self, points: &[[i64; 2]]) -> Result<PointSpan> {
        let cell = self.cell()?;
        let start =
            u32::try_from(cell.points.len()).map_err(|_| invalid_error("point arena overflow"))?;
        let len = u32::try_from(points.len()).map_err(|_| invalid_error("point arena overflow"))?;
        cell.points.extend_from_slice(points);
        Ok(PointSpan { start, len })
    }

    fn polygon_at(
        &mut self,
        layer: u64,
        datatype: u64,
        points: PointSpan,
        at: [i64; 2],
        repetition: Option<Repetition>,
    ) -> Result<()> {
        self.push(
            Shape::Polygon {
                layer,
                datatype,
                points,
            },
            at,
            repetition,
        )
    }

    fn rectangles(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let mut info = c.byte()?;
        if info != 0x7B || self.modal.relative {
            return self.rectangle_after_info(c, info);
        }
        let mut layer;
        let mut datatype;
        let mut width;
        let mut height;
        let mut x;
        let mut y;
        let mut fallback = None;
        {
            let cell = self.cell()?;
            loop {
                layer = c.uint()?;
                datatype = c.uint()?;
                width = magnitude(c.uint()?)?;
                height = magnitude(c.uint()?)?;
                x = c.sint()?;
                y = c.sint()?;
                cell.elements.push(RawElement::new(
                    Shape::Rectangle {
                        layer,
                        datatype,
                        width,
                        height,
                    },
                    [x, y],
                    None,
                ));
                let Some(&next) = c.data.get(c.pos) else {
                    break;
                };
                if next != 20 {
                    break;
                }
                c.pos += 1;
                info = c.byte()?;
                if info != 0x7B {
                    fallback = Some(info);
                    break;
                }
            }
        }
        self.modal.layer = Some(layer);
        self.modal.datatype = Some(datatype);
        self.modal.geometry_w = Some(width);
        self.modal.geometry_h = Some(height);
        self.modal.geometry_x = x;
        self.modal.geometry_y = y;
        self.target = Target::Element;
        if let Some(info) = fallback {
            return self.rectangle_after_info(c, info);
        }
        Ok(())
    }

    fn rectangle_after_info(&mut self, c: &mut Cursor<'_>, info: u8) -> Result<()> {
        let (layer, datatype) = self.layer_pair(c, info)?;
        if info & 0x40 != 0 {
            self.modal.geometry_w = Some(magnitude(c.uint()?)?);
        }
        let w = need(&self.modal.geometry_w, "geometry width")?;
        let h = if info & 0x80 != 0 {
            if info & 0x20 != 0 {
                return invalid("square RECTANGLE with a height");
            }
            w
        } else {
            if info & 0x20 != 0 {
                self.modal.geometry_h = Some(magnitude(c.uint()?)?);
            }
            need(&self.modal.geometry_h, "geometry height")?
        };
        self.modal.geometry_h = Some(h);
        let at = self.geometry_position(c, info)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        self.push(
            Shape::Rectangle {
                layer,
                datatype,
                width: w,
                height: h,
            },
            at,
            repetition,
        )
    }

    fn polygon(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        let (layer, datatype) = self.layer_pair(c, info)?;
        if info & 0x20 != 0 {
            let span = {
                let cell = self.cell()?;
                let start = u32::try_from(cell.points.len())
                    .map_err(|_| invalid_error("point arena overflow"))?;
                let len_before = cell.points.len();
                c.point_list_into(true, &mut cell.points)?;
                let len = u32::try_from(cell.points.len() - len_before)
                    .map_err(|_| invalid_error("point arena overflow"))?;
                PointSpan { start, len }
            };
            self.modal.polygon_points = Some(span);
        }
        let points = need(&self.modal.polygon_points, "polygon point list")?;
        let at = self.geometry_position(c, info)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        self.polygon_at(layer, datatype, points, at, repetition)
    }

    fn path(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        let (layer, datatype) = self.layer_pair(c, info)?;
        if info & 0x40 != 0 {
            self.modal.path_half_width = Some(magnitude(c.uint()?)?);
        }
        let half_width = need(&self.modal.path_half_width, "path half-width")?;
        let (mut start, mut end) = (None, None);
        if info & 0x80 != 0 {
            let scheme = c.uint()?;
            start = Some(extension(c, (scheme >> 2) & 3)?);
            end = Some(extension(c, scheme & 3)?);
        }
        let resolve =
            |e: Option<Option<Extension>>, modal: &mut Option<i64>| -> Result<Extension> {
                match e.flatten() {
                    Some(Extension::Explicit(v)) => {
                        *modal = Some(v);
                        Ok(Extension::Explicit(v))
                    }
                    Some(Extension::Flush) => {
                        *modal = Some(0);
                        Ok(Extension::Flush)
                    }
                    Some(Extension::Half) => {
                        *modal = Some(half_width);
                        Ok(Extension::Half)
                    }
                    None => Ok(Extension::Explicit(need(modal, "path extension")?)),
                }
            };
        let start = resolve(start, &mut self.modal.path_start)?;
        let end = resolve(end, &mut self.modal.path_end)?;
        if info & 0x20 != 0 {
            let span = {
                let cell = self.cell()?;
                let start = u32::try_from(cell.points.len())
                    .map_err(|_| invalid_error("point arena overflow"))?;
                let len_before = cell.points.len();
                c.point_list_into(false, &mut cell.points)?;
                let len = u32::try_from(cell.points.len() - len_before)
                    .map_err(|_| invalid_error("point arena overflow"))?;
                PointSpan { start, len }
            };
            self.modal.path_points = Some(span);
        }
        let points = need(&self.modal.path_points, "path point list")?;
        let at = self.geometry_position(c, info)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        self.push(
            Shape::Path(Box::new(PathShape {
                layer,
                datatype,
                half_width,
                start,
                end,
                points,
            })),
            at,
            repetition,
        )
    }

    fn trapezoid(&mut self, c: &mut Cursor<'_>, id: u64) -> Result<()> {
        let info = c.byte()?;
        let (layer, datatype) = self.layer_pair(c, info)?;
        if info & 0x40 != 0 {
            self.modal.geometry_w = Some(magnitude(c.uint()?)?);
        }
        if info & 0x20 != 0 {
            self.modal.geometry_h = Some(magnitude(c.uint()?)?);
        }
        let w = need(&self.modal.geometry_w, "geometry width")?;
        let h = need(&self.modal.geometry_h, "geometry height")?;
        let a = if id == 23 || id == 24 { c.sint()? } else { 0 };
        let b = if id == 23 || id == 25 { c.sint()? } else { 0 };
        let at = self.geometry_position(c, info)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        let points = if info & 0x80 == 0 {
            vec![
                [(-a).max(0), 0],
                [a.max(0), h],
                [w - (-b).max(0), h],
                [w - b.max(0), 0],
            ]
        } else {
            vec![
                [0, a.max(0)],
                [0, h - (-b).max(0)],
                [w, h - b.max(0)],
                [w, (-a).max(0)],
            ]
        };
        let points = self.store_points(&points)?;
        self.polygon_at(layer, datatype, points, at, repetition)
    }

    fn ctrapezoid(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        let (layer, datatype) = self.layer_pair(c, info)?;
        if info & 0x80 != 0 {
            self.modal.ctrapezoid_type = Some(c.uint()?);
        }
        if info & 0x40 != 0 {
            self.modal.geometry_w = Some(magnitude(c.uint()?)?);
        }
        if info & 0x20 != 0 {
            self.modal.geometry_h = Some(magnitude(c.uint()?)?);
        }
        let kind = need(&self.modal.ctrapezoid_type, "ctrapezoid type")?;
        let at = self.geometry_position(c, info)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        let (w, h) = match kind {
            16..=19 | 25 => {
                let w = need(&self.modal.geometry_w, "geometry width")?;
                (w, w)
            }
            20 | 21 => {
                let h = need(&self.modal.geometry_h, "geometry height")?;
                (2 * h, h)
            }
            22 | 23 => {
                let w = need(&self.modal.geometry_w, "geometry width")?;
                (w, 2 * w)
            }
            _ => (
                need(&self.modal.geometry_w, "geometry width")?,
                need(&self.modal.geometry_h, "geometry height")?,
            ),
        };
        let points: Vec<[i64; 2]> = match kind {
            0 => vec![[0, 0], [0, h], [w - h, h], [w, 0]],
            1 => vec![[0, 0], [0, h], [w, h], [w - h, 0]],
            2 => vec![[0, 0], [h, h], [w, h], [w, 0]],
            3 => vec![[h, 0], [0, h], [w, h], [w, 0]],
            4 => vec![[0, 0], [h, h], [w - h, h], [w, 0]],
            5 => vec![[h, 0], [0, h], [w, h], [w - h, 0]],
            6 => vec![[0, 0], [h, h], [w, h], [w - h, 0]],
            7 => vec![[h, 0], [0, h], [w - h, h], [w, 0]],
            8 => vec![[0, 0], [0, h], [w, h - w], [w, 0]],
            9 => vec![[0, 0], [0, h - w], [w, h], [w, 0]],
            10 => vec![[0, 0], [0, h], [w, h], [w, w]],
            11 => vec![[w, 0], [0, w], [0, h], [w, h]],
            12 => vec![[0, 0], [0, h], [w, h - w], [w, w]],
            13 => vec![[w, 0], [0, w], [0, h - w], [w, h]],
            14 => vec![[0, 0], [0, h - w], [w, h], [w, w]],
            15 => vec![[w, 0], [0, w], [0, h], [w, h - w]],
            16 => vec![[0, 0], [0, w], [w, 0]],
            17 => vec![[0, 0], [0, w], [w, w]],
            18 => vec![[0, 0], [w, w], [w, 0]],
            19 => vec![[w, 0], [0, w], [w, w]],
            20 => vec![[0, 0], [h, h], [2 * h, 0]],
            21 => vec![[h, 0], [0, h], [2 * h, h]],
            22 => vec![[0, 0], [0, 2 * w], [w, w]],
            23 => vec![[w, 0], [0, w], [w, 2 * w]],
            24 | 25 => vec![[0, 0], [0, h], [w, h], [w, 0]],
            other => return invalid(format!("unknown ctrapezoid type {other}")),
        };
        self.modal.geometry_w = Some(w);
        self.modal.geometry_h = Some(h);
        let points = self.store_points(&points)?;
        self.polygon_at(layer, datatype, points, at, repetition)
    }

    fn circle(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        let (layer, datatype) = self.layer_pair(c, info)?;
        if info & 0x20 != 0 {
            self.modal.circle_radius = Some(magnitude(c.uint()?)?);
        }
        let radius = need(&self.modal.circle_radius, "circle radius")?;
        let at = self.geometry_position(c, info)?;
        let repetition = self.repetition(c, info & 0x04 != 0)?;
        self.push(
            Shape::Circle {
                layer,
                datatype,
                radius,
            },
            at,
            repetition,
        )
    }

    fn xgeometry(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        c.uint()?;
        self.layer_pair(c, info)?;
        c.bytes()?;
        self.geometry_position(c, info)?;
        self.repetition(c, info & 0x04 != 0)?;
        self.target = Target::Ignored;
        Ok(())
    }

    fn property(&mut self, c: &mut Cursor<'_>) -> Result<()> {
        let info = c.byte()?;
        if info & 0x04 != 0 {
            self.modal.property_name = Some(if info & 0x02 != 0 {
                Name::Ref(c.uint()?)
            } else {
                Name::Inline(c.string()?)
            });
        }
        let name = need(&self.modal.property_name, "property name")?;
        let values = if info & 0x08 != 0 {
            need(&self.modal.property_values, "property value list")?
        } else {
            let mut count = u64::from(info >> 4);
            if count == 15 {
                count = c.uint()?;
            }
            let mut values = Vec::new();
            for _ in 0..count {
                let kind = c.uint()?;
                values.push(match kind {
                    0..=7 => Value::Real(c.real_of(kind)?),
                    8 => Value::UInt(c.uint()?),
                    9 => Value::SInt(c.sint()?),
                    10..=12 => Value::Bytes(c.bytes()?),
                    13..=15 => Value::Ref(c.uint()?),
                    other => return invalid(format!("unknown property value type {other}")),
                });
            }
            values
        };
        let standard = info & 1 != 0;
        self.modal.property_values = Some(values.clone());
        self.modal.property_standard = standard;
        self.attach(RawProperty {
            name,
            standard,
            values,
        });
        Ok(())
    }

    fn attach(&mut self, property: RawProperty) {
        match self.target {
            Target::File => self.file_properties.push(property),
            Target::Cell => {
                self.cell_requires_state = true;
                if let Some(cell) = self.cells.last_mut() {
                    cell.properties.push(property);
                }
            }
            Target::Element => {
                self.cell_requires_state = true;
                if let Some(element) = self.cells.last_mut().and_then(|c| c.elements.last_mut()) {
                    element.push_property(property);
                }
            }
            Target::Ignored => {}
        }
    }

    fn name<'a>(table: &'a HashMap<u64, String>, name: &'a Name, what: &str) -> Result<&'a str> {
        match name {
            Name::Inline(s) => Ok(s),
            Name::Ref(n) => table
                .get(n)
                .map(String::as_str)
                .ok_or_else(|| invalid_error(format!("undefined {what} reference {n}"))),
        }
    }

    fn value_string(&self, value: &Value) -> Result<Option<String>> {
        Ok(match value {
            Value::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
            Value::Ref(n) => Some(
                self.property_strings
                    .get(n)
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .ok_or_else(|| invalid_error(format!("undefined property string {n}")))?,
            ),
            _ => None,
        })
    }

    /// The `KLAYOUT_CONTEXT` lines of a property list.
    fn context(&self, properties: &[RawProperty]) -> Result<Vec<String>> {
        let mut lines = Vec::new();
        for property in properties {
            if Self::name(&self.property_names, &property.name, "property name")?
                != CONTEXT_PROPERTY
            {
                continue;
            }
            for value in &property.values {
                if let Some(line) = self.value_string(value)? {
                    lines.push(line);
                }
            }
        }
        Ok(lines)
    }

    /// Element properties from `S_GDS_PROPERTY` standard properties.
    fn element_properties(&self, properties: &[RawProperty]) -> Result<Vec<Property>> {
        let mut out = Vec::new();
        for property in properties {
            if !property.standard
                || Self::name(&self.property_names, &property.name, "property name")?
                    != GDS_PROPERTY
            {
                continue;
            }
            let [attr, value] = property.values.as_slice() else {
                return invalid("S_GDS_PROPERTY needs two values");
            };
            let attr = match attr {
                Value::UInt(v) => i16::try_from(*v).ok(),
                Value::SInt(v) => i16::try_from(*v).ok(),
                Value::Real(v) if v.fract() == 0.0 => i16::try_from(*v as i64).ok(),
                _ => None,
            }
            .ok_or_else(|| invalid_error("S_GDS_PROPERTY attribute"))?;
            let Some(value) = self.value_string(value)? else {
                return invalid("S_GDS_PROPERTY value is not a string");
            };
            out.push(Property { attr, value });
        }
        Ok(out)
    }

    fn finish(mut self, read_metadata: bool) -> Result<Library> {
        #[cfg(not(target_family = "wasm"))]
        let pipeline = self.pipeline.take();
        // Layout-level `KLAYOUT_CONTEXT` has no place in the model, which
        // carries metadata per cell (as GDS ingest does); only gdsfactory's
        // cross-section and layer-enclosure entries are read from it, to name a
        // foreign port's profile.
        let units = Units {
            db_in_user: decimal_unit(1.0 / self.unit),
            db_in_meters: decimal_unit(1e-6 / self.unit),
        };
        let file_lines = if read_metadata {
            self.context(&self.file_properties)?
        } else {
            Vec::new()
        };
        let profiles = foreign_profiles(file_lines.iter().map(String::as_str));
        let convert_cell = |cell: &RawCell| -> Result<ConvertedCell> {
            let name = Self::name(&self.cell_names, &cell.name, "cell name")?.to_owned();
            let lines = if read_metadata {
                self.context(&cell.properties)?
            } else {
                Vec::new()
            };
            let mut cell_discarded = 0;
            let cell_metadata = if lines.is_empty() {
                None
            } else {
                Some(metadata_from_lines(
                    lines.iter().map(String::as_str),
                    &profiles,
                    units,
                    &name,
                    &mut cell_discarded,
                )?)
            };
            let mut elements = Vec::with_capacity(cell.elements.len());
            let mut bbox = Bbox::EMPTY;
            for element in &cell.elements {
                self.convert(element, &cell.points, &mut elements, &mut bbox)?;
            }
            Ok((name, cell_metadata, elements, cell_discarded, bbox))
        };
        #[cfg(not(target_family = "wasm"))]
        let mut pipelined = if let Some(pipeline) = pipeline {
            let count = pipeline.next_index;
            drop(pipeline.tx);
            let rx = pipeline
                .rx
                .into_inner()
                .map_err(|_| invalid_error("OASIS cell conversion task failed"))?;
            let mut received = Vec::with_capacity(count);
            for _ in 0..count {
                let (index, result) = rx
                    .recv()
                    .map_err(|_| invalid_error("OASIS cell conversion task failed"))?;
                received.push((index, result));
            }
            received.sort_unstable_by_key(|(index, _)| *index);
            received
                .into_iter()
                .map(|(_, result)| result)
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        #[cfg(not(target_family = "wasm"))]
        let converted = {
            let total_elements: usize = self.cells.iter().map(|cell| cell.elements.len()).sum();
            if self.cells.len() > 1
                && total_elements >= READ_PARALLEL_MIN_ELEMENTS
                && rayon::current_num_threads() > 1
            {
                use rayon::prelude::*;
                self.cells
                    .par_iter()
                    .map(&convert_cell)
                    .collect::<Result<Vec<_>>>()?
            } else {
                self.cells
                    .iter()
                    .map(&convert_cell)
                    .collect::<Result<Vec<_>>>()?
            }
        };
        #[cfg(target_family = "wasm")]
        let converted = self
            .cells
            .iter()
            .map(&convert_cell)
            .collect::<Result<Vec<_>>>()?;
        #[cfg(not(target_family = "wasm"))]
        let converted = if pipelined.is_empty() {
            converted
        } else {
            pipelined.extend(converted);
            pipelined
        };
        let mut discarded = 0;
        let mut metadata: HashMap<String, (Info, Vec<Port>)> = HashMap::new();
        let mut cells = Vec::with_capacity(converted.len());
        let mut leaf_bboxes = Vec::with_capacity(converted.len());
        for (name, cell_metadata, elements, cell_discarded, bbox) in converted {
            if let Some(cell_metadata) = cell_metadata {
                metadata.insert(name.clone(), cell_metadata);
            }
            discarded += cell_discarded;
            cells.push((name, [0i16; 12], elements));
            leaf_bboxes.push(bbox);
        }
        let header = LibraryHeader {
            version: 600,
            name: "LIB".into(),
            timestamps: [0; 12],
            units,
            reflibs: None,
            fonts: None,
            attrtable: None,
            generations: None,
        };
        let mut library = assemble_with_references(
            header,
            metadata,
            cells,
            self.has_references,
            Some(leaf_bboxes),
        )?;
        library.discarded_origins = discarded;
        Ok(library)
    }

    #[cfg(not(target_family = "wasm"))]
    fn convert_cell_geometry(&self, cell: &RawCell) -> Result<ConvertedCell> {
        let name = Self::name(&self.cell_names, &cell.name, "cell name")?.to_owned();
        let mut elements = Vec::with_capacity(cell.elements.len());
        let mut bbox = Bbox::EMPTY;
        for element in &cell.elements {
            self.convert(element, &cell.points, &mut elements, &mut bbox)?;
        }
        Ok((name, None, elements, 0, bbox))
    }

    fn convert(
        &self,
        element: &RawElement,
        arena: &[[i64; 2]],
        out: &mut Vec<Element>,
        bbox: &mut Bbox,
    ) -> Result<()> {
        let props = self.element_properties(element.properties())?;
        let [x, y] = element.at;
        if let Shape::Placement(placement) = &element.shape {
            let PlacementShape {
                cell,
                mag,
                angle,
                flip,
            } = &**placement;
            let sname = Self::name(&self.cell_names, cell, "cell name")?.to_owned();
            let strans = (*flip || *angle != 0.0 || *mag != 1.0).then_some(Strans {
                reflection: *flip,
                abs_mag: false,
                abs_angle: false,
                mag: *mag,
                angle: *angle,
            });
            let lattice = match element.repetition() {
                Some(Repetition::Lattice(n, m, a, b))
                    if (*n > 1 || *m > 1)
                        && *n <= i64::from(i16::MAX)
                        && *m <= i64::from(i16::MAX) =>
                {
                    Some((*n, *m, *a, *b))
                }
                _ => None,
            };
            if let Some((n, m, a, b)) = lattice {
                let xy = [x, y, x + n * a[0], y + n * a[1], x + m * b[0], y + m * b[1]];
                out.push(Element::Aref(Aref {
                    elflags: None,
                    plex: None,
                    sname,
                    target: None,
                    strans,
                    colrow: (n as i16, m as i16),
                    xy: xy.iter().map(|&v| coordinate(v)).collect::<Result<_>>()?,
                    props,
                }));
                return Ok(());
            }
            for &[dx, dy] in self.positions(element).as_ref() {
                out.push(Element::Sref(Sref {
                    elflags: None,
                    plex: None,
                    sname: sname.clone(),
                    target: None,
                    strans,
                    origin: [coordinate(x + dx)?, coordinate(y + dy)?],
                    props: props.clone(),
                    exact: None,
                }));
            }
            return Ok(());
        }
        for &[dx, dy] in self.positions(element).as_ref() {
            let (converted, element_bbox) =
                self.convert_one(element, arena, x + dx, y + dy, props.clone())?;
            *bbox = bbox.union(element_bbox);
            out.push(converted);
        }
        Ok(())
    }

    fn convert_one(
        &self,
        element: &RawElement,
        arena: &[[i64; 2]],
        ox: i64,
        oy: i64,
        props: Vec<Property>,
    ) -> Result<(Element, Bbox)> {
        let shift = |points: &[[i64; 2]]| -> Result<Vec<i32>> {
            let mut xy = Vec::with_capacity(points.len() * 2);
            for p in points {
                xy.push(coordinate(p[0] + ox)?);
                xy.push(coordinate(p[1] + oy)?);
            }
            Ok(xy)
        };
        Ok(match &element.shape {
            Shape::Placement(_) => unreachable!("placements handled above"),
            Shape::Rectangle {
                layer,
                datatype,
                width,
                height,
            } => {
                let (w, h) = (*width, *height);
                let top = coordinate(oy + h)?;
                let right = coordinate(ox + w)?;
                let left = coordinate(ox)?;
                let bottom = coordinate(oy)?;
                let geometry = if w == 0 {
                    Contours::from_xy_slice(&[left, bottom, left, top, right, top, left, bottom])
                } else {
                    Contours::from_xy_slice(&[
                        left, bottom, left, top, right, top, right, bottom, left, bottom,
                    ])
                };
                let bbox = Bbox {
                    min: [left.min(right), bottom.min(top)],
                    max: [left.max(right), bottom.max(top)],
                };
                let converted = Element::Boundary(Boundary {
                    elflags: None,
                    plex: None,
                    layer: number(*layer)?,
                    datatype: number(*datatype)?,
                    geometry,
                    props,
                });
                (converted, bbox)
            }
            Shape::Polygon {
                layer,
                datatype,
                points,
            } => {
                let points = &arena[points.start as usize..][..points.len as usize];
                let closed = points.len() > 1 && points.first() == points.last();
                let count = points.len() + usize::from(!closed && !points.is_empty());
                let mut xy = Vec::with_capacity(count * 2);
                let (mut min_x, mut min_y) = (i32::MAX, i32::MAX);
                let (mut max_x, mut max_y) = (i32::MIN, i32::MIN);
                for p in points {
                    let x = coordinate(p[0] + ox)?;
                    let y = coordinate(p[1] + oy)?;
                    xy.push(x);
                    xy.push(y);
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
                if !closed {
                    if let Some(&first) = points.first() {
                        xy.push(coordinate(first[0] + ox)?);
                        xy.push(coordinate(first[1] + oy)?);
                    }
                }
                let bbox = if xy.is_empty() {
                    Bbox::EMPTY
                } else {
                    Bbox {
                        min: [min_x, min_y],
                        max: [max_x, max_y],
                    }
                };
                let converted = Element::Boundary(Boundary {
                    elflags: None,
                    plex: None,
                    layer: number(*layer)?,
                    datatype: number(*datatype)?,
                    geometry: xy.into(),
                    props,
                });
                (converted, bbox)
            }
            Shape::Path(path) => {
                let PathShape {
                    layer,
                    datatype,
                    half_width,
                    start,
                    end,
                    points,
                } = &**path;
                let points = &arena[points.start as usize..][..points.len as usize];
                let (pathtype, bgn_extn, end_extn) = match (*start, *end) {
                    (Extension::Flush, Extension::Flush) => (0, None, None),
                    (Extension::Half, Extension::Half) => (2, None, None),
                    _ => {
                        let value = |e: &Extension| match e {
                            Extension::Flush => 0,
                            Extension::Half => *half_width,
                            Extension::Explicit(v) => *v,
                        };
                        match (value(start), value(end)) {
                            (0, 0) => (0, None, None),
                            (s, e) if s == *half_width && e == *half_width => (2, None, None),
                            (s, e) => (4, Some(coordinate(s)?), Some(coordinate(e)?)),
                        }
                    }
                };
                let path = Path {
                    elflags: None,
                    plex: None,
                    layer: number(*layer)?,
                    datatype: number(*datatype)?,
                    pathtype: Some(pathtype),
                    width: Some(coordinate(2 * half_width)?),
                    bgn_extn,
                    end_extn,
                    xy: shift(points)?,
                    props,
                };
                let bbox = path.stroked_bbox();
                (Element::Path(path), bbox)
            }
            Shape::Circle {
                layer,
                datatype,
                radius,
            } => {
                let path = Path {
                    elflags: None,
                    plex: None,
                    layer: number(*layer)?,
                    datatype: number(*datatype)?,
                    pathtype: Some(1),
                    width: Some(coordinate(2 * radius)?),
                    bgn_extn: None,
                    end_extn: None,
                    xy: shift(&[[0, 0]])?,
                    props,
                };
                let bbox = path.stroked_bbox();
                (Element::Path(path), bbox)
            }
            Shape::Text(text) => {
                let TextShape {
                    layer,
                    texttype,
                    string,
                } = &**text;
                let origin = [coordinate(ox)?, coordinate(oy)?];
                let converted = Element::Text(Text {
                    elflags: None,
                    plex: None,
                    layer: number(*layer)?,
                    texttype: number(*texttype)?,
                    presentation: None,
                    pathtype: None,
                    width: None,
                    strans: None,
                    origin,
                    string: Self::name(&self.text_strings, string, "text string")?.to_owned(),
                    props,
                });
                let bbox = Bbox {
                    min: origin,
                    max: origin,
                };
                (converted, bbox)
            }
        })
    }

    fn positions<'a>(&self, element: &'a RawElement) -> Cow<'a, [[i64; 2]]> {
        match element.repetition() {
            None => Cow::Borrowed(&ORIGIN),
            Some(Repetition::Positions(positions)) => Cow::Borrowed(positions),
            Some(repetition) => Cow::Owned(repetition.positions()),
        }
    }
}

#[derive(Clone, Copy)]
enum Axis {
    PlacementX,
    PlacementY,
    TextX,
    TextY,
    GeometryX,
    GeometryY,
}

#[inline(always)]
fn magnitude(value: u64) -> Result<i64> {
    i64::try_from(value).map_err(|_| dimension_overflow())
}

#[cold]
#[inline(never)]
fn dimension_overflow() -> Box<OasisReadError> {
    invalid_error("dimension overflow")
}

/// The intended decimal of a database unit: the ratio round-trips through
/// division with a one-or-two-ulp error (e.g. `1e-6 / 1000` is
/// `9.999999999999999e-10`), so round to 15 significant digits (below f64's
/// 15.95-digit precision, far above any real grid's) to recover it.
fn decimal_unit(value: f64) -> f64 {
    if !value.is_finite() || value == 0.0 {
        return value;
    }
    let exponent = value.abs().log10().floor() as i32;
    let digits = (15 - exponent - 1).max(0) as usize;
    format!("{value:.digits$}").parse().unwrap_or(value)
}

fn extension(c: &mut Cursor<'_>, scheme: u64) -> Result<Option<Extension>> {
    Ok(match scheme {
        0 => None,
        1 => Some(Extension::Flush),
        2 => Some(Extension::Half),
        _ => Some(Extension::Explicit(c.sint()?)),
    })
}

#[inline(always)]
fn coordinate(value: i64) -> Result<i32> {
    i32::try_from(value).map_err(|_| coordinate_overflow(value))
}

#[cold]
#[inline(never)]
fn coordinate_overflow(value: i64) -> Box<OasisReadError> {
    invalid_error(format!("coordinate {value} exceeds 32 bits"))
}

#[inline(always)]
fn number(value: u64) -> Result<i16> {
    i16::try_from(value).map_err(|_| number_overflow(value))
}

#[cold]
#[inline(never)]
fn number_overflow(value: u64) -> Box<OasisReadError> {
    invalid_error(format!("layer or type number {value} exceeds 16 bits"))
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use super::{RawElement, Shape};

    #[test]
    fn raw_element_is_compact() {
        assert!(size_of::<RawElement>() <= 64);
        assert!(size_of::<Shape>() <= 40);
    }
}
