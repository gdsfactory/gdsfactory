//! Writing a [`Library`] back out as a GDSII byte stream.
//!
//! This is the inverse of [`crate::ingest`]: it maps the domain model onto the
//! vendored `gdsii` crate's event stream ([`gdsii::parser::GdsEvent`]) and lets
//! its writer serialize it. Elements are written in order, each followed by its
//! `PROPATTR`/`PROPVALUE` properties, so properties land inside the right
//! `ENDEL`.
//!
//! Ports and connectivity are not separate GDS records: by convention they are
//! `Text` elements on a designated layer carrying properties (see
//! [`crate::ports`]). Because [`Library`] keeps those texts in `elements`,
//! writing the elements round-trips ports without special handling.

use gdsii::parser::{
    Aref as PAref, Boundary as PBoundary, Element as PElement, GdsBox as PBox, GdsEvent,
    LibraryBegin as PLibraryBegin, Node as PNode, Path as PPath, Property as PProperty,
    Sref as PSref, Strans as PStrans, StructureBegin as PStructureBegin, Text as PText, XyCoords,
};
use gdsii::writer::GdsWriter;
use gdsii::{
    DataType, GdsEightByteReal, RecordType, I16, I32, MAX_XY_POINTS_PER_RECORD,
    PORTABLE_XY_POINTS_PER_RECORD,
};
use rayon::prelude::*;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::conventions::leaf;
use crate::definition::{parse_cell_name, ParamValue, Params};
use crate::fracture::fracture;
use crate::info::InfoValue;
use crate::meta::{serialize_property, MetaValue, CONTEXT_CELL, INFO_KEY, SETTINGS_KEY};
use crate::model::{Boundary, Cell, CellId, Element, Library, LibraryParts, Property, Strans};
use crate::ports::{port_to_meta_with_units, PORTS_PREFIX};

/// Handling for distinct structures with the same requested export name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NameCollision {
    /// Allocate a unique deterministic suffix.
    #[default]
    Suffix,
    /// Refuse to serialize the layout.
    Error,
}

/// Options controlling how a [`Library`] is written as GDSII.
#[derive(Clone, Debug, PartialEq)]
pub struct GdsWriteOptions {
    /// Write a `$$$CONTEXT_INFO$$$` structure carrying each cell's `info`,
    /// ports and settings. The default; `false` writes a
    /// geometry-only file.
    ///
    pub metadata: bool,
    /// The frozen settings to write per cell name.
    /// Empty by default: the store keeps no settings, so a caller that has
    /// them (the Python `write_gds`) supplies them. A cell absent here writes
    /// none.
    ///
    pub settings: BTreeMap<String, Params>,
    /// Write parameterized cell names — `<project>.<leaf>_<P><value>…` — for a
    /// cell whose name parses as `<factory>$<key>` and whose settings are
    /// supplied, instead of the content-addressed name. The
    /// default. A cell with no settings keeps its name.
    ///
    pub parameterized_names: bool,
    /// Restrict structure names to ASCII letters, digits and underscores,
    /// shortening with a hash when necessary. At least 10 when specified.
    pub max_name_length: Option<usize>,
    /// Resolve conflicts after spelling, sanitizing and shortening.
    pub on_name_collision: NameCollision,
    /// The project name prefixed to a parameterized name (`demo.straight_L10`),
    /// from `[project].name`. `None` (the default) writes no prefix.
    pub project: Option<String>,
    /// The declared parameter order per cell name, from the store's schema: the signature order the parameters are spelled in. A
    /// cell absent here falls back to its settings' sorted order.
    ///
    pub param_order: BTreeMap<String, Vec<String>>,
    /// Maximum number of vertices (including the closing point) written in one
    /// GDS `BOUNDARY` `XY` record before fracturing it into smaller boundaries.
    /// Defaults to [`gdsii::PORTABLE_XY_POINTS_PER_RECORD`] (4094, keeping each
    /// record under the signed 16-bit limit `0x7FFF`); may be set from 4 up to
    /// [`gdsii::MAX_XY_POINTS_PER_RECORD`] (8190). Ignored by OASIS export.
    pub max_points: usize,
}

impl Default for GdsWriteOptions {
    fn default() -> Self {
        Self {
            metadata: true,
            settings: BTreeMap::new(),
            parameterized_names: true,
            max_name_length: None,
            on_name_collision: NameCollision::Suffix,
            project: None,
            param_order: BTreeMap::new(),
            max_points: PORTABLE_XY_POINTS_PER_RECORD,
        }
    }
}

/// Re-exported writer error, so callers need not depend on `gdsii`.
pub use gdsii::writer::WriteError as GdsWriteError;

/// Serializes an entire library to GDSII bytes.
///
/// # Errors
///
/// Returns [`GdsWriteError`] on an I/O (in-memory) failure, a magnification or
/// angle not representable as a GDS real, or an oversized record.
pub fn to_gds(library: &Library) -> Result<Vec<u8>, GdsWriteError> {
    to_gds_with_options(library, &GdsWriteOptions::default())
}

/// A parameter name's label: the uppercase first letter of every
/// `_`-separated word (gdsfactory's `join_first_letters`), so `cross_section`
/// reads `CS` and `length` reads `L`.
fn param_label(name: &str) -> String {
    name.split('_')
        .filter_map(|word| word.chars().next())
        .flat_map(char::to_uppercase)
        .collect()
}

/// gdsfactory's `clean_name`: the characters its map replaces, dropped or
/// rewritten, so a value is representable in a cell name.
fn clean_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        match ch {
            '=' | '(' | ')' | '[' | ']' | '<' | '>' => {}
            // Any whitespace, including a newline from a text parameter, is a
            // separator: a cell name cannot carry one.
            ',' | ':' => out.push('_'),
            _ if ch.is_whitespace() => out.push('_'),
            '-' => out.push('m'),
            '.' => out.push('p'),
            _ => out.push(ch),
        }
    }
    out
}

/// gdsfactory's `clean_value` for one [`ParamValue`].
fn value_label(value: &ParamValue) -> String {
    match value {
        ParamValue::None => "None".to_owned(),
        // A Python bool is an int, so gdsfactory spells it `True`/`False`.
        ParamValue::Bool(value) => {
            if *value {
                "True".to_owned()
            } else {
                "False".to_owned()
            }
        }
        ParamValue::Int(value) => value.to_string(),
        ParamValue::Float(value) => clean_float(*value),
        ParamValue::Str(value) => clean_name(value),
        ParamValue::Sequence(values) => {
            values.iter().map(value_label).collect::<Vec<_>>().join("_")
        }
        // A mapping reads as its **keys**, in key order: that is what the
        // name had before a dict was recorded as one (it recorded as a sequence
        // of its keys), and it is what gdsfactory's recorded names spell.
        ParamValue::Map(map) => map.keys().cloned().collect::<Vec<_>>().join("_"),
        // gdsfactory uses the referenced object's name; gdsfactory10 spells the
        // definition's leaf.
        //
        ParamValue::Cell(reference) | ParamValue::CrossSection(reference) => {
            clean_name(leaf(&reference.definition))
        }
    }
}

/// A float as gdsfactory spells it: Python's `str(float)`, `.`→`p`, then the
/// trailing zeros and `p` stripped.
fn clean_float(value: f64) -> String {
    let text = python_float(value).replace('.', "p");
    text.trim_end_matches('0').trim_end_matches('p').to_owned()
}

/// Python's `str(float)`, as close as Rust's shortest round-trip gets: the same
/// digits, with a two-digit signed exponent in scientific notation.
fn python_float(value: f64) -> String {
    let text = format!("{value:?}");
    let Some((mantissa, exponent)) = text.split_once(['e', 'E']) else {
        return text;
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// The parameterized export name for `factory` at `params`:
/// `<project>.<leaf>_<P><value>…`, in signature order (`order`), falling back
/// to the settings' sorted order when the schema is unknown.
///
/// With `project = None` this is also the component's **in-memory name**:
/// one spelling, so `.name` and the exported name agree.
///
#[must_use]
pub fn parameterized_name(
    factory: &str,
    params: &Params,
    order: &[String],
    project: Option<&str>,
) -> String {
    if factory == crate::definition::BUILTIN_IMPORT_CELL {
        if let Some(ParamValue::Str(name)) = params.get("name") {
            return name.clone();
        }
    }
    let mut name = String::new();
    if let Some(project) = project.filter(|project| !project.is_empty()) {
        name.push_str(project);
        name.push('.');
    }
    name.push_str(&clean_name(leaf(factory)));
    let declared: Vec<&str> = if order.is_empty() {
        params.iter().map(|(key, _)| key).collect()
    } else {
        order.iter().map(String::as_str).collect()
    };
    for key in declared {
        let Some(value) = params.get(key) else {
            continue;
        };
        name.push('_');
        name.push_str(&param_label(key));
        name.push_str(&value_label(value));
    }
    name
}

/// A library and options with parameterized names applied.
///
pub(crate) struct Renamed<'a> {
    pub(crate) library: Cow<'a, Library>,
    pub(crate) options: Cow<'a, GdsWriteOptions>,
}

/// Renames the cells a parameterized export renames: `<factory>$<key>` cells
/// with settings, to `<project>.<leaf>_<P><value>…`, resolving clashes with a
/// zero-indexed `$i` (every clashing parameterized cell is indexed; none keeps
/// the bare name). References and settings keys follow the cells.
pub(crate) fn rename_for_export<'a>(
    library: &'a Library,
    options: &'a GdsWriteOptions,
) -> Result<Renamed<'a>, String> {
    if options.max_name_length.is_some_and(|limit| limit < 10) {
        return Err("max_name_length must be at least 10".into());
    }
    if options.max_name_length.is_none()
        && (!options.parameterized_names || options.settings.is_empty())
    {
        return Ok(Renamed {
            library: Cow::Borrowed(library),
            options: Cow::Borrowed(options),
        });
    }
    // The base name of every cell: the parameterized one for a renameable cell,
    // else the cell's own name (so a kept cell can clash with a base).
    let mut bases: BTreeMap<String, String> = BTreeMap::new();
    let mut all: BTreeMap<String, String> = BTreeMap::new();
    for cell in library.cells() {
        let base = parse_cell_name(&cell.name).and_then(|(factory, _)| {
            if !options.parameterized_names {
                return None;
            }
            let params = options.settings.get(&cell.name)?;
            let order = options
                .param_order
                .get(&cell.name)
                .map_or(&[][..], Vec::as_slice);
            Some(parameterized_name(
                factory,
                params,
                order,
                options.project.as_deref(),
            ))
        });
        let mut requested = base.as_deref().unwrap_or(&cell.name).to_owned();
        if let Some(limit) = options.max_name_length {
            requested = bounded_name(&requested, limit);
        }
        if base.is_some() || requested != cell.name {
            bases.insert(cell.name.clone(), requested.clone());
        }
        all.insert(cell.name.clone(), requested);
    }
    if bases.is_empty() {
        return Ok(Renamed {
            library: Cow::Borrowed(library),
            options: Cow::Borrowed(options),
        });
    }
    // How many cells (renamed or kept) land on each base.
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for base in all.values() {
        *counts.entry(base.as_str()).or_default() += 1;
    }
    let mut groups: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (old, base) in &bases {
        groups.entry(base.as_str()).or_default().push(old.as_str());
    }
    let mut rename: BTreeMap<String, String> = BTreeMap::new();
    // Reserve *all* requested spellings before allocating any suffix.
    // A real cell can already be named "track$0"; shortening two different
    // prefixes to make room for suffixes can also produce the same name.
    let mut reserved: BTreeSet<String> = all.values().cloned().collect();
    for (base, olds) in groups {
        if counts.get(base).copied().unwrap_or(0) <= 1 {
            rename.insert(olds[0].to_owned(), base.to_owned());
        } else {
            if options.on_name_collision == NameCollision::Error {
                return Err(format!("structure name collision for {base:?}"));
            }
            let mut index = 0_u64;
            // Group members follow the sorted internal names in `bases`.
            for old in olds {
                loop {
                    let candidate = if let Some(limit) = options.max_name_length {
                        let suffix = format!("_{index}");
                        let room = limit
                            .checked_sub(suffix.len())
                            .ok_or_else(|| format!("no available suffix for {base:?}"))?;
                        format!("{}{suffix}", &base[..room.min(base.len())])
                    } else {
                        format!("{base}${index}")
                    };
                    index += 1;
                    if reserved.insert(candidate.clone()) {
                        rename.insert(old.to_owned(), candidate);
                        break;
                    }
                }
            }
        }
    }
    // Apply: the cell names, the references to them, and the settings keys.
    let mut cells = library.cells().to_vec();
    for cell in &mut cells {
        if let Some(name) = rename.get(&cell.name) {
            cell.name.clone_from(name);
        }
        for element in &mut cell.elements {
            match element {
                Element::Sref(sref) => {
                    if let Some(name) = rename.get(&sref.sname) {
                        sref.sname.clone_from(name);
                    }
                }
                Element::Aref(aref) => {
                    if let Some(name) = rename.get(&aref.sname) {
                        aref.sname.clone_from(name);
                    }
                }
                _ => {}
            }
        }
    }
    let library = rebuild_library(library, cells);
    let mut options = options.clone();
    options.settings = options
        .settings
        .into_iter()
        .map(|(name, params)| (rename.get(&name).cloned().unwrap_or(name), params))
        .collect();
    Ok(Renamed {
        library: Cow::Owned(library),
        options: Cow::Owned(options),
    })
}

fn bounded_name(name: &str, limit: usize) -> String {
    let mut cleaned: String = name
        .chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' => c,
            '-' => 'm',
            _ => '_',
        })
        .collect();
    if cleaned.is_empty() {
        cleaned.push('_');
    }
    if cleaned.len() > limit {
        let hash = crate::definition::fnv1a(name.as_bytes()) & 0xffff_ffff;
        cleaned.truncate(limit - 9);
        cleaned.push_str(&format!("_{hash:08x}"));
    }
    cleaned
}

/// Rebuilds a library from renamed cells, preserving the library's own fields.
fn rebuild_library(library: &Library, cells: Vec<Cell>) -> Library {
    let mut by_name: HashMap<String, CellId> = HashMap::with_capacity(cells.len());
    for cell in &cells {
        by_name.insert(cell.name.clone(), cell.id);
    }
    let mut referenced = vec![false; cells.len()];
    for cell in &cells {
        for element in &cell.elements {
            if let Some(target) = element.target() {
                if let Some(slot) = referenced.get_mut(target.index()) {
                    *slot = true;
                }
            }
        }
    }
    let tops = cells
        .iter()
        .filter(|cell| !referenced[cell.id.index()])
        .map(|cell| cell.id)
        .collect();
    Library::from_parts(LibraryParts {
        version: library.version,
        name: library.name.clone(),
        timestamps: library.timestamps,
        units: library.units,
        reflibs: library.reflibs.clone(),
        fonts: library.fonts.clone(),
        attrtable: library.attrtable.clone(),
        generations: library.generations,
        cells,
        by_name,
        tops,
    })
}

/// Serializes an entire library to GDSII bytes, applying `options`.
///
/// # Errors
///
/// Returns [`GdsWriteError`] on an I/O (in-memory) failure, a magnification or
/// angle not representable as a GDS real, or an oversized record.
pub fn to_gds_with_options(
    library: &Library,
    options: &GdsWriteOptions,
) -> Result<Vec<u8>, GdsWriteError> {
    if !(4..=MAX_XY_POINTS_PER_RECORD).contains(&options.max_points) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "max_points must be between 4 and {MAX_XY_POINTS_PER_RECORD}, got {}",
                options.max_points
            ),
        )
        .into());
    }
    let renamed = rename_for_export(library, options)
        .map_err(|message| std::io::Error::new(std::io::ErrorKind::InvalidInput, message))?;
    let (library, options) = (&*renamed.library, &*renamed.options);
    let mut writer = GdsWriter::new(Vec::new());
    let timestamps = timestamps(&library.timestamps);
    writer.write_event(&GdsEvent::LibraryBegin(PLibraryBegin {
        version: library.version,
        timestamps: &timestamps,
        lib_name: &library.name,
        db_in_user: library.units.db_in_user,
        db_in_meters: library.units.db_in_meters,
        reflibs: library.reflibs.as_deref(),
        fonts: library.fonts.as_deref(),
        attrtable: library.attrtable.as_deref(),
        generations: library.generations,
    }))?;
    if options.metadata {
        write_context(&mut writer, library, options)?;
    }
    let cells = library.cells();
    let total_elements: usize = cells.iter().map(|cell| cell.elements.len()).sum();
    if total_elements < PARALLEL_MIN_ELEMENTS || rayon::current_num_threads() <= 1 {
        let mut scratch = Vec::new();
        for cell in cells {
            write_cell(&mut writer, cell, &mut scratch, options.max_points)?;
        }
        writer.write_event(&GdsEvent::LibraryEnd)?;
        return Ok(writer.into_inner());
    }
    let chunks = element_chunks(cells);
    let results: Vec<Result<Vec<u8>, GdsWriteError>> = chunks
        .par_iter()
        .map(|chunk| chunk.write(options.max_points))
        .collect();
    // Collect in chunk order so the first error wins, as in the serial path.
    let encoded: Vec<Vec<u8>> = results.into_iter().collect::<Result<_, _>>()?;
    let header = writer.into_inner();
    let mut trailer_writer = GdsWriter::new(Vec::new());
    trailer_writer.write_event(&GdsEvent::LibraryEnd)?;
    let trailer = trailer_writer.into_inner();
    let body_len: usize = encoded.iter().map(Vec::len).sum();
    let total = header
        .len()
        .checked_add(body_len)
        .and_then(|size| size.checked_add(trailer.len()))
        .ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "GDS output size overflow")
        })?;
    let mut bytes = vec![0_u8; total];
    let (header_slot, rest) = bytes.split_at_mut(header.len());
    header_slot.copy_from_slice(&header);
    let (body, trailer_slot) = rest.split_at_mut(body_len);
    trailer_slot.copy_from_slice(&trailer);
    let mut remaining = body;
    let mut destination = Vec::with_capacity(encoded.len());
    for chunk in &encoded {
        let (slot, tail) = remaining.split_at_mut(chunk.len());
        destination.push(slot);
        remaining = tail;
    }
    destination
        .into_par_iter()
        .zip(encoded.into_par_iter())
        .for_each(|(slot, chunk)| slot.copy_from_slice(&chunk));
    Ok(bytes)
}

// Below this many elements, thread-pool setup and per-chunk buffers cost more
// than serial encoding.
const PARALLEL_MIN_ELEMENTS: usize = 4096;

// A chunk is a self-contained run of elements and properties; boundaries fall
// between elements so each chunk can be encoded with a fresh writer.
const ELEMENTS_PER_CHUNK: usize = 8192;

struct ElementChunk<'a> {
    cell: &'a Cell,
    elements: &'a [Element],
    first: bool,
    last: bool,
}

fn fast_boundary(element: &Element, max_points: usize) -> Option<&Boundary> {
    let Element::Boundary(b) = element else {
        return None;
    };
    if b.elflags.is_some()
        || b.plex.is_some()
        || !b.props.is_empty()
        || b.geometry.hole_count() != 0
    {
        return None;
    }
    let xy = b.geometry.exterior().xy;
    (xy.len().is_multiple_of(2) && xy.len() <= max_points * 2).then_some(b)
}

fn boundary_header(layer: i16, datatype: i16, coords: usize) -> [u8; 20] {
    let length = u16::try_from(4 + coords * 4).expect("bounded boundary XY record");
    let [x0, x1] = length.to_be_bytes();
    let [l0, l1] = layer.to_be_bytes();
    let [d0, d1] = datatype.to_be_bytes();
    [
        0,
        4,
        RecordType::Boundary as u8,
        DataType::NoData as u8,
        0,
        6,
        RecordType::Layer as u8,
        DataType::TwoByteSignedInt as u8,
        l0,
        l1,
        0,
        6,
        RecordType::Datatype as u8,
        DataType::TwoByteSignedInt as u8,
        d0,
        d1,
        x0,
        x1,
        RecordType::Xy as u8,
        DataType::FourByteSignedInt as u8,
    ]
}

fn append_boundary(bytes: &mut Vec<u8>, b: &Boundary) {
    let xy = b.geometry.exterior().xy;
    let header = boundary_header(b.layer, b.datatype, xy.len());
    if xy.len() == 10 {
        let mut record = [0_u8; 64];
        record[..header.len()].copy_from_slice(&header);
        for (i, &[x, y]) in xy.as_chunks::<2>().0.iter().enumerate() {
            let offset = header.len() + i * 8;
            record[offset..offset + 4].copy_from_slice(&x.to_be_bytes());
            record[offset + 4..offset + 8].copy_from_slice(&y.to_be_bytes());
        }
        record[60..].copy_from_slice(&[0, 4, RecordType::Endel as u8, DataType::NoData as u8]);
        bytes.extend_from_slice(&record);
        return;
    }
    bytes.extend_from_slice(&header);
    for &v in xy {
        bytes.extend_from_slice(&v.to_be_bytes());
    }
    bytes.extend_from_slice(&[0, 4, RecordType::Endel as u8, DataType::NoData as u8]);
}

impl ElementChunk<'_> {
    fn write(&self, max_points: usize) -> Result<Vec<u8>, GdsWriteError> {
        let capacity = self.elements.len() * 64 + 64;
        if self
            .elements
            .iter()
            .all(|e| fast_boundary(e, max_points).is_some())
        {
            let mut bytes = if self.first {
                let mut writer = GdsWriter::new(Vec::with_capacity(capacity));
                let timestamps = timestamps(&self.cell.timestamps);
                writer.write_event(&GdsEvent::StructureBegin(PStructureBegin {
                    timestamps: &timestamps,
                    name: &self.cell.name,
                }))?;
                writer.into_inner()
            } else {
                Vec::with_capacity(capacity)
            };
            for element in self.elements {
                let Element::Boundary(boundary) = element else {
                    unreachable!("checked above")
                };
                append_boundary(&mut bytes, boundary);
            }
            if self.last {
                bytes.extend_from_slice(&[0, 4, RecordType::EndStr as u8, DataType::NoData as u8]);
            }
            return Ok(bytes);
        }
        // 64 bytes covers a five-point boundary record and its properties.
        let mut writer = GdsWriter::new(Vec::with_capacity(capacity));
        if self.first {
            let timestamps = timestamps(&self.cell.timestamps);
            writer.write_event(&GdsEvent::StructureBegin(PStructureBegin {
                timestamps: &timestamps,
                name: &self.cell.name,
            }))?;
        }
        let mut scratch = Vec::new();
        for element in self.elements {
            write_element(&mut writer, element, &mut scratch, max_points)?;
        }
        writer.write_event(&GdsEvent::StructureEnd)?;
        let mut bytes = writer.into_inner();
        if !self.last {
            // StructureEnd flushes the pending ENDEL, then writes the 4-byte
            // ENDSTR. Drop the ENDSTR so the next chunk continues the structure.
            bytes.truncate(bytes.len() - 4);
        }
        Ok(bytes)
    }
}

fn element_chunks(cells: &[Cell]) -> Vec<ElementChunk<'_>> {
    let mut chunks = Vec::new();
    for cell in cells {
        if cell.elements.is_empty() {
            chunks.push(ElementChunk {
                cell,
                elements: &[],
                first: true,
                last: true,
            });
            continue;
        }
        let mut first = true;
        let mut rest = cell.elements.as_slice();
        while !rest.is_empty() {
            let take = rest.len().min(ELEMENTS_PER_CHUNK);
            let (elements, tail) = rest.split_at(take);
            let last = tail.is_empty();
            chunks.push(ElementChunk {
                cell,
                elements,
                first,
                last,
            });
            first = false;
            rest = tail;
        }
    }
    chunks
}

/// Writes one structure (cell) and its elements.
fn write_cell(
    writer: &mut GdsWriter<Vec<u8>>,
    cell: &Cell,
    scratch: &mut Vec<I32>,
    max_points: usize,
) -> Result<(), GdsWriteError> {
    let timestamps = timestamps(&cell.timestamps);
    writer.write_event(&GdsEvent::StructureBegin(PStructureBegin {
        timestamps: &timestamps,
        name: &cell.name,
    }))?;
    for element in &cell.elements {
        write_element(writer, element, scratch, max_points)?;
    }
    writer.write_event(&GdsEvent::StructureEnd)?;
    Ok(())
}

/// Writes the `$$$CONTEXT_INFO$$$` structure: one `SREF` per cell that has
/// `info` or ports, each with a `META(...)=…` property.
/// Nothing is written when no cell carries metadata.
///
/// It is written **first**, before the cells it references: KLayout only
/// recognises the magic structure as layout metadata there. Written last it is
/// read as an ordinary cell that references everything — so it becomes the top
/// cell and its (empty) geometry is what a reader flattens.
///
fn write_context(
    writer: &mut GdsWriter<Vec<u8>>,
    library: &Library,
    options: &GdsWriteOptions,
) -> Result<(), GdsWriteError> {
    let cells: Vec<&Cell> = library
        .cells()
        .iter()
        .filter(|cell| {
            !cell.info.is_empty()
                || !cell.ports.is_empty()
                || options.settings.contains_key(&cell.name)
        })
        .collect();
    if cells.is_empty() {
        return Ok(());
    }
    let stamps = timestamps(&[0; 12]);
    writer.write_event(&GdsEvent::StructureBegin(PStructureBegin {
        timestamps: &stamps,
        name: CONTEXT_CELL,
    }))?;
    // KLayout stores layout-wide metadata on a degenerate boundary in
    // the context structure, not on the SREFs that identify individual cells.
    let profiles = crate::ports::profile_lines(library);
    for chunk in profiles.chunks(i16::MAX as usize + 1) {
        writer.write_event(&GdsEvent::Element(PElement::Boundary(PBoundary {
            elflags: None,
            plex: None,
            layer: 0,
            datatype: 0,
            xy: coords(&[0; 10]),
        })))?;
        for (attr, value) in (0..=i16::MAX).zip(chunk) {
            writer.write_event(&GdsEvent::Property(PProperty { attr, value }))?;
        }
    }
    for cell in cells {
        writer.write_event(&GdsEvent::Element(PElement::Sref(PSref {
            elflags: None,
            plex: None,
            sname: &cell.name,
            strans: None,
            xy: coords(&[0, 0]),
        })))?;
        // KLayout keys properties by PROPATTR on each reference. Reusing
        // one attribute silently leaves only the last META entry visible.
        let mut attributes = 0..=i16::MAX;
        let mut write_meta = |key: &str, value: &MetaValue| {
            let attr = attributes.next().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("too many metadata entries for GDS cell {:?}", cell.name),
                )
            })?;
            let text = serialize_property(key, value);
            if text.len() > 65530 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "GDS cell {:?} property {key} exceeds the record limit",
                        cell.name
                    ),
                )
                .into());
            }
            writer.write_event(&GdsEvent::Property(PProperty { attr, value: &text }))
        };
        if !cell.info.is_empty() {
            write_meta(
                INFO_KEY,
                &MetaValue::from(&InfoValue::Map(cell.info.clone())),
            )?;
        }
        for (index, port) in cell.ports.iter().enumerate() {
            write_meta(
                &format!("{PORTS_PREFIX}{index}"),
                &port_to_meta_with_units(port, library.units),
            )?;
        }
        if let Some(params) = options.settings.get(&cell.name) {
            write_meta(SETTINGS_KEY, &MetaValue::from(params))?;
        }
    }
    writer.write_event(&GdsEvent::StructureEnd)?;
    Ok(())
}

/// Writes one element followed by its properties.
fn write_element(
    writer: &mut GdsWriter<Vec<u8>>,
    element: &Element,
    scratch: &mut Vec<I32>,
    max_points: usize,
) -> Result<(), GdsWriteError> {
    let properties: &[Property] = match element {
        Element::Boundary(b) if b.geometry.hole_count() > 0 => {
            for piece in crate::boolean::project_boundary(b)? {
                write_element(writer, &piece, scratch, max_points)?;
            }
            return Ok(());
        }
        Element::Boundary(b) if b.geometry.exterior().points().len() > max_points => {
            return write_fractured(writer, b, max_points);
        }
        Element::Boundary(b) => {
            writer.write_event(&GdsEvent::Element(PElement::Boundary(PBoundary {
                elflags: b.elflags,
                plex: b.plex,
                layer: b.layer,
                datatype: b.datatype,
                xy: scratch_coords(scratch, b.geometry.exterior().xy),
            })))?;
            &b.props
        }
        Element::Path(p) => {
            writer.write_event(&GdsEvent::Element(PElement::Path(PPath {
                elflags: p.elflags,
                plex: p.plex,
                layer: p.layer,
                datatype: p.datatype,
                pathtype: p.pathtype,
                width: p.width,
                bgn_extn: p.bgn_extn,
                end_extn: p.end_extn,
                xy: scratch_coords(scratch, &p.xy),
            })))?;
            &p.props
        }
        Element::Sref(s) => {
            writer.write_event(&GdsEvent::Element(PElement::Sref(PSref {
                elflags: s.elflags,
                plex: s.plex,
                sname: &s.sname,
                strans: strans(s.strans.as_ref())?,
                xy: scratch_coords(scratch, &s.origin),
            })))?;
            &s.props
        }
        Element::Aref(a) => {
            writer.write_event(&GdsEvent::Element(PElement::Aref(PAref {
                elflags: a.elflags,
                plex: a.plex,
                sname: &a.sname,
                strans: strans(a.strans.as_ref())?,
                colrow: a.colrow,
                xy: scratch_coords(scratch, &a.xy),
            })))?;
            &a.props
        }
        Element::Text(t) => {
            writer.write_event(&GdsEvent::Element(PElement::Text(PText {
                elflags: t.elflags,
                plex: t.plex,
                layer: t.layer,
                texttype: t.texttype,
                presentation: t.presentation,
                pathtype: t.pathtype,
                width: t.width,
                strans: strans(t.strans.as_ref())?,
                xy: scratch_coords(scratch, &t.origin),
                string: &t.string,
            })))?;
            &t.props
        }
        Element::Node(n) => {
            writer.write_event(&GdsEvent::Element(PElement::Node(PNode {
                elflags: n.elflags,
                plex: n.plex,
                layer: n.layer,
                nodetype: n.nodetype,
                xy: scratch_coords(scratch, &n.xy),
            })))?;
            &n.props
        }
        Element::Box(b) => {
            writer.write_event(&GdsEvent::Element(PElement::Box(PBox {
                elflags: b.elflags,
                plex: b.plex,
                layer: b.layer,
                boxtype: b.boxtype,
                xy: scratch_coords(scratch, &b.xy),
            })))?;
            &b.props
        }
    };
    for property in properties {
        writer.write_event(&GdsEvent::Property(PProperty {
            attr: property.attr,
            value: &property.value,
        }))?;
    }
    Ok(())
}

/// Encodes a transform's magnification and angle as GDS reals.
fn strans(value: Option<&Strans>) -> Result<Option<PStrans>, GdsWriteError> {
    match value {
        None => Ok(None),
        Some(s) => Ok(Some(PStrans {
            reflection: s.reflection,
            abs_mag: s.abs_mag,
            abs_angle: s.abs_angle,
            mag: Some(GdsEightByteReal::try_from(s.mag)?),
            angle: Some(GdsEightByteReal::try_from(s.angle)?),
        })),
    }
}

/// Writes a boundary too large for one `XY` record as several that each fit
/// ([`crate::fracture`]), each with the boundary's layer, flags and properties.
fn write_fractured(
    writer: &mut GdsWriter<Vec<u8>>,
    b: &Boundary,
    max_points: usize,
) -> Result<(), GdsWriteError> {
    let mut ring: Vec<[i32; 2]> = b.geometry.exterior().points().to_vec();
    if ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    let mut pieces = fracture(&ring, max_points);
    // Rounding a cut through a sloped edge can alter the material. Never
    // write a near miss: use existing vertices for a checked tessellation.
    if pieces.iter().any(|r| r.len() >= max_points)
        || !crate::boolean::certificate::preserves(&b.geometry, &pieces)
    {
        pieces = crate::boolean::cap_triangles(&b.geometry)
            .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidData, msg))?;
    }
    for piece in pieces {
        let mut xy: Vec<i32> = piece.iter().flatten().copied().collect();
        xy.extend_from_slice(&piece[0]);
        writer.write_event(&GdsEvent::Element(PElement::Boundary(PBoundary {
            elflags: b.elflags,
            plex: b.plex,
            layer: b.layer,
            datatype: b.datatype,
            xy: coords(&xy),
        })))?;
        for property in &b.props {
            writer.write_event(&GdsEvent::Property(PProperty {
                attr: property.attr,
                value: &property.value,
            }))?;
        }
    }
    Ok(())
}

/// Reuses `scratch` to encode flat coordinates in the writer's representation.
fn scratch_coords<'a>(scratch: &'a mut Vec<I32>, values: &[i32]) -> XyCoords<'a> {
    scratch.clear();
    scratch.extend(values.iter().map(|value| I32::new(*value)));
    XyCoords::from(scratch.as_slice())
}

/// Owns a copy of flat coordinates in the writer's big-endian representation.
fn coords(values: &[i32]) -> XyCoords<'static> {
    XyCoords::from(
        values
            .iter()
            .map(|value| I32::new(*value))
            .collect::<Vec<_>>(),
    )
}

/// Widens the model's native-endian timestamps.
fn timestamps(values: &[i16; 12]) -> [I16; 12] {
    std::array::from_fn(|index| I16::new(values[index]))
}

#[cfg(test)]
mod naming_tests {
    use super::*;
    use crate::info::Info;
    use crate::model::Units;

    fn cell(id: u32, name: &str) -> Cell {
        Cell {
            id: CellId::new(id),
            name: name.to_owned(),
            timestamps: [0; 12],
            elements: Vec::new(),
            ports: Vec::new(),
            info: Info::new(),
            bbox: crate::bbox::Bbox::EMPTY,
        }
    }

    fn library(cells: Vec<Cell>) -> Library {
        Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), cells).unwrap()
    }

    fn params(pairs: &[(&str, ParamValue)]) -> Params {
        let mut params = Params::new();
        for (name, value) in pairs {
            params.set(*name, value.clone());
        }
        params
    }

    fn options() -> GdsWriteOptions {
        GdsWriteOptions {
            project: Some("demo".to_owned()),
            ..GdsWriteOptions::default()
        }
    }

    fn written_names(library: &Library, options: &GdsWriteOptions) -> Vec<String> {
        let bytes = to_gds_with_options(library, options).unwrap();
        let mut names: Vec<String> = crate::ingest(&bytes)
            .unwrap()
            .cells()
            .iter()
            .map(|cell| cell.name.clone())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_realization_gets_a_parameterized_name() {
        let cells = vec![
            cell(0, "demo.waveguides.straight.straight$00000000000000aa"),
            cell(1, "demo.xsections.strip.strip$00000000000000bb"),
        ];
        let mut options = options();
        options.settings.insert(
            "demo.waveguides.straight.straight$00000000000000aa".to_owned(),
            params(&[
                ("length", ParamValue::Float(10.0)),
                (
                    "cross_section",
                    ParamValue::CrossSection(crate::definition::Reference::new(
                        "demo.xsections.strip.strip",
                        Params::new(),
                    )),
                ),
            ]),
        );
        options.param_order.insert(
            "demo.waveguides.straight.straight$00000000000000aa".to_owned(),
            vec!["length".to_owned(), "cross_section".to_owned()],
        );
        let names = written_names(&library(cells), &options);
        assert!(
            names.contains(&"demo.straight_L10_CSstrip".to_owned()),
            "{names:?}"
        );
        // The plain cell keeps its (non-store) name.
        assert!(names.contains(&"demo.xsections.strip.strip$00000000000000bb".to_owned()));
    }

    #[test]
    fn signature_order_not_the_sorted_map_decides() {
        // `params` sorts to `a`, `z`; the schema says `z`, `a`.
        let name = "demo.c.c$0000000000000001";
        let cells = vec![cell(0, name)];
        let mut options = options();
        options.settings.insert(
            name.to_owned(),
            params(&[("a", ParamValue::Int(1)), ("z", ParamValue::Int(2))]),
        );
        options
            .param_order
            .insert(name.to_owned(), vec!["z".to_owned(), "a".to_owned()]);
        let names = written_names(&library(cells), &options);
        assert_eq!(names, vec!["demo.c_Z2_A1".to_owned()], "{names:?}");
    }

    #[test]
    fn clashing_bases_are_indexed_and_none_is_bare() {
        let cells = vec![
            cell(0, "a.straight$0000000000000001"),
            cell(1, "b.straight$0000000000000002"),
            cell(2, "c.other$0000000000000003"),
        ];
        let mut options = options();
        for name in ["a.straight$0000000000000001", "b.straight$0000000000000002"] {
            options.settings.insert(
                name.to_owned(),
                params(&[("length", ParamValue::Float(10.0))]),
            );
            options
                .param_order
                .insert(name.to_owned(), vec!["length".to_owned()]);
        }
        let names = written_names(&library(cells), &options);
        assert!(
            names.contains(&"demo.straight_L10$0".to_owned()),
            "{names:?}"
        );
        assert!(names.contains(&"demo.straight_L10$1".to_owned()));
        assert!(!names.contains(&"demo.straight_L10".to_owned()));
        // The cell without settings keeps its content-addressed name.
        assert!(names.contains(&"c.other$0000000000000003".to_owned()));
    }

    #[test]
    fn a_suffix_never_shadows_an_existing_name() {
        let mut options = options();
        let mut cells = vec![cell(0, "demo.track$0")];
        for (i, name) in ["a.track$0000000000000001", "b.track$0000000000000002"]
            .iter()
            .enumerate()
        {
            cells.push(cell(i as u32 + 1, name));
            options.settings.insert((*name).to_owned(), Params::new());
        }
        assert_eq!(
            written_names(&library(cells), &options),
            ["demo.track$0", "demo.track$1", "demo.track$2"]
        );
    }

    #[test]
    fn a_reference_follows_the_renamed_cell() {
        let child = "demo.xsections.strip.strip$0000000000000001";
        let mut parent = cell(0, "demo.c.c$0000000000000002");
        parent.elements.push(Element::Sref(crate::model::Sref {
            elflags: None,
            plex: None,
            sname: child.to_owned(),
            target: Some(CellId::new(1)),
            strans: None,
            origin: [0, 0],
            props: Vec::new(),
            exact: None,
        }));
        let cells = vec![parent, cell(1, child)];
        let mut options = options();
        options.settings.insert(
            child.to_owned(),
            params(&[("width", ParamValue::Float(0.5))]),
        );
        options
            .param_order
            .insert(child.to_owned(), vec!["width".to_owned()]);
        let bytes = to_gds_with_options(&library(cells), &options).unwrap();
        let exported = crate::ingest(&bytes).unwrap();
        assert!(
            exported
                .cells()
                .iter()
                .any(|cell| cell.name == "demo.strip_W0p5"),
            "the child is renamed"
        );
        // The parent has no settings, so it keeps its store name; its reference
        // follows the renamed child.
        let parent = exported
            .cells()
            .iter()
            .find(|cell| cell.name == "demo.c.c$0000000000000002")
            .expect("the parent keeps its name");
        assert!(
            parent.elements.iter().any(|element| matches!(
                element,
                Element::Sref(sref) if sref.sname == "demo.strip_W0p5"
            )),
            "the parent's reference follows: {:?}",
            parent.elements
        );
    }
}

#[cfg(test)]
mod record_tests {
    use super::*;
    use crate::info::Info;
    use crate::model::Units;

    /// Every record's length field, as a reader sees it.
    fn record_lengths(bytes: &[u8]) -> Vec<usize> {
        let mut lengths = Vec::new();
        let mut at = 0;
        while at + 4 <= bytes.len() {
            let length = usize::from(u16::from_be_bytes([bytes[at], bytes[at + 1]]));
            if length < 4 {
                break;
            }
            lengths.push(length);
            at += length;
        }
        lengths
    }

    /// A serpentine boundary with `3 * teeth + 4` points: a strip whose top
    /// edge zigzags, which is what a comb or a slotted plate writes.
    fn serpentine(teeth: i32) -> Vec<[i32; 2]> {
        let mut points = vec![[0, 0], [teeth * 2, 0], [teeth * 2, 1000]];
        for tooth in (0..teeth).rev() {
            let x = tooth * 2;
            points.push([x + 1, 1000]);
            points.push([x + 1, 2000]);
            points.push([x, 2000]);
        }
        points.push([0, 2000]);
        points
    }

    fn library_with_geometry(geometry: crate::Contours) -> Library {
        let b = crate::model::Boundary {
            elflags: None,
            plex: None,
            layer: 1,
            datatype: 0,
            geometry,
            props: Vec::new(),
        };
        let cell = Cell {
            id: CellId::new(0),
            name: "comb".to_owned(),
            timestamps: [0; 12],
            elements: vec![crate::model::Element::Boundary(b)],
            ports: Vec::new(),
            info: Info::new(),
            bbox: crate::bbox::Bbox::EMPTY,
        };
        Library::from_cells("lib".to_owned(), 600, [0; 12], Units::default(), vec![cell]).unwrap()
    }

    fn library_with(points: Vec<[i32; 2]>) -> Library {
        let mut xy: Vec<i32> = points.iter().flat_map(|p| [p[0], p[1]]).collect();
        if let Some(&first) = points.first() {
            if points.last() != Some(&first) {
                xy.extend_from_slice(&first);
            }
        }
        library_with_geometry(xy.into())
    }

    fn shoelace(points: &[[i32; 2]]) -> f64 {
        let n = points.len();
        let mut twice = 0.0;
        for i in 0..n {
            let a = points[i];
            let b = points[(i + 1) % n];
            twice += f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]);
        }
        twice / 2.0
    }

    fn read_boundaries(bytes: &[u8]) -> Vec<crate::model::Boundary> {
        crate::ingest(bytes)
            .unwrap()
            .cells()
            .iter()
            .flat_map(|cell| cell.elements.iter())
            .filter_map(|element| match element {
                crate::model::Element::Boundary(b) => Some(b.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_boundary_too_large_for_a_signed_record_is_written_in_pieces() {
        // 2100 teeth: 6304 open vertices (6305 closed), similar to a plate with
        // 900 square holes once bridged.
        let boundary = serpentine(2100);
        assert_eq!(boundary.len(), 6304);
        let bytes = to_gds(&library_with(boundary)).unwrap();
        let longest = record_lengths(&bytes).into_iter().max().unwrap();
        assert!(
            longest <= 0x7FFF,
            "a record of {longest} bytes is over the signed 16-bit limit"
        );
    }

    #[test]
    fn the_pieces_cover_the_boundary_they_came_from() {
        let boundary = serpentine(2100);
        let expected = shoelace(&boundary);
        let bytes = to_gds(&library_with(boundary)).unwrap();
        let area: f64 = read_boundaries(&bytes)
            .iter()
            .map(|b| shoelace(b.geometry.exterior().points()))
            .sum();
        assert!(
            (area - expected).abs() < 1e-6 * expected.abs().max(1.0),
            "the pieces cover {area}, the boundary was {expected}"
        );
    }

    #[test]
    fn a_holed_plate_whose_bridged_ring_exceeds_the_limit_is_fractured() {
        // 30 x 30 square holes in a 100 x 100 um plate (at 1 nm DBU).
        let outer = vec![
            [0.0, 0.0],
            [100_000.0, 0.0],
            [100_000.0, 100_000.0],
            [0.0, 100_000.0],
        ];
        let mut rings = vec![outer];
        for i in 0..30 {
            for j in 0..30 {
                let x = 1_500.0 + f64::from(i) * 3_300.0;
                let y = 1_500.0 + f64::from(j) * 3_300.0;
                rings.push(vec![
                    [x, y],
                    [x + 1_000.0, y],
                    [x + 1_000.0, y + 1_000.0],
                    [x, y + 1_000.0],
                ]);
            }
        }
        let geometry = crate::Contours::checked(rings).unwrap();
        let bytes = to_gds(&library_with_geometry(geometry)).unwrap();
        let longest = record_lengths(&bytes).into_iter().max().unwrap();
        assert!(
            longest <= 0x7FFF,
            "a record of {longest} bytes is over the signed 16-bit limit"
        );
        let boundaries = read_boundaries(&bytes);
        assert!(boundaries.len() > 1, "expected multiple fractured pieces");
        let area: f64 = boundaries
            .iter()
            .map(|b| shoelace(b.geometry.exterior().points()))
            .sum();
        let expected = 100_000.0 * 100_000.0 - 900.0 * 1_000.0 * 1_000.0;
        assert!(
            (area - expected).abs() < 1.0,
            "the pieces cover {area}, expected {expected}"
        );
    }

    #[test]
    fn max_points_option_controls_fracturing_and_rejects_out_of_range() {
        let library = library_with(serpentine(2100));

        // Raising the limit to the GDS format maximum keeps the 6305-point
        // boundary intact in one record.
        let full = GdsWriteOptions {
            max_points: MAX_XY_POINTS_PER_RECORD,
            ..GdsWriteOptions::default()
        };
        let bytes = to_gds_with_options(&library, &full).unwrap();
        assert_eq!(read_boundaries(&bytes).len(), 1);

        // Lowering the limit fractures a smaller boundary to match.
        let small = library_with(serpentine(50));
        let tight = GdsWriteOptions {
            max_points: 60,
            ..GdsWriteOptions::default()
        };
        let bytes = to_gds_with_options(&small, &tight).unwrap();
        let pieces = read_boundaries(&bytes);
        assert!(pieces.len() > 1);
        assert!(pieces
            .iter()
            .all(|b| b.geometry.exterior().points().len() <= 60));

        // Values below a triangle or above the GDS record maximum are rejected.
        for invalid in [0, 3, MAX_XY_POINTS_PER_RECORD + 1] {
            let options = GdsWriteOptions {
                max_points: invalid,
                ..GdsWriteOptions::default()
            };
            assert!(
                to_gds_with_options(&small, &options).is_err(),
                "expected max_points={invalid} to fail"
            );
        }
    }
}
