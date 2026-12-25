//! Turning parsed GDSII events into the domain model.
//!
//! One streaming pass over [`parser::GdsParser`] builds the cells and their
//! elements; a short follow-up resolves structure references (including
//! forward references) and computes bounding boxes bottom-up.

use std::collections::{BTreeMap, HashMap};

use gdsii::parser::{self, GdsEvent, XyCoords};
use gdsii::I16;

use crate::bbox::Bbox;
use crate::error::IngestError;
use crate::info::{Info, InfoValue};
use crate::meta::{parse_property, MetaValue, CONTEXT_CELL, INFO_FIELD_PREFIX, INFO_KEY};
use crate::model::{
    Aref, Boundary, Cell, CellId, Element, GdsBox, Library, LibraryParts, Node, Path, Port,
    Property, Sref, Strans, Text, Units,
};
use crate::ports::{
    port_entry_from_fields, port_from_meta_with_units, ForeignProfiles, PORTS_PREFIX,
};
use crate::transform::Transform;
use crate::Contours;

/// Parses GDSII bytes into a [`Library`].
///
/// # Errors
///
/// Returns [`IngestError`] if the bytes are not valid GDSII, if a structure is
/// defined twice, if a reference names an undefined structure, or if
/// references form a cycle.
pub fn ingest(bytes: &[u8]) -> Result<Library, IngestError> {
    ingest_with_metadata(bytes, true)
}

/// With metadata disabled, ignore the context structure, including unsupported
/// or incomplete port declarations. Never synthesize substitute ports.
pub fn ingest_with_metadata(bytes: &[u8], metadata: bool) -> Result<Library, IngestError> {
    #[cfg(not(target_family = "wasm"))]
    if let Some(builder) = ingest_parallel(bytes) {
        return builder.finish(metadata);
    }
    let mut builder = Builder::default();
    for event in parser::GdsParser::new(bytes) {
        builder.push(event?);
    }
    builder.finish(metadata)
}

// Below this size, slicing and thread-pool setup cost more than one streaming pass.
#[cfg(not(target_family = "wasm"))]
const GDS_PARALLEL_MIN_BYTES: usize = 64 * 1024;

#[cfg(not(target_family = "wasm"))]
struct RawRecords<'a> {
    rest: &'a [u8],
}

#[cfg(not(target_family = "wasm"))]
impl<'a> RawRecords<'a> {
    fn peek_kind(&self) -> Option<u8> {
        self.rest.first_chunk::<4>().map(|header| header[2])
    }

    fn peek_is(&self, kind: u8) -> bool {
        self.peek_kind() == Some(kind)
    }

    fn take(&mut self, kind: u8, data_type: u8) -> Option<&'a [u8]> {
        let header = self.rest.first_chunk::<4>()?;
        let length = usize::from(u16::from_be_bytes([header[0], header[1]]));
        if length < 4 || length > self.rest.len() || header[2] != kind || header[3] != data_type {
            return None;
        }
        let body = &self.rest[4..length];
        self.rest = &self.rest[length..];
        Some(body)
    }

    fn take_empty(&mut self, kind: u8) -> Option<()> {
        let body = self.take(kind, 0x00)?;
        body.is_empty().then_some(())
    }
}

#[cfg(not(target_family = "wasm"))]
fn raw_i16(body: &[u8]) -> Option<i16> {
    if body.len() != 2 {
        return None;
    }
    Some(i16::from_be_bytes([body[0], body[1]]))
}

#[cfg(not(target_family = "wasm"))]
fn raw_i32(body: &[u8]) -> Option<i32> {
    if body.len() != 4 {
        return None;
    }
    Some(i32::from_be_bytes([body[0], body[1], body[2], body[3]]))
}

#[cfg(not(target_family = "wasm"))]
fn raw_optional_i16(records: &mut RawRecords<'_>, kind: u8) -> Option<Option<i16>> {
    if records.peek_is(kind) {
        raw_i16(records.take(kind, 0x02)?).map(Some)
    } else {
        Some(None)
    }
}

#[cfg(not(target_family = "wasm"))]
fn raw_optional_i32(records: &mut RawRecords<'_>, kind: u8) -> Option<Option<i32>> {
    if records.peek_is(kind) {
        raw_i32(records.take(kind, 0x03)?).map(Some)
    } else {
        Some(None)
    }
}

#[cfg(not(target_family = "wasm"))]
fn raw_elflags_plex(records: &mut RawRecords<'_>) -> Option<(Option<u16>, Option<i32>)> {
    let elflags = if records.peek_is(0x26) {
        let body = records.take(0x26, 0x01)?;
        if body.len() != 2 {
            return None;
        }
        Some(u16::from_be_bytes([body[0], body[1]]))
    } else {
        None
    };
    let plex = if records.peek_is(0x2F) {
        Some(raw_i32(records.take(0x2F, 0x03)?)?)
    } else {
        None
    };
    Some((elflags, plex))
}

#[cfg(not(target_family = "wasm"))]
fn raw_append_xy(body: &[u8], xy: &mut Vec<i32>) -> Option<()> {
    if body.is_empty() || !body.len().is_multiple_of(8) {
        return None;
    }
    let (chunks, _) = body.as_chunks::<4>();
    xy.extend(
        chunks
            .iter()
            .map(|&[a, b, c, d]| i32::from_be_bytes([a, b, c, d])),
    );
    Some(())
}

#[cfg(not(target_family = "wasm"))]
fn raw_read_xy(records: &mut RawRecords<'_>) -> Option<Vec<i32>> {
    let mut xy = Vec::new();
    raw_append_xy(records.take(0x10, 0x03)?, &mut xy)?;
    while records.peek_is(0x10) {
        raw_append_xy(records.take(0x10, 0x03)?, &mut xy)?;
    }
    Some(xy)
}

#[cfg(not(target_family = "wasm"))]
fn raw_read_xy_contours(records: &mut RawRecords<'_>) -> Option<Contours> {
    let mut inline = [0i32; 10];
    let mut len = 0usize;
    let mut heap: Option<Vec<i32>> = None;
    loop {
        let body = records.take(0x10, 0x03)?;
        let (chunks, rest) = body.as_chunks::<4>();
        if !rest.is_empty() {
            return None;
        }
        for &[a, b, c, d] in chunks {
            let value = i32::from_be_bytes([a, b, c, d]);
            if let Some(vec) = &mut heap {
                vec.push(value);
            } else if len < inline.len() {
                inline[len] = value;
                len += 1;
            } else {
                let mut vec = Vec::with_capacity(20);
                vec.extend_from_slice(&inline);
                vec.push(value);
                heap = Some(vec);
            }
        }
        if !records.peek_is(0x10) {
            break;
        }
    }
    Some(match heap {
        Some(vec) => Contours::from(vec),
        None => Contours::from_xy_slice(&inline[..len]),
    })
}

#[cfg(not(target_family = "wasm"))]
fn raw_finish_element(records: &mut RawRecords<'_>) -> Option<()> {
    if records.peek_is(0x11) {
        records.take_empty(0x11)?;
        Some(())
    } else {
        None
    }
}

#[cfg(not(target_family = "wasm"))]
fn parse_simple_structure(structure: &[u8]) -> Option<CellBuilder> {
    let mut records = RawRecords { rest: structure };
    let bgn = records.take(0x05, 0x02)?;
    if bgn.len() != 24 {
        return None;
    }
    let mut timestamps = [0i16; 12];
    for (slot, &chunk) in timestamps.iter_mut().zip(bgn.as_chunks::<2>().0) {
        *slot = i16::from_be_bytes(chunk);
    }
    let name_body = records.take(0x06, 0x06)?;
    let name = std::str::from_utf8(name_body)
        .ok()?
        .trim_end_matches('\0')
        .to_owned();
    let mut elements = Vec::with_capacity(structure.len() / 64);
    let mut bbox = Bbox::EMPTY;
    loop {
        match records.peek_kind()? {
            0x07 => {
                records.take_empty(0x07)?;
                break;
            }
            0x08 => {
                records.take_empty(0x08)?;
                let (elflags, plex) = if records.peek_is(0x0D) {
                    (None, None)
                } else {
                    raw_elflags_plex(&mut records)?
                };
                let layer = raw_i16(records.take(0x0D, 0x02)?)?;
                let datatype = raw_i16(records.take(0x0E, 0x02)?)?;
                let geometry = raw_read_xy_contours(&mut records)?;
                raw_finish_element(&mut records)?;
                include_xy(&mut bbox, geometry.exterior().xy);
                elements.push(Element::Boundary(Boundary {
                    elflags,
                    plex,
                    layer,
                    datatype,
                    geometry,
                    props: Vec::new(),
                }));
            }
            0x09 => {
                records.take_empty(0x09)?;
                let (elflags, plex) = raw_elflags_plex(&mut records)?;
                let layer = raw_i16(records.take(0x0D, 0x02)?)?;
                let datatype = raw_i16(records.take(0x0E, 0x02)?)?;
                let pathtype = raw_optional_i16(&mut records, 0x21)?;
                let width = raw_optional_i32(&mut records, 0x0F)?;
                let bgn_extn = raw_optional_i32(&mut records, 0x30)?;
                let end_extn = raw_optional_i32(&mut records, 0x31)?;
                let xy = raw_read_xy(&mut records)?;
                raw_finish_element(&mut records)?;
                let path = Path {
                    elflags,
                    plex,
                    layer,
                    datatype,
                    pathtype,
                    width,
                    bgn_extn,
                    end_extn,
                    xy,
                    props: Vec::new(),
                };
                bbox = bbox.union(path.stroked_bbox());
                elements.push(Element::Path(path));
            }
            _ => return None,
        }
    }
    if !records.rest.is_empty() {
        return None;
    }
    Some(CellBuilder {
        name,
        timestamps,
        elements,
        has_references: false,
        bbox: Some(bbox),
    })
}

#[cfg(not(target_family = "wasm"))]
fn parse_structure(prefix: &[u8], structure: &[u8]) -> Result<CellBuilder, IngestError> {
    if let Some(cell) = parse_simple_structure(structure) {
        return Ok(cell);
    }
    let mut data = Vec::with_capacity(prefix.len() + structure.len());
    data.extend_from_slice(prefix);
    data.extend_from_slice(structure);
    let mut builder = Builder::default();
    for event in parser::GdsParser::new(&data) {
        match event? {
            GdsEvent::LibraryBegin(_) => {}
            GdsEvent::StructureEnd => {
                builder.push(GdsEvent::StructureEnd);
                break;
            }
            GdsEvent::LibraryEnd => break,
            other => builder.push(other),
        }
    }
    builder
        .cells
        .pop()
        .ok_or(IngestError::Parse(parser::ParseError::UnexpectedEof {
            context: "structure",
        }))
}

#[cfg(not(target_family = "wasm"))]
fn ingest_parallel(bytes: &[u8]) -> Option<Builder> {
    if bytes.len() < GDS_PARALLEL_MIN_BYTES || rayon::current_num_threads() <= 1 {
        return None;
    }
    use std::sync::mpsc;
    let (tx, rx) = mpsc::channel::<(usize, Result<CellBuilder, IngestError>)>();
    let mut prefix_builder: Option<Builder> = None;
    let mut count = 0usize;
    let mut ok = true;
    rayon::scope(|scope| {
        let mut rest = bytes;
        let mut offset = 0usize;
        let mut first: Option<usize> = None;
        let mut current: Option<usize> = None;
        let mut ended = false;
        while let Some(header) = rest.first_chunk::<4>() {
            let length = usize::from(u16::from_be_bytes([header[0], header[1]]));
            if length < 4 || length > rest.len() {
                ok = false;
                break;
            }
            let kind = header[2];
            if let Some(structure_start) = current {
                if kind == 0x07 {
                    if header[3] != 0x00 || length != 4 {
                        ok = false;
                        break;
                    }
                    let end = offset + length;
                    let Some(start) = first else {
                        ok = false;
                        break;
                    };
                    let prefix = &bytes[..start];
                    let index = count;
                    count += 1;
                    let tx = tx.clone();
                    let structure = &bytes[structure_start..end];
                    scope.spawn(move |_| {
                        let result = parse_structure(prefix, structure);
                        let _ = tx.send((index, result));
                    });
                    current = None;
                } else if kind == 0x05 || kind == 0x04 {
                    ok = false;
                    break;
                }
            } else {
                match kind {
                    0x05 => {
                        if first.is_none() {
                            let prefix = &bytes[..offset];
                            let mut header_parser = parser::GdsParser::new(prefix);
                            let mut builder = Builder::default();
                            let valid = match header_parser.next() {
                                Some(Ok(GdsEvent::LibraryBegin(library))) => {
                                    builder.push(GdsEvent::LibraryBegin(library));
                                    matches!(
                                        header_parser.next(),
                                        Some(Err(parser::ParseError::UnexpectedEof { .. }))
                                    )
                                }
                                _ => false,
                            };
                            if !valid {
                                ok = false;
                                break;
                            }
                            prefix_builder = Some(builder);
                            first = Some(offset);
                        }
                        current = Some(offset);
                    }
                    0x04 => {
                        if header[3] != 0x00 || length != 4 {
                            ok = false;
                            break;
                        }
                        ended = true;
                        break;
                    }
                    _ if first.is_some() => {
                        ok = false;
                        break;
                    }
                    _ => {}
                }
            }
            rest = &rest[length..];
            offset += length;
        }
        if !ended || current.is_some() || count < 2 {
            ok = false;
        }
    });
    drop(tx);
    if !ok {
        return None;
    }
    let mut cells: Vec<Option<CellBuilder>> = (0..count).map(|_| None).collect();
    for (index, result) in rx {
        cells[index] = Some(result.ok()?);
    }
    let mut builder = prefix_builder?;
    for cell in cells {
        builder.cells.push(cell?);
    }
    Some(builder)
}

#[derive(Default)]
struct CellBuilder {
    name: String,
    timestamps: [i16; 12],
    elements: Vec<Element>,
    has_references: bool,
    bbox: Option<Bbox>,
}

#[derive(Default)]
struct Builder {
    version: i16,
    name: String,
    timestamps: [i16; 12],
    units: Units,
    reflibs: Option<String>,
    fonts: Option<String>,
    attrtable: Option<String>,
    generations: Option<i16>,
    cells: Vec<CellBuilder>,
    current: Option<usize>,
}

impl Builder {
    fn push(&mut self, event: GdsEvent<'_>) {
        match event {
            GdsEvent::LibraryBegin(library) => {
                self.version = library.version;
                self.name = library.lib_name.to_owned();
                self.timestamps = timestamps(library.timestamps);
                self.units = Units {
                    db_in_user: library.db_in_user,
                    db_in_meters: library.db_in_meters,
                };
                self.reflibs = library.reflibs.map(str::to_owned);
                self.fonts = library.fonts.map(str::to_owned);
                self.attrtable = library.attrtable.map(str::to_owned);
                self.generations = library.generations;
            }
            GdsEvent::StructureBegin(structure) => {
                self.cells.push(CellBuilder {
                    name: structure.name.to_owned(),
                    timestamps: timestamps(structure.timestamps),
                    elements: Vec::new(),
                    has_references: false,
                    bbox: None,
                });
                self.current = Some(self.cells.len() - 1);
            }
            GdsEvent::Element(element) => {
                let converted = convert_element(element);
                if let Some(current) = self.current {
                    if matches!(converted, Element::Sref(_) | Element::Aref(_)) {
                        self.cells[current].has_references = true;
                    }
                    self.cells[current].elements.push(converted);
                }
            }
            GdsEvent::Property(property) => {
                if let Some(current) = self.current {
                    if let Some(element) = self.cells[current].elements.last_mut() {
                        element.props_mut().push(Property {
                            attr: property.attr,
                            value: property.value.to_owned(),
                        });
                    }
                }
            }
            GdsEvent::StructureEnd => self.current = None,
            GdsEvent::LibraryEnd => {}
        }
    }

    fn finish(self, metadata: bool) -> Result<Library, IngestError> {
        // The context structure is metadata, not a cell: read it aside and
        // leave it out of the library.
        let mut context: Vec<Element> = Vec::new();
        let mut cells: Vec<(String, [i16; 12], Vec<Element>)> = Vec::new();
        let mut leaf_bboxes = Some(Vec::new());
        let mut has_references = false;
        for cell in self.cells {
            if cell.name == CONTEXT_CELL {
                if metadata {
                    context = cell.elements;
                }
            } else {
                has_references |= cell.has_references;
                match (leaf_bboxes.as_mut(), cell.bbox) {
                    (Some(bboxes), Some(bbox)) => bboxes.push(bbox),
                    _ => leaf_bboxes = None,
                }
                cells.push((cell.name, cell.timestamps, cell.elements));
            }
        }

        // Attach the metadata each context entry carries to the cell it names:
        // its `info` and its `kfactory:ports:<n>` ports.
        //
        // Layout-level entries ride on the context structure's other elements;
        // gdsfactory's cross-section and layer-enclosure entries there name a
        // foreign port's profile.
        let profiles = foreign_profiles(
            context
                .iter()
                .filter_map(|element| match element {
                    Element::Sref(_) => None,
                    other => Some(other.props().iter().map(|property| property.value.as_str())),
                })
                .flatten(),
        );
        let mut discarded = 0;
        let mut metadata: HashMap<String, (Info, Vec<Port>)> = HashMap::new();
        for element in &context {
            let Element::Sref(sref) = element else {
                continue;
            };
            let lines = sref.props.iter().map(|property| property.value.as_str());
            metadata.insert(
                sref.sname.clone(),
                metadata_from_lines(lines, &profiles, self.units, &sref.sname, &mut discarded)?,
            );
        }

        let mut library = assemble_with_references(
            LibraryHeader {
                version: self.version,
                name: self.name,
                timestamps: self.timestamps,
                units: self.units,
                reflibs: self.reflibs,
                fonts: self.fonts,
                attrtable: self.attrtable,
                generations: self.generations,
            },
            metadata,
            cells,
            has_references,
            leaf_bboxes,
        )?;
        library.discarded_origins = discarded;
        Ok(library)
    }
}

/// Library-level fields of an assembled [`Library`].
pub(crate) struct LibraryHeader {
    pub version: i16,
    pub name: String,
    pub timestamps: [i16; 12],
    pub units: Units,
    pub reflibs: Option<String>,
    pub fonts: Option<String>,
    pub attrtable: Option<String>,
    pub generations: Option<i16>,
}

/// The foreign port profiles a list of layout-level `META('key')=value`
/// context lines names (see [`ForeignProfiles`]).
pub(crate) fn foreign_profiles<'a>(lines: impl IntoIterator<Item = &'a str>) -> ForeignProfiles {
    let mut profiles = ForeignProfiles::default();
    for line in lines {
        if let Ok((key, value)) = parse_property(line) {
            profiles.add(&key, &value);
        }
    }
    profiles
}

/// The `info` and ports a list of `META('key')=value` context lines carries,
/// a foreign port's profile resolved through `profiles`.
pub(crate) fn metadata_from_lines<'a>(
    lines: impl IntoIterator<Item = &'a str>,
    profiles: &ForeignProfiles,
    units: Units,
    cell: &str,
    discarded: &mut usize,
) -> Result<(Info, Vec<Port>), IngestError> {
    let mut info = Info::new();
    let mut ports: Vec<(u32, Port)> = Vec::new();
    let mut fields: BTreeMap<u32, BTreeMap<String, MetaValue>> = BTreeMap::new();
    for line in lines {
        let Ok((key, value)) = parse_property(line) else {
            if line.contains(PORTS_PREFIX) {
                return Err(IngestError::InvalidPortMetadata(cell.into()));
            }
            continue;
        };
        if key == INFO_KEY {
            if let Some(InfoValue::Map(map)) = value.to_info() {
                info = map;
            }
        } else if let Some(key) = key.strip_prefix(INFO_FIELD_PREFIX) {
            if let Some(value) = value.to_info() {
                info.insert(key.to_owned(), value);
            }
        } else if let Some(key) = key.strip_prefix(PORTS_PREFIX) {
            let (index, field) = match key.split_once(':') {
                Some((index, field)) => (index, Some(field)),
                None => (key, None),
            };
            let index = index
                .parse::<u32>()
                .map_err(|_| IngestError::InvalidPortMetadata(cell.into()))?;
            if let Some(field) = field {
                fields
                    .entry(index)
                    .or_default()
                    .insert(field.to_owned(), value);
            } else {
                let port = port_from_meta_with_units(&value, profiles, units)
                    .ok_or_else(|| IngestError::InvalidPort(cell.to_owned(), index))?;
                if port.cross_section.origin().is_none() && crate::ports::has_origin(&value) {
                    *discarded += 1;
                }
                ports.push((index, port));
            }
        }
    }
    for (index, fields) in fields {
        let port = port_from_meta_with_units(&port_entry_from_fields(fields), profiles, units)
            .ok_or_else(|| IngestError::InvalidPort(cell.to_owned(), index))?;
        ports.push((index, port));
    }
    ports.sort_by_key(|(index, _)| *index);
    if ports.windows(2).any(|p| p[0].0 == p[1].0) {
        return Err(IngestError::InvalidPortMetadata(cell.into()));
    }
    Ok((info, ports.into_iter().map(|(_, port)| port).collect()))
}

/// Builds a [`Library`] from named cells: assigns ids, attaches per-cell
/// metadata, resolves references by name (forward references included), finds
/// the top cells and computes bounding boxes. Shared by the GDS and OASIS
/// readers.
pub(crate) fn assemble_with_references(
    header: LibraryHeader,
    metadata: HashMap<String, (Info, Vec<Port>)>,
    cells: Vec<(String, [i16; 12], Vec<Element>)>,
    has_references: bool,
    leaf_bboxes: Option<Vec<Bbox>>,
) -> Result<Library, IngestError> {
    assemble_cells(
        header,
        metadata,
        into_cells(cells),
        Some(has_references),
        leaf_bboxes,
    )
}

fn into_cells(cells: Vec<(String, [i16; 12], Vec<Element>)>) -> Vec<Cell> {
    cells
        .into_iter()
        .map(|(name, timestamps, elements)| Cell {
            id: CellId::new(0),
            name,
            timestamps,
            elements,
            ports: Vec::new(),
            info: Info::new(),
            bbox: Bbox::EMPTY,
        })
        .collect()
}

/// Assemble a component hierarchy addressed by name, without a file round trip.
/// Store IDs and unresolved references are not indices in this new arena.
///
/// # Errors
/// Duplicate names, missing children and cycles are refused as in file ingest.
pub fn component_library(cells: Vec<Cell>, units: Units) -> Result<Library, IngestError> {
    let header = LibraryHeader {
        version: 600,
        name: "library".to_owned(),
        timestamps: [0; 12],
        units,
        reflibs: None,
        fonts: None,
        attrtable: None,
        generations: None,
    };
    assemble_cells(header, HashMap::new(), cells, None, None)
}

fn assemble_cells(
    header: LibraryHeader,
    metadata: HashMap<String, (Info, Vec<Port>)>,
    mut cells: Vec<Cell>,
    reference_hint: Option<bool>,
    leaf_bboxes: Option<Vec<Bbox>>,
) -> Result<Library, IngestError> {
    let mut by_name: HashMap<String, CellId> = HashMap::with_capacity(cells.len());
    for (index, cell) in cells.iter_mut().enumerate() {
        cell.id = CellId::new(u32::try_from(index).expect("cell count fits u32"));
        if by_name.insert(cell.name.clone(), cell.id).is_some() {
            return Err(IngestError::DuplicateCell(cell.name.clone()));
        }
    }

    for (name, (info, ports)) in metadata {
        let Some(id) = by_name.get(&name).copied() else {
            continue;
        };
        cells[id.index()].info = info;
        cells[id.index()].ports = ports;
    }

    let has_references = reference_hint.unwrap_or_else(|| {
        cells.iter().any(|cell| {
            cell.elements
                .iter()
                .any(|element| matches!(element, Element::Sref(_) | Element::Aref(_)))
        })
    });
    let tops: Vec<CellId> = if has_references {
        let mut referenced = vec![false; cells.len()];
        for cell in &mut cells {
            for element in &mut cell.elements {
                match element {
                    Element::Sref(sref) => {
                        let target = resolve(&sref.sname, &by_name)?;
                        sref.target = Some(target);
                        referenced[target.index()] = true;
                    }
                    Element::Aref(aref) => {
                        let target = resolve(&aref.sname, &by_name)?;
                        aref.target = Some(target);
                        referenced[target.index()] = true;
                    }
                    _ => {}
                }
            }
        }
        cells
            .iter()
            .filter(|cell| !referenced[cell.id.index()])
            .map(|cell| cell.id)
            .collect()
    } else {
        cells.iter().map(|cell| cell.id).collect()
    };

    if has_references {
        compute_bboxes(&mut cells)?;
    } else if let Some(bboxes) = leaf_bboxes.filter(|bboxes| bboxes.len() == cells.len()) {
        for (cell, bbox) in cells.iter_mut().zip(bboxes) {
            cell.bbox = bbox;
        }
    } else {
        compute_leaf_bboxes(&mut cells);
    }

    Ok(Library::from_parts(LibraryParts {
        version: header.version,
        name: header.name,
        timestamps: header.timestamps,
        units: header.units,
        reflibs: header.reflibs,
        fonts: header.fonts,
        attrtable: header.attrtable,
        generations: header.generations,
        cells,
        by_name,
        tops,
    }))
}

fn resolve(name: &str, by_name: &HashMap<String, CellId>) -> Result<CellId, IngestError> {
    by_name
        .get(name)
        .copied()
        .ok_or_else(|| IngestError::UnknownReference(name.to_owned()))
}

fn timestamps(values: &[I16]) -> [i16; 12] {
    let mut out = [0i16; 12];
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = value.get();
    }
    out
}

fn coords(xy: &XyCoords<'_>) -> Vec<i32> {
    xy.as_slice().iter().map(|value| value.get()).collect()
}

fn origin_of(xy: &[i32]) -> [i32; 2] {
    [
        xy.first().copied().unwrap_or(0),
        xy.get(1).copied().unwrap_or(0),
    ]
}

fn convert_strans(strans: &parser::Strans) -> Strans {
    Strans {
        reflection: strans.reflection,
        abs_mag: strans.abs_mag,
        abs_angle: strans.abs_angle,
        mag: strans.mag.map(f64::from).unwrap_or(1.0),
        angle: strans.angle.map(f64::from).unwrap_or(0.0),
    }
}

fn convert_element(element: parser::Element<'_>) -> Element {
    match element {
        parser::Element::Boundary(boundary) => Element::Boundary(Boundary {
            elflags: boundary.elflags,
            plex: boundary.plex,
            layer: boundary.layer,
            datatype: boundary.datatype,
            geometry: coords(&boundary.xy).into(),
            props: Vec::new(),
        }),
        parser::Element::Path(path) => Element::Path(Path {
            elflags: path.elflags,
            plex: path.plex,
            layer: path.layer,
            datatype: path.datatype,
            pathtype: path.pathtype,
            width: path.width,
            bgn_extn: path.bgn_extn,
            end_extn: path.end_extn,
            xy: coords(&path.xy),
            props: Vec::new(),
        }),
        parser::Element::Sref(sref) => {
            let xy = coords(&sref.xy);
            Element::Sref(Sref {
                elflags: sref.elflags,
                plex: sref.plex,
                sname: sref.sname.to_owned(),
                target: None,
                strans: sref.strans.map(|strans| convert_strans(&strans)),
                origin: origin_of(&xy),
                props: Vec::new(),
                exact: None,
            })
        }
        parser::Element::Aref(aref) => Element::Aref(Aref {
            elflags: aref.elflags,
            plex: aref.plex,
            sname: aref.sname.to_owned(),
            target: None,
            strans: aref.strans.map(|strans| convert_strans(&strans)),
            colrow: aref.colrow,
            xy: coords(&aref.xy),
            props: Vec::new(),
        }),
        parser::Element::Text(text) => {
            let xy = coords(&text.xy);
            Element::Text(Text {
                elflags: text.elflags,
                plex: text.plex,
                layer: text.layer,
                texttype: text.texttype,
                presentation: text.presentation,
                pathtype: text.pathtype,
                width: text.width,
                strans: text.strans.map(|strans| convert_strans(&strans)),
                origin: origin_of(&xy),
                string: text.string.to_owned(),
                props: Vec::new(),
            })
        }
        parser::Element::Node(node) => Element::Node(Node {
            elflags: node.elflags,
            plex: node.plex,
            layer: node.layer,
            nodetype: node.nodetype,
            xy: coords(&node.xy),
            props: Vec::new(),
        }),
        parser::Element::Box(boxed) => Element::Box(GdsBox {
            elflags: boxed.elflags,
            plex: boxed.plex,
            layer: boxed.layer,
            boxtype: boxed.boxtype,
            xy: coords(&boxed.xy),
            props: Vec::new(),
        }),
    }
}

fn local_bbox(cell: &Cell) -> Bbox {
    let mut bbox = Bbox::EMPTY;
    for element in &cell.elements {
        match element {
            Element::Boundary(boundary) => include_xy(&mut bbox, boundary.geometry.exterior().xy),
            Element::Path(path) => bbox = bbox.union(path.stroked_bbox()),
            Element::Node(node) => include_xy(&mut bbox, &node.xy),
            Element::Box(boxed) => include_xy(&mut bbox, &boxed.xy),
            Element::Text(text) => bbox.include(text.origin),
            Element::Sref(_) | Element::Aref(_) => unreachable!("reference-free cells"),
        }
    }
    bbox
}

fn compute_leaf_bboxes(cells: &mut [Cell]) {
    #[cfg(not(target_family = "wasm"))]
    {
        let total_elements: usize = cells.iter().map(|cell| cell.elements.len()).sum();
        if cells.len() > 1 && total_elements >= 4096 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            cells
                .par_iter_mut()
                .for_each(|cell| cell.bbox = local_bbox(cell));
            return;
        }
    }
    for cell in cells {
        cell.bbox = local_bbox(cell);
    }
}

/// Computes each cell's bounding box, including referenced cells, rounding any
/// transformed (fractional) extremes outward.
///
/// Each cell's box is computed once and memoized, so a reference reuses the
/// child's already-computed box and applies its placement transform instead of
/// re-walking the child's subtree. That makes this linear in the hierarchy and
/// independent of array sizes (an array's box spans its four corner
/// placements rather than every grid cell).
pub fn compute_bboxes(cells: &mut [Cell]) -> Result<(), IngestError> {
    let mut boxes = vec![Bbox::EMPTY; cells.len()];
    let mut done = vec![false; cells.len()];
    let mut visiting = vec![false; cells.len()];
    for index in 0..cells.len() {
        cell_bbox(cells, index, &mut boxes, &mut done, &mut visiting)?;
    }
    for (cell, bbox) in cells.iter_mut().zip(boxes) {
        cell.bbox = bbox;
    }
    Ok(())
}

/// The bounding box of `index`'s whole subtree, in `index`'s local frame,
/// memoized in `boxes`. Detects reference cycles as it goes.
fn cell_bbox(
    cells: &[Cell],
    index: usize,
    boxes: &mut [Bbox],
    done: &mut [bool],
    visiting: &mut [bool],
) -> Result<Bbox, IngestError> {
    if done[index] {
        return Ok(boxes[index]);
    }
    if visiting[index] {
        return Err(IngestError::Cycle(cells[index].name.clone()));
    }
    visiting[index] = true;

    let mut bbox = Bbox::EMPTY;
    for element in &cells[index].elements {
        match element {
            Element::Boundary(boundary) => include_xy(&mut bbox, boundary.geometry.exterior().xy),
            Element::Path(path) => bbox = bbox.union(path.stroked_bbox()),
            Element::Node(node) => include_xy(&mut bbox, &node.xy),
            Element::Box(boxed) => include_xy(&mut bbox, &boxed.xy),
            Element::Text(text) => bbox.include(text.origin),
            Element::Sref(sref) => {
                if let Some(target) = sref.target {
                    let child = cell_bbox(cells, target.index(), boxes, done, visiting)?;
                    let local = Transform::from_strans_exact(
                        &sref.strans.unwrap_or_default(),
                        sref.placement_origin(),
                    );
                    bbox = bbox.union(local.apply_bbox(child));
                }
            }
            Element::Aref(aref) => {
                if let Some(target) = aref.target {
                    let child = cell_bbox(cells, target.index(), boxes, done, visiting)?;
                    let columns = i32::from(aref.colrow.0.max(0));
                    let rows = i32::from(aref.colrow.1.max(0));
                    if columns > 0 && rows > 0 {
                        let base =
                            Transform::from_strans(&aref.strans.unwrap_or_default(), aref.origin());
                        let (col_step, row_step) = aref.step_vectors();
                        let col_span = col_step.map(|s| f64::from(columns - 1) * s);
                        let row_span = row_step.map(|s| f64::from(rows - 1) * s);
                        bbox = bbox.union(base.apply_array_bbox(child, col_span, row_span));
                    }
                }
            }
        }
    }

    visiting[index] = false;
    done[index] = true;
    boxes[index] = bbox;
    Ok(bbox)
}

fn include_xy(bbox: &mut Bbox, xy: &[i32]) {
    let [mut min_x, mut min_y] = bbox.min;
    let [mut max_x, mut max_y] = bbox.max;
    for &[x, y] in xy.as_chunks::<2>().0 {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    bbox.min = [min_x, min_y];
    bbox.max = [max_x, max_y];
}
