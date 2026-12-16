//! Turning parsed GDSII events into the domain model.
//!
//! One streaming pass over [`parser::GdsParser`] builds the cells and their
//! elements; a short follow-up resolves structure references (including
//! forward references) and computes bounding boxes bottom-up.

use std::collections::HashMap;

use gdsii::parser::{self, GdsEvent, XyCoords};
use gdsii::I16;

use crate::bbox::Bbox;
use crate::error::IngestError;
use crate::info::{Info, InfoValue};
use crate::meta::{parse_property, CONTEXT_CELL, INFO_KEY};
use crate::model::{
    Aref, Boundary, Cell, CellId, Element, GdsBox, Library, LibraryParts, Node, Path, Port,
    Property, Sref, Strans, Text, Units,
};
use crate::ports::{port_from_meta_with_units, ForeignProfiles, PORTS_PREFIX};
use crate::transform::Transform;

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
    let mut builder = Builder::default();
    for event in parser::GdsParser::new(bytes) {
        builder.push(event?);
    }
    builder.finish(metadata)
}

#[derive(Default)]
struct CellBuilder {
    name: String,
    timestamps: [i16; 12],
    elements: Vec<Element>,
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
                });
                self.current = Some(self.cells.len() - 1);
            }
            GdsEvent::Element(element) => {
                let converted = convert_element(element);
                if let Some(current) = self.current {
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
        for cell in self.cells {
            if cell.name == CONTEXT_CELL {
                if metadata {
                    context = cell.elements;
                }
            } else {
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

        let mut library = assemble(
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
        } else if let Some(index) = key.strip_prefix(PORTS_PREFIX) {
            let index = index
                .parse::<u32>()
                .map_err(|_| IngestError::InvalidPortMetadata(cell.into()))?;
            {
                let port = port_from_meta_with_units(&value, profiles, units)
                    .ok_or_else(|| IngestError::InvalidPort(cell.to_owned(), index))?;
                if port.cross_section.origin().is_none() && crate::ports::has_origin(&value) {
                    *discarded += 1;
                }
                ports.push((index, port));
            }
        }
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
pub(crate) fn assemble(
    header: LibraryHeader,
    metadata: HashMap<String, (Info, Vec<Port>)>,
    cells: Vec<(String, [i16; 12], Vec<Element>)>,
) -> Result<Library, IngestError> {
    let cells = cells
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
        .collect();

    assemble_cells(header, metadata, cells)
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
    assemble_cells(header, HashMap::new(), cells)
}

fn assemble_cells(
    header: LibraryHeader,
    metadata: HashMap<String, (Info, Vec<Port>)>,
    mut cells: Vec<Cell>,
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

    for cell in &mut cells {
        for element in &mut cell.elements {
            match element {
                Element::Sref(sref) => {
                    sref.target = Some(resolve(&sref.sname, &by_name)?);
                }
                Element::Aref(aref) => {
                    aref.target = Some(resolve(&aref.sname, &by_name)?);
                }
                _ => {}
            }
        }
    }

    let mut referenced = vec![false; cells.len()];
    for cell in &cells {
        for element in &cell.elements {
            if let Some(target) = element.target() {
                referenced[target.index()] = true;
            }
        }
    }
    let tops: Vec<CellId> = cells
        .iter()
        .filter(|cell| !referenced[cell.id.index()])
        .map(|cell| cell.id)
        .collect();

    compute_bboxes(&mut cells)?;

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
                        // Offsets are separable per axis, so the grid reaches its
                        // min and max on each axis at one of two extreme offsets.
                        let base =
                            Transform::from_strans(&aref.strans.unwrap_or_default(), aref.origin());
                        let (col_step, row_step) = aref.step_vectors();
                        let last_col = f64::from(columns - 1);
                        let last_row = f64::from(rows - 1);
                        let col_offset = [last_col * col_step[0], last_col * col_step[1]];
                        let row_offset = [last_row * row_step[0], last_row * row_step[1]];
                        let min_offset = [
                            col_offset[0].min(0.0) + row_offset[0].min(0.0),
                            col_offset[1].min(0.0) + row_offset[1].min(0.0),
                        ];
                        let max_offset = [
                            col_offset[0].max(0.0) + row_offset[0].max(0.0),
                            col_offset[1].max(0.0) + row_offset[1].max(0.0),
                        ];
                        if !child.is_empty() {
                            let linear = Transform {
                                m: base.m,
                                t: [0.0; 2],
                            };
                            let min_t = base.translated(min_offset).t;
                            let max_t = base.translated(max_offset).t;
                            for corner in [
                                [child.min[0], child.min[1]],
                                [child.max[0], child.min[1]],
                                [child.min[0], child.max[1]],
                                [child.max[0], child.max[1]],
                            ] {
                                let p = linear.apply(corner);
                                for axis in 0..2 {
                                    let low = (p[axis] + min_t[axis]).floor() as i32;
                                    let high = (p[axis] + max_t[axis]).ceil() as i32;
                                    bbox.min[axis] = bbox.min[axis].min(low);
                                    bbox.max[axis] = bbox.max[axis].max(high);
                                }
                            }
                        }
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
    for chunk in xy.as_chunks::<2>().0 {
        bbox.include([chunk[0], chunk[1]]);
    }
}
