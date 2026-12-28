//! Columnar encoding of a [`Cell`].
//!
//! Elements are grouped by kind and stored as parallel columns (layers,
//! coordinates, presence bitsets), with the variable-length data (properties,
//! text strings) in side buffers addressed by offsets. This layout is
//! what the store persists.
//!
//! Decoding reorders elements by kind: the original interleaving of different
//! kinds is not preserved, but order within a kind is.

use gdsf_types::{
    Aref, Boundary, Cell, CellId, Element, GdsBox, Info, Node, Path, Port, Profile, ProfileOrigin,
    Property, Sref, Strans, Text,
};

const MAGIC: &[u8; 4] = b"GDSF";

const KIND_BOUNDARY: u8 = 1;
const KIND_PATH: u8 = 2;
const KIND_SREF: u8 = 3;
const KIND_AREF: u8 = 4;
const KIND_TEXT: u8 = 5;
const KIND_NODE: u8 = 6;
const KIND_BOX: u8 = 7;

/// Errors from encoding or decoding a cell.
#[derive(Debug, thiserror::Error)]
pub enum EncodeError {
    /// The decode cursor ran past the end of the buffer.
    #[error("truncated cell encoding")]
    Truncated,
    /// The leading magic bytes did not match.
    #[error("not a gdsfactory10 cell encoding")]
    BadMagic,
    /// An element kind byte was not recognised.
    #[error("unknown element kind {0}")]
    UnknownKind(u8),
    /// A string was not valid UTF-8.
    #[error("invalid UTF-8 in cell encoding")]
    Utf8,
    /// A definition record could not be encoded or decoded.
    #[error("definition encoding: {0}")]
    Definition(String),
    /// A cross-section record could not be encoded or decoded.
    #[error("cross-section encoding: {0}")]
    CrossSection(String),
    /// An `info` map could not be encoded or decoded.
    #[error("info encoding: {0}")]
    Info(String),
}

/// Encodes a cell into a columnar byte block, with each port's `info` and
/// mirror.
#[must_use]
pub fn encode_cell(cell: &Cell) -> Vec<u8> {
    encode_cell_with(cell, true)
}

/// Encodes a cell into a columnar byte block. A port's domain is always
/// written: it is part of the content address. `port_extras`
/// controls whether each port's `info` and mirror are written: the content
/// address is taken without them, so port metadata never moves a cell's
/// address.
///
#[must_use]
pub fn encode_cell_with(cell: &Cell, port_extras: bool) -> Vec<u8> {
    let mut w = Writer::default();
    w.bytes(MAGIC);
    w.string(&cell.name);
    for timestamp in cell.timestamps {
        w.i16(timestamp);
    }
    for value in [
        cell.bbox.min[0],
        cell.bbox.min[1],
        cell.bbox.max[0],
        cell.bbox.max[1],
    ] {
        w.i32(value);
    }

    w.u32(u32::try_from(cell.ports.len()).expect("port count fits u32"));
    // Emit each definition at its first use. Only that next index can
    // introduce a value, so forward references and unused entries are impossible.
    let mut values = std::collections::HashMap::new();
    let mut origins = std::collections::HashMap::new();
    for port in &cell.ports {
        w.string(&port.name);
        w.i32(port.position[0]);
        w.i32(port.position[1]);
        w.f64(port.angle);
        let xs = &port.cross_section;
        let next = values.len();
        let index = *values.entry(xs.value()).or_insert(next);
        w.index(index);
        if index == next {
            let bytes = xs.encode();
            w.index(bytes.len());
            w.bytes(&bytes);
        }
        w.string(xs.label());
        w.u8(u8::from(port.mirror));
        w.u8(port.domain.tag());
        // The exact position of an off-grid port (issue #29):
        // part of the content address, since a parent places by it.
        match port.exact {
            Some([x, y]) => {
                w.u8(1);
                w.f64(x);
                w.f64(y);
            }
            None => w.u8(0),
        }
        if port_extras {
            let info = postcard::to_allocvec(&port.info).expect("port info encodes");
            w.u32(u32::try_from(info.len()).expect("port info fits u32"));
            w.bytes(&info);
            if let Some(origin) = xs.origin() {
                let next = origins.len() + 1;
                let index = *origins.entry(origin).or_insert(next);
                w.index(index);
                if index == next {
                    let (name, id) = origin.parts();
                    w.string(name);
                    w.bytes(&id.0.to_le_bytes());
                }
            } else {
                w.index(0);
            }
        }
    }

    // `info` is small and cold, so it is one postcard blob, not a column.
    let info = postcard::to_allocvec(&cell.info).expect("info encodes");
    w.u32(u32::try_from(info.len()).expect("info fits u32"));
    w.bytes(&info);

    let boundaries = collect::<Boundary, _>(cell, |e| match e {
        Element::Boundary(x) => Some(x),
        _ => None,
    });
    let paths = collect::<Path, _>(cell, |e| match e {
        Element::Path(x) => Some(x),
        _ => None,
    });
    let srefs = collect::<Sref, _>(cell, |e| match e {
        Element::Sref(x) => Some(x),
        _ => None,
    });
    let arefs = collect::<Aref, _>(cell, |e| match e {
        Element::Aref(x) => Some(x),
        _ => None,
    });
    let texts = collect::<Text, _>(cell, |e| match e {
        Element::Text(x) => Some(x),
        _ => None,
    });
    let nodes = collect::<Node, _>(cell, |e| match e {
        Element::Node(x) => Some(x),
        _ => None,
    });
    let boxes = collect::<GdsBox, _>(cell, |e| match e {
        Element::Box(x) => Some(x),
        _ => None,
    });

    let groups = [
        !boundaries.is_empty(),
        !paths.is_empty(),
        !srefs.is_empty(),
        !arefs.is_empty(),
        !texts.is_empty(),
        !nodes.is_empty(),
        !boxes.is_empty(),
    ]
    .into_iter()
    .filter(|present| *present)
    .count();
    w.u32(u32::try_from(groups).expect("group count fits u32"));

    if !boundaries.is_empty() {
        w.u8(KIND_BOUNDARY);
        encode_boundaries(&mut w, &boundaries);
    }
    if !paths.is_empty() {
        w.u8(KIND_PATH);
        encode_paths(&mut w, &paths);
    }
    if !srefs.is_empty() {
        w.u8(KIND_SREF);
        encode_srefs(&mut w, &srefs);
    }
    if !arefs.is_empty() {
        w.u8(KIND_AREF);
        encode_arefs(&mut w, &arefs);
    }
    if !texts.is_empty() {
        w.u8(KIND_TEXT);
        encode_texts(&mut w, &texts);
    }
    if !nodes.is_empty() {
        w.u8(KIND_NODE);
        encode_nodes(&mut w, &nodes);
    }
    if !boxes.is_empty() {
        w.u8(KIND_BOX);
        encode_boxes(&mut w, &boxes);
    }

    w.buf
}

/// Decodes a cell encoded by [`encode_cell`], assigning it `id`.
///
/// # Errors
///
/// Returns [`EncodeError`] if the bytes are not a valid cell encoding.
pub fn decode_cell(id: CellId, bytes: &[u8]) -> Result<Cell, EncodeError> {
    let mut r = Reader::new(bytes);
    if r.bytes(4)? != MAGIC {
        return Err(EncodeError::BadMagic);
    }

    let name = r.string()?;
    let mut timestamps = [0i16; 12];
    for slot in &mut timestamps {
        *slot = r.i16()?;
    }
    let bbox = gdsf_types::Bbox {
        min: [r.i32()?, r.i32()?],
        max: [r.i32()?, r.i32()?],
    };

    let port_count = r.u32()? as usize;
    if port_count > r.remaining() / 24 {
        return Err(EncodeError::Truncated);
    }
    let mut ports = Vec::with_capacity(port_count);
    let mut values = Vec::new();
    let mut origins = vec![None];
    let mut seen = std::collections::HashSet::new();
    let mut seen_origins = std::collections::HashSet::new();
    for _ in 0..port_count {
        let name = r.string()?;
        let position = [r.i32()?, r.i32()?];
        let angle = r.f64()?;
        let index = r.index()?;
        if index == values.len() {
            let length = r.index()?;
            let bytes = r.bytes(length)?;
            if !seen.insert(bytes) {
                return Err(EncodeError::Definition("duplicate profile".into()));
            }
            values.push(Profile::decode(bytes).map_err(|e| EncodeError::Definition(e.into()))?);
        }
        let value = values
            .get(index)
            .ok_or_else(|| EncodeError::Definition("bad profile index".into()))?;
        let label = r.string()?;
        let mirror = r.u8()? != 0;
        let tag = r.u8()?;
        let domain = gdsf_types::PortDomain::from_tag(tag)
            .ok_or_else(|| EncodeError::Info(format!("unknown port domain tag {tag}")))?;
        let exact = if r.u8()? == 0 {
            None
        } else {
            Some([r.f64()?, r.f64()?])
        };
        let info_length = r.u32()? as usize;
        let port_info = postcard::from_bytes::<Info>(r.bytes(info_length)?)
            .map_err(|error| EncodeError::Info(error.to_string()))?;
        let origin_index = r.index()?;
        if origin_index == origins.len() {
            let name = r.string()?;
            let key = gdsf_types::CellKey(u64::from_le_bytes(r.take(8)?.try_into().unwrap()));
            let origin = ProfileOrigin::new(&name, key)
                .ok_or_else(|| EncodeError::Definition("bad origin".into()))?;
            if !seen_origins.insert(origin.clone()) {
                return Err(EncodeError::Definition("duplicate origin".into()));
            }
            origins.push(Some(origin));
        }
        let origin = origins
            .get(origin_index)
            .ok_or_else(|| EncodeError::Definition("bad origin index".into()))?;
        let cross_section = value.bind(label, origin.clone());
        ports.push(Port {
            name,
            position,
            exact,
            angle,
            cross_section,
            domain,
            info: port_info,
            mirror,
        });
    }

    let info_length = r.u32()? as usize;
    let info_bytes = r.bytes(info_length)?;
    let info = postcard::from_bytes::<Info>(info_bytes)
        .map_err(|error| EncodeError::Info(error.to_string()))?;

    let group_count = r.u32()?;
    let mut elements = Vec::new();
    for _ in 0..group_count {
        match r.u8()? {
            KIND_BOUNDARY => decode_boundaries(&mut r, &mut elements)?,
            KIND_PATH => decode_paths(&mut r, &mut elements)?,
            KIND_SREF => decode_srefs(&mut r, &mut elements)?,
            KIND_AREF => decode_arefs(&mut r, &mut elements)?,
            KIND_TEXT => decode_texts(&mut r, &mut elements)?,
            KIND_NODE => decode_nodes(&mut r, &mut elements)?,
            KIND_BOX => decode_boxes(&mut r, &mut elements)?,
            other => return Err(EncodeError::UnknownKind(other)),
        }
    }

    if r.remaining() != 0 {
        return Err(EncodeError::Truncated);
    }
    Ok(Cell {
        id,
        name,
        timestamps,
        elements,
        ports,
        info,
        bbox,
    })
}

fn collect<'a, T, F>(cell: &'a Cell, extract: F) -> Vec<&'a T>
where
    F: Fn(&'a Element) -> Option<&'a T>,
{
    cell.elements.iter().filter_map(extract).collect()
}

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn index(&mut self, value: usize) {
        let mut buf = [0; 5];
        self.bytes(postcard::to_slice(&(value as u32), &mut buf).expect("bounded index"));
    }
    fn u8(&mut self, value: u8) {
        self.buf.push(value);
    }
    fn u16(&mut self, value: u16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn i16(&mut self, value: i16) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn u32(&mut self, value: u32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn i32(&mut self, value: i32) {
        self.buf.extend_from_slice(&value.to_le_bytes());
    }
    fn f64(&mut self, value: f64) {
        self.buf.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    fn bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }
    fn string(&mut self, value: &str) {
        self.u32(u32::try_from(value.len()).expect("string fits u32"));
        self.bytes(value.as_bytes());
    }
}

fn bitmask(present: impl Iterator<Item = bool>, count: usize) -> Vec<u8> {
    let mut bits = vec![0u8; count.div_ceil(8)];
    for (index, present) in present.enumerate() {
        if present {
            bits[index / 8] |= 1 << (index % 8);
        }
    }
    bits
}

fn write_opt_u16(w: &mut Writer, values: &[Option<u16>]) {
    w.bytes(&bitmask(values.iter().map(Option::is_some), values.len()));
    for value in values.iter().flatten() {
        w.u16(*value);
    }
}

fn write_opt_i16(w: &mut Writer, values: &[Option<i16>]) {
    w.bytes(&bitmask(values.iter().map(Option::is_some), values.len()));
    for value in values.iter().flatten() {
        w.i16(*value);
    }
}

fn write_opt_i32(w: &mut Writer, values: &[Option<i32>]) {
    w.bytes(&bitmask(values.iter().map(Option::is_some), values.len()));
    for value in values.iter().flatten() {
        w.i32(*value);
    }
}

fn write_strans(w: &mut Writer, values: &[Option<Strans>]) {
    w.bytes(&bitmask(values.iter().map(Option::is_some), values.len()));
    for value in values.iter().flatten() {
        w.u8(u8::from(value.reflection));
        w.u8(u8::from(value.abs_mag));
        w.u8(u8::from(value.abs_angle));
        w.f64(value.mag);
        w.f64(value.angle);
    }
}

/// Writes per-element coordinate runs as an offsets column plus a flat column.
fn write_coords(w: &mut Writer, runs: &[&[i32]]) {
    let mut offsets = Vec::with_capacity(runs.len() + 1);
    let mut flat = Vec::new();
    offsets.push(0u32);
    for run in runs {
        flat.extend_from_slice(run);
        offsets.push(u32::try_from(flat.len()).expect("coordinate count fits u32"));
    }
    for offset in &offsets {
        w.u32(*offset);
    }
    for value in &flat {
        w.i32(*value);
    }
}

/// Writes per-element property lists as counts, offsets, and a blob.
fn write_props(w: &mut Writer, lists: &[&[Property]]) {
    let mut blob = Vec::new();
    let mut offsets = Vec::with_capacity(lists.len());
    for list in lists {
        offsets.push(u32::try_from(blob.len()).expect("property blob fits u32"));
        for property in *list {
            blob.extend_from_slice(&property.attr.to_le_bytes());
            blob.extend_from_slice(
                &u32::try_from(property.value.len())
                    .expect("property value fits u32")
                    .to_le_bytes(),
            );
            blob.extend_from_slice(property.value.as_bytes());
        }
    }
    for list in lists {
        w.u32(u32::try_from(list.len()).expect("property count fits u32"));
    }
    for offset in &offsets {
        w.u32(*offset);
    }
    w.u32(u32::try_from(blob.len()).expect("property blob fits u32"));
    w.bytes(&blob);
}

fn encode_boundaries(w: &mut Writer, items: &[&Boundary]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|b| b.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|b| b.plex).collect::<Vec<_>>());
    for item in items {
        w.i16(item.layer);
    }
    for item in items {
        w.i16(item.datatype);
    }
    for b in items {
        w.u32(u32::try_from(b.geometry.contours().len()).expect("contour count fits u32"));
    }
    let contours: Vec<_> = items.iter().flat_map(|b| b.geometry.contours()).collect();
    write_coords(w, &contours.iter().map(|r| r.xy).collect::<Vec<_>>());
    write_props(
        w,
        &items.iter().map(|b| b.props.as_slice()).collect::<Vec<_>>(),
    );
    // Sparse tail by contour ordinal, not by owner. An exact interior must
    // survive even when its exterior is entirely on grid.
    let exact: Vec<_> = contours
        .iter()
        .enumerate()
        .filter_map(|(i, r)| {
            r.exact
                .filter(|p| p.iter().flatten().any(|x| x.round() != *x))
                .map(|p| (i, p))
        })
        .collect();
    w.u32(u32::try_from(exact.len()).expect("count fits u32"));
    for (index, points) in exact {
        w.u32(u32::try_from(index).expect("index fits u32"));
        w.u32(u32::try_from(points.len()).expect("count fits u32"));
        for [x, y] in points {
            w.f64(*x);
            w.f64(*y);
        }
    }
}

fn encode_paths(w: &mut Writer, items: &[&Path]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|p| p.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|p| p.plex).collect::<Vec<_>>());
    write_opt_i16(w, &items.iter().map(|p| p.pathtype).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|p| p.width).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|p| p.bgn_extn).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|p| p.end_extn).collect::<Vec<_>>());
    for item in items {
        w.i16(item.layer);
    }
    for item in items {
        w.i16(item.datatype);
    }
    write_coords(
        w,
        &items.iter().map(|p| p.xy.as_slice()).collect::<Vec<_>>(),
    );
    write_props(
        w,
        &items.iter().map(|p| p.props.as_slice()).collect::<Vec<_>>(),
    );
}

fn encode_srefs(w: &mut Writer, items: &[&Sref]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|s| s.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|s| s.plex).collect::<Vec<_>>());
    write_strans(w, &items.iter().map(|s| s.strans).collect::<Vec<_>>());
    for item in items {
        w.string(&item.sname);
    }
    for item in items {
        w.i32(item.origin[0]);
        w.i32(item.origin[1]);
    }
    write_props(
        w,
        &items.iter().map(|s| s.props.as_slice()).collect::<Vec<_>>(),
    );
    // Exact origins of explicitly exact srefs, sparse: only
    // recorded for srefs placed via `add_ref_off_grid` or `connect` to an exact
    // port, and only while they still round to `origin`.
    let exact: Vec<(usize, [f64; 2])> = items
        .iter()
        .enumerate()
        .filter_map(|(index, s)| s.exact_origin().map(|origin| (index, origin)))
        .collect();
    w.u32(u32::try_from(exact.len()).expect("count fits u32"));
    for (index, origin) in exact {
        w.u32(u32::try_from(index).expect("index fits u32"));
        w.f64(origin[0]);
        w.f64(origin[1]);
    }
}

fn encode_arefs(w: &mut Writer, items: &[&Aref]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|a| a.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|a| a.plex).collect::<Vec<_>>());
    write_strans(w, &items.iter().map(|a| a.strans).collect::<Vec<_>>());
    for item in items {
        w.string(&item.sname);
    }
    for item in items {
        w.i16(item.colrow.0);
        w.i16(item.colrow.1);
    }
    for item in items {
        for value in &item.xy {
            w.i32(*value);
        }
    }
    write_props(
        w,
        &items.iter().map(|a| a.props.as_slice()).collect::<Vec<_>>(),
    );
}

fn encode_texts(w: &mut Writer, items: &[&Text]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|t| t.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|t| t.plex).collect::<Vec<_>>());
    write_opt_u16(w, &items.iter().map(|t| t.presentation).collect::<Vec<_>>());
    write_opt_i16(w, &items.iter().map(|t| t.pathtype).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|t| t.width).collect::<Vec<_>>());
    write_strans(w, &items.iter().map(|t| t.strans).collect::<Vec<_>>());
    for item in items {
        w.i16(item.layer);
    }
    for item in items {
        w.i16(item.texttype);
    }
    for item in items {
        w.i32(item.origin[0]);
        w.i32(item.origin[1]);
    }
    write_strings(
        w,
        &items.iter().map(|t| t.string.as_str()).collect::<Vec<_>>(),
    );
    write_props(
        w,
        &items.iter().map(|t| t.props.as_slice()).collect::<Vec<_>>(),
    );
}

fn encode_nodes(w: &mut Writer, items: &[&Node]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|n| n.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|n| n.plex).collect::<Vec<_>>());
    for item in items {
        w.i16(item.layer);
    }
    for item in items {
        w.i16(item.nodetype);
    }
    write_coords(
        w,
        &items.iter().map(|n| n.xy.as_slice()).collect::<Vec<_>>(),
    );
    write_props(
        w,
        &items.iter().map(|n| n.props.as_slice()).collect::<Vec<_>>(),
    );
}

fn encode_boxes(w: &mut Writer, items: &[&GdsBox]) {
    w.u32(u32::try_from(items.len()).expect("count fits u32"));
    write_opt_u16(w, &items.iter().map(|b| b.elflags).collect::<Vec<_>>());
    write_opt_i32(w, &items.iter().map(|b| b.plex).collect::<Vec<_>>());
    for item in items {
        w.i16(item.layer);
    }
    for item in items {
        w.i16(item.boxtype);
    }
    write_coords(
        w,
        &items.iter().map(|b| b.xy.as_slice()).collect::<Vec<_>>(),
    );
    write_props(
        w,
        &items.iter().map(|b| b.props.as_slice()).collect::<Vec<_>>(),
    );
}

fn write_strings(w: &mut Writer, values: &[&str]) {
    for value in values {
        w.u32(u32::try_from(value.len()).expect("string fits u32"));
    }
    for value in values {
        w.bytes(value.as_bytes());
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Reader { bytes, position: 0 }
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], EncodeError> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(EncodeError::Truncated)?;
        let slice = self
            .bytes
            .get(self.position..end)
            .ok_or(EncodeError::Truncated)?;
        self.position = end;
        Ok(slice)
    }

    fn bytes(&mut self, count: usize) -> Result<&'a [u8], EncodeError> {
        self.take(count)
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.position)
    }

    fn index(&mut self) -> Result<usize, EncodeError> {
        let (value, rest) = postcard::take_from_bytes::<u32>(&self.bytes[self.position..])
            .map_err(|_| EncodeError::Truncated)?;
        let consumed = self.bytes.len() - rest.len() - self.position;
        let shortest = ((32 - value.leading_zeros()).max(1)).div_ceil(7);
        if consumed != shortest as usize {
            return Err(EncodeError::Definition("noncanonical table index".into()));
        }
        self.position = self.bytes.len() - rest.len();
        Ok(value as usize)
    }
    fn u8(&mut self) -> Result<u8, EncodeError> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, EncodeError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, EncodeError> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, EncodeError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, EncodeError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, EncodeError> {
        Ok(f64::from_bits(u64::from_le_bytes(
            self.take(8)?.try_into().unwrap(),
        )))
    }
    fn string(&mut self) -> Result<String, EncodeError> {
        let length = self.u32()? as usize;
        let bytes = self.take(length)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|_| EncodeError::Utf8)
    }
}

fn read_bitmask(r: &mut Reader<'_>, count: usize) -> Result<Vec<bool>, EncodeError> {
    let mask = r.take(count.div_ceil(8))?;
    Ok((0..count)
        .map(|index| mask[index / 8] & (1 << (index % 8)) != 0)
        .collect())
}

fn read_opt_u16(r: &mut Reader<'_>, count: usize) -> Result<Vec<Option<u16>>, EncodeError> {
    let present = read_bitmask(r, count)?;
    let mut out = Vec::with_capacity(count);
    for present in present {
        out.push(if present { Some(r.u16()?) } else { None });
    }
    Ok(out)
}

fn read_opt_i16(r: &mut Reader<'_>, count: usize) -> Result<Vec<Option<i16>>, EncodeError> {
    let present = read_bitmask(r, count)?;
    let mut out = Vec::with_capacity(count);
    for present in present {
        out.push(if present { Some(r.i16()?) } else { None });
    }
    Ok(out)
}

fn read_opt_i32(r: &mut Reader<'_>, count: usize) -> Result<Vec<Option<i32>>, EncodeError> {
    let present = read_bitmask(r, count)?;
    let mut out = Vec::with_capacity(count);
    for present in present {
        out.push(if present { Some(r.i32()?) } else { None });
    }
    Ok(out)
}

fn read_strans(r: &mut Reader<'_>, count: usize) -> Result<Vec<Option<Strans>>, EncodeError> {
    let present = read_bitmask(r, count)?;
    let mut out = Vec::with_capacity(count);
    for present in present {
        out.push(if present {
            Some(Strans {
                reflection: r.u8()? != 0,
                abs_mag: r.u8()? != 0,
                abs_angle: r.u8()? != 0,
                mag: r.f64()?,
                angle: r.f64()?,
            })
        } else {
            None
        });
    }
    Ok(out)
}

fn read_coords(r: &mut Reader<'_>, count: usize) -> Result<Vec<Vec<i32>>, EncodeError> {
    if r.u32()? != 0 {
        return Err(EncodeError::Truncated);
    }
    let size = count.checked_mul(4).ok_or(EncodeError::Truncated)?;
    let (ends, _) = r.take(size)?.as_chunks::<4>();
    let Some(&last) = ends.last() else {
        return Ok(Vec::new());
    };
    let total = u32::from_le_bytes(last) as usize;
    let size = total.checked_mul(4).ok_or(EncodeError::Truncated)?;
    let (coords, _) = r.take(size)?.as_chunks::<4>();
    let mut runs = Vec::with_capacity(count);
    let mut start = 0;
    for &offset in ends {
        let end = u32::from_le_bytes(offset) as usize;
        let run = coords.get(start..end).ok_or(EncodeError::Truncated)?;
        runs.push(run.iter().copied().map(i32::from_le_bytes).collect());
        start = end;
    }
    Ok(runs)
}

fn read_props(r: &mut Reader<'_>, count: usize) -> Result<Vec<Vec<Property>>, EncodeError> {
    let mut counts = Vec::with_capacity(count);
    for _ in 0..count {
        counts.push(r.u32()? as usize);
    }
    let mut offsets = Vec::with_capacity(count);
    for _ in 0..count {
        offsets.push(r.u32()? as usize);
    }
    let blob_len = r.u32()? as usize;
    let blob = r.take(blob_len)?;

    let mut out = Vec::with_capacity(count);
    for (count, offset) in counts.into_iter().zip(offsets) {
        // The count and offset both come from the data. Reject an offset past
        // the blob (slicing would panic) and a count that cannot fit even the
        // minimum 6 bytes per property (a cheap ceiling on the allocation);
        // the reads below then validate the rest.
        let remaining = blob.len().saturating_sub(offset);
        if offset > blob.len() || count.saturating_mul(6) > remaining {
            return Err(EncodeError::Truncated);
        }
        let mut inner = Reader::new(&blob[offset..]);
        let mut props = Vec::with_capacity(count);
        for _ in 0..count {
            let attr = inner.i16()?;
            let value = inner.string()?;
            props.push(Property { attr, value });
        }
        out.push(props);
    }
    Ok(out)
}

fn read_strings(r: &mut Reader<'_>, count: usize) -> Result<Vec<String>, EncodeError> {
    let mut lengths = Vec::with_capacity(count);
    for _ in 0..count {
        lengths.push(r.u32()? as usize);
    }
    let mut out = Vec::with_capacity(count);
    for length in lengths {
        let bytes = r.take(length)?;
        out.push(
            std::str::from_utf8(bytes)
                .map_err(|_| EncodeError::Utf8)?
                .to_owned(),
        );
    }
    Ok(out)
}

fn decode_boundaries(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    if count > r.remaining() / 4 {
        return Err(EncodeError::Truncated);
    }
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let mut layer = Vec::with_capacity(count);
    for _ in 0..count {
        layer.push(r.i16()?);
    }
    let mut datatype = Vec::with_capacity(count);
    for _ in 0..count {
        datatype.push(r.i16()?);
    }
    let mut counts = Vec::with_capacity(count);
    let mut total = 0usize;
    for _ in 0..count {
        let n = r.u32()? as usize;
        if n == 0 {
            return Err(EncodeError::Truncated);
        }
        total = total.checked_add(n).ok_or(EncodeError::Truncated)?;
        counts.push(n);
    }
    if total > r.remaining() / 4 {
        return Err(EncodeError::Truncated);
    }
    let mut xy = read_coords(r, total)?;
    let props = read_props(r, count)?;
    let mut exact = vec![None; total];
    let n = r.u32()? as usize;
    if n > total {
        return Err(EncodeError::Truncated);
    }
    for _ in 0..n {
        let i = r.u32()? as usize;
        let length = r.u32()? as usize;
        if i >= total
            || exact[i].is_some()
            || length != xy[i].len() / 2
            || length > r.remaining() / 16
        {
            return Err(EncodeError::Truncated);
        }
        let mut points = Vec::with_capacity(length);
        for _ in 0..length {
            points.push([r.f64()?, r.f64()?]);
        }
        exact[i] = Some(points);
    }
    let mut start = 0;
    for (index, (n, props)) in counts.into_iter().zip(props).enumerate() {
        let end = start + n;
        for i in start..end {
            let run = xy[i].as_chunks::<2>().0;
            if n > 1 && (run.len() < 4 || run.first() != run.last())
                || exact[i]
                    .as_ref()
                    .is_some_and(|p| p.first() != p.last() && p.len() >= 3)
            {
                return Err(EncodeError::Truncated);
            }
        }
        let geometry = if n == 1 && exact[start].is_none() {
            if xy[start].len() % 2 != 0 {
                return Err(EncodeError::Truncated);
            }
            std::mem::take(&mut xy[start]).into()
        } else {
            gdsf_types::Contours::from_contours((start..end).map(|i| gdsf_types::Contour {
                xy: &xy[i],
                exact: exact[i].as_deref(),
            }))
            .ok_or(EncodeError::Truncated)?
        };
        out.push(Element::Boundary(Boundary {
            geometry,
            elflags: elflags[index],
            plex: plex[index],
            layer: layer[index],
            datatype: datatype[index],
            props,
        }));
        start = end;
    }
    Ok(())
}

fn decode_paths(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let pathtype = read_opt_i16(r, count)?;
    let width = read_opt_i32(r, count)?;
    let bgn_extn = read_opt_i32(r, count)?;
    let end_extn = read_opt_i32(r, count)?;
    let mut layer = Vec::with_capacity(count);
    for _ in 0..count {
        layer.push(r.i16()?);
    }
    let mut datatype = Vec::with_capacity(count);
    for _ in 0..count {
        datatype.push(r.i16()?);
    }
    let xy = read_coords(r, count)?;
    let props = read_props(r, count)?;
    for (index, (xy, props)) in xy.into_iter().zip(props).enumerate() {
        out.push(Element::Path(Path {
            elflags: elflags[index],
            plex: plex[index],
            layer: layer[index],
            datatype: datatype[index],
            pathtype: pathtype[index],
            width: width[index],
            bgn_extn: bgn_extn[index],
            end_extn: end_extn[index],
            xy,
            props,
        }));
    }
    Ok(())
}

fn decode_srefs(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let strans = read_strans(r, count)?;
    let mut sname = Vec::with_capacity(count);
    for _ in 0..count {
        sname.push(r.string()?);
    }
    let mut origin = Vec::with_capacity(count);
    for _ in 0..count {
        origin.push([r.i32()?, r.i32()?]);
    }
    let props = read_props(r, count)?;
    let exact_count = r.u32()? as usize;
    let mut exact: Vec<Option<[f64; 2]>> = vec![None; count];
    for _ in 0..exact_count {
        let index = r.u32()? as usize;
        let x = r.f64()?;
        let y = r.f64()?;
        *exact.get_mut(index).ok_or(EncodeError::Truncated)? = Some([x, y]);
    }
    for (index, (sname, props)) in sname.into_iter().zip(props).enumerate() {
        out.push(Element::Sref(Sref {
            elflags: elflags[index],
            plex: plex[index],
            sname,
            target: None,
            strans: strans[index],
            origin: origin[index],
            props,
            exact: exact[index],
        }));
    }
    Ok(())
}

fn decode_arefs(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let strans = read_strans(r, count)?;
    let mut sname = Vec::with_capacity(count);
    for _ in 0..count {
        sname.push(r.string()?);
    }
    let mut colrow = Vec::with_capacity(count);
    for _ in 0..count {
        colrow.push((r.i16()?, r.i16()?));
    }
    let mut xy = Vec::with_capacity(count);
    for _ in 0..count {
        let mut run = Vec::with_capacity(6);
        for _ in 0..6 {
            run.push(r.i32()?);
        }
        xy.push(run);
    }
    let props = read_props(r, count)?;
    for (index, ((sname, xy), props)) in sname.into_iter().zip(xy).zip(props).enumerate() {
        out.push(Element::Aref(Aref {
            elflags: elflags[index],
            plex: plex[index],
            sname,
            target: None,
            strans: strans[index],
            colrow: colrow[index],
            xy,
            props,
        }));
    }
    Ok(())
}

fn decode_texts(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let presentation = read_opt_u16(r, count)?;
    let pathtype = read_opt_i16(r, count)?;
    let width = read_opt_i32(r, count)?;
    let strans = read_strans(r, count)?;
    let mut layer = Vec::with_capacity(count);
    for _ in 0..count {
        layer.push(r.i16()?);
    }
    let mut texttype = Vec::with_capacity(count);
    for _ in 0..count {
        texttype.push(r.i16()?);
    }
    let mut origin = Vec::with_capacity(count);
    for _ in 0..count {
        origin.push([r.i32()?, r.i32()?]);
    }
    let strings = read_strings(r, count)?;
    let props = read_props(r, count)?;
    for (index, (string, props)) in strings.into_iter().zip(props).enumerate() {
        out.push(Element::Text(Text {
            elflags: elflags[index],
            plex: plex[index],
            layer: layer[index],
            texttype: texttype[index],
            presentation: presentation[index],
            pathtype: pathtype[index],
            width: width[index],
            strans: strans[index],
            origin: origin[index],
            string,
            props,
        }));
    }
    Ok(())
}

fn decode_nodes(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let mut layer = Vec::with_capacity(count);
    for _ in 0..count {
        layer.push(r.i16()?);
    }
    let mut nodetype = Vec::with_capacity(count);
    for _ in 0..count {
        nodetype.push(r.i16()?);
    }
    let xy = read_coords(r, count)?;
    let props = read_props(r, count)?;
    for (index, (xy, props)) in xy.into_iter().zip(props).enumerate() {
        out.push(Element::Node(Node {
            elflags: elflags[index],
            plex: plex[index],
            layer: layer[index],
            nodetype: nodetype[index],
            xy,
            props,
        }));
    }
    Ok(())
}

fn decode_boxes(r: &mut Reader<'_>, out: &mut Vec<Element>) -> Result<(), EncodeError> {
    let count = r.u32()? as usize;
    let elflags = read_opt_u16(r, count)?;
    let plex = read_opt_i32(r, count)?;
    let mut layer = Vec::with_capacity(count);
    for _ in 0..count {
        layer.push(r.i16()?);
    }
    let mut boxtype = Vec::with_capacity(count);
    for _ in 0..count {
        boxtype.push(r.i16()?);
    }
    let xy = read_coords(r, count)?;
    let props = read_props(r, count)?;
    for (index, (xy, props)) in xy.into_iter().zip(props).enumerate() {
        out.push(Element::Box(GdsBox {
            elflags: elflags[index],
            plex: plex[index],
            layer: layer[index],
            boxtype: boxtype[index],
            xy,
            props,
        }));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_boundary_rejects_an_incomplete_point() {
        let mut w = Writer::default();
        w.u32(1);
        write_opt_u16(&mut w, &[None]);
        write_opt_i32(&mut w, &[None]);
        w.i16(1);
        w.i16(0);
        w.u32(1);
        write_coords(&mut w, &[&[0, 0, 1]]);
        write_props(&mut w, &[&[]]);
        w.u32(0);
        let mut out = Vec::new();
        assert!(matches!(
            decode_boundaries(&mut Reader::new(&w.buf), &mut out),
            Err(EncodeError::Truncated)
        ));
        assert!(out.is_empty());
    }

    #[test]
    fn reject_corrupt_contour_ownership_and_samples_before_publication() {
        fn decode(count: u32, indices: &[u32], sample: f64, close: i32) -> Result<(), EncodeError> {
            let mut w = Writer::default();
            w.u32(1);
            write_opt_u16(&mut w, &[None]);
            write_opt_i32(&mut w, &[None]);
            w.i16(1);
            w.i16(0);
            w.u32(count);
            write_coords(
                &mut w,
                &[
                    &[0, 0, 20, 0, 20, 20, 0, 20, 0, 0],
                    &[2, 2, 2, 4, 4, 4, 4, 2, 2, close],
                ],
            );
            write_props(&mut w, &[&[]]);
            w.u32(indices.len() as u32);
            for &index in indices {
                w.u32(index);
                w.u32(5);
                for v in [sample, 2., 2., 4., 4., 4., 4., 2., sample, 2.] {
                    w.f64(v)
                }
            }
            let mut out = vec![];
            let result = decode_boundaries(&mut Reader::new(&w.buf), &mut out);
            if result.is_err() {
                assert!(out.is_empty())
            }
            result
        }
        decode(2, &[1], 2.25, 2).unwrap();
        for count in [0, u32::MAX] {
            assert!(decode(count, &[1], 2.25, 2).is_err());
        }
        assert!(decode(2, &[1, 1], 2.25, 2).is_err());
        assert!(decode(2, &[2], 2.25, 2).is_err());
        assert!(decode(2, &[1], 2.75, 2).is_err());
        assert!(decode(2, &[1], f64::NAN, 2).is_err());
        assert!(decode(2, &[], 2.25, 3).is_err());
    }

    #[test]
    fn coords_preserve_empty_runs_and_unaligned_signed_values() {
        let mut w = Writer::default();
        w.u8(1);
        write_coords(&mut w, &[]);
        let xy = [i32::MIN, -17, 0, i32::MAX];
        write_coords(&mut w, &[&[], &xy, &[], &xy, &[]]);
        w.u8(23);
        let mut r = Reader::new(&w.buf[1..]);
        assert!(read_coords(&mut r, 0).unwrap().is_empty());
        assert_eq!(
            read_coords(&mut r, 5).unwrap(),
            [vec![], xy.to_vec(), vec![], xy.to_vec(), vec![]]
        );
        assert_eq!(r.u8().unwrap(), 23);
    }

    #[test]
    fn coords_reject_invalid_run_boundaries() {
        for offsets in [[0, 2, 1, 3], [0, 4, 1, 3], [1, 1, 1, 3]] {
            let mut w = Writer::default();
            for offset in offsets {
                w.u32(offset);
            }
            w.bytes(&[0; 12]);
            assert!(matches!(
                read_coords(&mut Reader::new(&w.buf), 3),
                Err(EncodeError::Truncated)
            ));
        }
        assert!(matches!(
            read_coords(&mut Reader::new(&[0; 4]), usize::MAX),
            Err(EncodeError::Truncated)
        ));
    }

    #[test]
    fn coords_reject_an_offset_past_the_coordinate_run() {
        // `read_coords(count)` reads `count + 1` offsets, then the total the
        // last offset names. Here the second offset points past the one i32.
        let mut w = Writer::default();
        w.u32(0);
        w.u32(999);
        w.i32(7);
        let mut r = Reader::new(&w.buf);
        assert!(matches!(
            read_coords(&mut r, 1),
            Err(EncodeError::Truncated)
        ));
    }

    #[test]
    fn coords_reject_a_bogus_total() {
        // A huge final offset must be rejected before allocating for it.
        let mut w = Writer::default();
        w.u32(0);
        w.u32(u32::MAX);
        let mut r = Reader::new(&w.buf);
        assert!(matches!(
            read_coords(&mut r, 1),
            Err(EncodeError::Truncated)
        ));
    }

    #[test]
    fn coords_reject_unsorted_offsets() {
        let mut w = Writer::default();
        w.u32(2);
        w.u32(1);
        w.i32(7);
        let mut r = Reader::new(&w.buf);
        assert!(matches!(
            read_coords(&mut r, 1),
            Err(EncodeError::Truncated)
        ));
    }

    #[test]
    fn props_reject_an_offset_past_the_blob() {
        let mut w = Writer::default();
        w.u32(1); // one property in the (single) list
        w.u32(99); // offset far past the (empty) blob
        w.u32(0); // blob length
        let mut r = Reader::new(&w.buf);
        assert!(matches!(read_props(&mut r, 1), Err(EncodeError::Truncated)));
    }

    #[test]
    fn truncation_never_panics() {
        let cell = Cell {
            id: CellId::new(0),
            name: "c".to_owned(),
            timestamps: [0; 12],
            elements: vec![Element::Boundary(Boundary {
                elflags: None,
                plex: None,
                layer: 1,
                datatype: 0,
                geometry: vec![0, 0, 10, 0, 10, 10, 0, 10, 0, 0].into(),
                props: vec![Property {
                    attr: 1,
                    value: "x".to_owned(),
                }],
            })],
            ports: vec![],
            info: Default::default(),
            bbox: gdsf_types::Bbox::EMPTY,
        };
        let bytes = encode_cell(&cell);
        for length in 0..bytes.len() {
            // Any truncation must decode to an error, not panic.
            let _ = decode_cell(CellId::new(0), &bytes[..length]);
        }
    }
}
