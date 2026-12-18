//! GDS binary writer — serializes [`GdsEvent`]s to GDSII byte streams.
//!
//! Symmetric with [`crate::parser::GdsParser`]: the parser reads bytes ->
//! events, the writer takes events -> bytes. Together they enable streaming
//! read-transform-write pipelines with no full-file buffering.

use std::io::Write;

use zerocopy::big_endian::{I16, I32};

use crate::float::{GdsEightByteReal, NotRepresentable};
use crate::parser::{
    Aref, Boundary, Element, GdsBox, GdsEvent, LibraryBegin, Node, Path, Sref,
    Strans, StructureBegin, Text,
};
use crate::types::{DataType, RecordType};
use crate::{MAX_RECORD_BODY, MAX_XY_POINTS_PER_RECORD};

/// Errors that can occur while writing GDS records.
#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    /// Underlying I/O failure.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// An f64 value could not be encoded as a GDS real.
    #[error("f64 not representable as GDS real")]
    Float(#[from] NotRepresentable),
    /// A record body was larger than the `u16` length field can describe.
    #[error(
        "{record_type:?} body of {body_len} bytes exceeds the {max}-byte maximum record body"
    )]
    RecordTooLarge {
        /// The record whose body did not fit.
        record_type: RecordType,
        /// Body size that was requested, in bytes.
        body_len: usize,
        /// Largest body a record can declare, i.e. [`MAX_RECORD_BODY`].
        max: usize,
    },
}

// ==============================================================================
// Record-level helpers
// ==============================================================================

fn write_record_header(
    sink: &mut impl Write,
    record_type: RecordType,
    data_type: DataType,
    body_len: usize,
) -> Result<(), WriteError> {
    // Truncating here would emit a header that lies about its own body length,
    // silently corrupting the file, so oversized bodies are an error instead.
    let length = u16::try_from(4 + body_len).map_err(|_| {
        WriteError::RecordTooLarge {
            record_type,
            body_len,
            max: MAX_RECORD_BODY,
        }
    })?;
    let [a, b] = length.to_be_bytes();
    sink.write_all(&[a, b, record_type as u8, data_type as u8])?;
    Ok(())
}

fn write_no_data(
    sink: &mut impl Write,
    record_type: RecordType,
) -> Result<(), WriteError> {
    write_record_header(sink, record_type, DataType::NoData, 0)
}

fn write_i16(
    sink: &mut impl Write,
    record_type: RecordType,
    value: i16,
) -> Result<(), WriteError> {
    let [hi, lo] = value.to_be_bytes();
    sink.write_all(&[
        0,
        6,
        record_type as u8,
        DataType::TwoByteSignedInt as u8,
        hi,
        lo,
    ])?;
    Ok(())
}

fn write_i32(
    sink: &mut impl Write,
    record_type: RecordType,
    value: i32,
) -> Result<(), WriteError> {
    let [a, b, c, d] = value.to_be_bytes();
    sink.write_all(&[
        0,
        8,
        record_type as u8,
        DataType::FourByteSignedInt as u8,
        a,
        b,
        c,
        d,
    ])?;
    Ok(())
}

fn write_u16(
    sink: &mut impl Write,
    record_type: RecordType,
    value: u16,
) -> Result<(), WriteError> {
    let [hi, lo] = value.to_be_bytes();
    sink.write_all(&[
        0,
        6,
        record_type as u8,
        DataType::BitArray as u8,
        hi,
        lo,
    ])?;
    Ok(())
}

fn write_str(
    sink: &mut impl Write,
    record_type: RecordType,
    value: &str,
) -> Result<(), WriteError> {
    let bytes = value.as_bytes();
    let padded = !bytes.len().is_multiple_of(2);
    let body_len = bytes.len() + usize::from(padded);
    write_record_header(sink, record_type, DataType::AsciiString, body_len)?;
    sink.write_all(bytes)?;
    if padded {
        sink.write_all(&[0x00])?;
    }
    Ok(())
}

fn write_i16_slice(
    sink: &mut impl Write,
    record_type: RecordType,
    values: &[I16],
) -> Result<(), WriteError> {
    write_record_header(
        sink,
        record_type,
        DataType::TwoByteSignedInt,
        values.len() * 2,
    )?;
    // I16 is repr(transparent) big-endian (already in wire order).
    sink.write_all(zerocopy::IntoBytes::as_bytes(values))?;
    Ok(())
}

fn write_i32_slice(
    sink: &mut impl Write,
    record_type: RecordType,
    values: &[I32],
) -> Result<(), WriteError> {
    write_record_header(
        sink,
        record_type,
        DataType::FourByteSignedInt,
        values.len() * 4,
    )?;
    // I32 is repr(transparent) big-endian (already in wire order).
    sink.write_all(zerocopy::IntoBytes::as_bytes(values))?;
    Ok(())
}

/// Writes an element's coordinates as one or more XY records.
///
/// A single record holds at most [`MAX_XY_POINTS_PER_RECORD`] points. When
/// `multi_xy` is set, a longer vertex list is split across consecutive XY
/// records -- the `KLayout` convention, which [`crate::parser::GdsParser`] reads
/// back as one element. Otherwise the oversized body is reported as
/// [`WriteError::RecordTooLarge`] rather than written as non-spec output.
fn write_xy(
    sink: &mut impl Write,
    coords: &[I32],
    multi_xy: bool,
) -> Result<(), WriteError> {
    // Chunk length is even, so a chunk boundary never splits an (x, y) pair.
    let max_coords = MAX_XY_POINTS_PER_RECORD * 2;
    if !multi_xy || coords.len() <= max_coords {
        return write_i32_slice(sink, RecordType::Xy, coords);
    }
    for chunk in coords.chunks(max_coords) {
        write_i32_slice(sink, RecordType::Xy, chunk)?;
    }
    Ok(())
}

fn write_raw_real(
    sink: &mut impl Write,
    record_type: RecordType,
    value: GdsEightByteReal,
) -> Result<(), WriteError> {
    write_record_header(sink, record_type, DataType::EightByteReal, 8)?;
    sink.write_all(&value.raw())?;
    Ok(())
}

fn write_two_f64s(
    sink: &mut impl Write,
    record_type: RecordType,
    a: f64,
    b: f64,
) -> Result<(), WriteError> {
    let ra = GdsEightByteReal::try_from(a)?;
    let rb = GdsEightByteReal::try_from(b)?;
    write_record_header(sink, record_type, DataType::EightByteReal, 16)?;
    sink.write_all(&ra.raw())?;
    sink.write_all(&rb.raw())?;
    Ok(())
}

// ==============================================================================
// Compound helpers
// ==============================================================================

fn write_elflags_plex(
    sink: &mut impl Write,
    elflags: Option<u16>,
    plex: Option<i32>,
) -> Result<(), WriteError> {
    if let Some(flags) = elflags {
        write_u16(sink, RecordType::Elflags, flags)?;
    }
    if let Some(plex) = plex {
        write_i32(sink, RecordType::Plex, plex)?;
    }
    Ok(())
}

fn write_strans(
    sink: &mut impl Write,
    strans: &Strans,
) -> Result<(), WriteError> {
    let mut flags: u16 = 0;
    if strans.reflection {
        flags |= 0x8000;
    }
    if strans.abs_mag {
        flags |= 0x0004;
    }
    if strans.abs_angle {
        flags |= 0x0002;
    }
    write_u16(sink, RecordType::Strans, flags)?;
    if let Some(mag) = strans.mag {
        write_raw_real(sink, RecordType::Mag, mag)?;
    }
    if let Some(angle) = strans.angle {
        write_raw_real(sink, RecordType::Angle, angle)?;
    }
    Ok(())
}

// ==============================================================================
// Element writers
// ==============================================================================

fn boundary_header(layer: i16, datatype: i16, coords: usize) -> [u8; 20] {
    let mut fixed = [0_u8; 20];
    fixed[0..4].copy_from_slice(&[
        0,
        4,
        RecordType::Boundary as u8,
        DataType::NoData as u8,
    ]);
    fixed[4..8].copy_from_slice(&[
        0,
        6,
        RecordType::Layer as u8,
        DataType::TwoByteSignedInt as u8,
    ]);
    fixed[8..10].copy_from_slice(&layer.to_be_bytes());
    fixed[10..14].copy_from_slice(&[
        0,
        6,
        RecordType::Datatype as u8,
        DataType::TwoByteSignedInt as u8,
    ]);
    fixed[14..16].copy_from_slice(&datatype.to_be_bytes());
    let length = u16::try_from(4 + coords * 4).expect("bounded XY record");
    fixed[16..18].copy_from_slice(&length.to_be_bytes());
    fixed[18] = RecordType::Xy as u8;
    fixed[19] = DataType::FourByteSignedInt as u8;
    fixed
}

fn write_boundary(
    sink: &mut impl Write,
    b: &Boundary<'_>,
    multi_xy: bool,
) -> Result<(), WriteError> {
    let xy = b.xy.as_slice();
    if b.elflags.is_none()
        && b.plex.is_none()
        && xy.len() <= MAX_XY_POINTS_PER_RECORD * 2
    {
        let fixed = boundary_header(b.layer, b.datatype, xy.len());
        let bytes = zerocopy::IntoBytes::as_bytes(xy);
        const SMALL_XY: usize = 10;
        if xy.len() <= SMALL_XY {
            let mut buf = [0_u8; 20 + SMALL_XY * 4];
            buf[..20].copy_from_slice(&fixed);
            buf[20..20 + bytes.len()].copy_from_slice(bytes);
            sink.write_all(&buf[..20 + bytes.len()])?;
        } else {
            sink.write_all(&fixed)?;
            sink.write_all(bytes)?;
        }
        return Ok(());
    }
    write_no_data(sink, RecordType::Boundary)?;
    write_elflags_plex(sink, b.elflags, b.plex)?;
    write_i16(sink, RecordType::Layer, b.layer)?;
    write_i16(sink, RecordType::Datatype, b.datatype)?;
    write_xy(sink, &b.xy, multi_xy)?;
    Ok(())
}

fn write_path(
    sink: &mut impl Write,
    p: &Path<'_>,
    multi_xy: bool,
) -> Result<(), WriteError> {
    write_no_data(sink, RecordType::Path)?;
    write_elflags_plex(sink, p.elflags, p.plex)?;
    write_i16(sink, RecordType::Layer, p.layer)?;
    write_i16(sink, RecordType::Datatype, p.datatype)?;
    if let Some(pt) = p.pathtype {
        write_i16(sink, RecordType::Pathtype, pt)?;
    }
    if let Some(w) = p.width {
        write_i32(sink, RecordType::Width, w)?;
    }
    if let Some(b) = p.bgn_extn {
        write_i32(sink, RecordType::BgnExtn, b)?;
    }
    if let Some(e) = p.end_extn {
        write_i32(sink, RecordType::EndExtn, e)?;
    }
    write_xy(sink, &p.xy, multi_xy)?;
    Ok(())
}

fn write_sref(sink: &mut impl Write, s: &Sref<'_>) -> Result<(), WriteError> {
    write_no_data(sink, RecordType::Sref)?;
    write_elflags_plex(sink, s.elflags, s.plex)?;
    write_str(sink, RecordType::Sname, s.sname)?;
    if let Some(ref st) = s.strans {
        write_strans(sink, st)?;
    }
    write_i32_slice(sink, RecordType::Xy, &s.xy)?;
    Ok(())
}

fn write_aref(sink: &mut impl Write, a: &Aref<'_>) -> Result<(), WriteError> {
    write_no_data(sink, RecordType::Aref)?;
    write_elflags_plex(sink, a.elflags, a.plex)?;
    write_str(sink, RecordType::Sname, a.sname)?;
    if let Some(ref st) = a.strans {
        write_strans(sink, st)?;
    }
    write_record_header(
        sink,
        RecordType::Colrow,
        DataType::TwoByteSignedInt,
        4,
    )?;
    sink.write_all(&a.colrow.0.to_be_bytes())?;
    sink.write_all(&a.colrow.1.to_be_bytes())?;
    write_i32_slice(sink, RecordType::Xy, &a.xy)?;
    Ok(())
}

fn write_text(sink: &mut impl Write, t: &Text<'_>) -> Result<(), WriteError> {
    write_no_data(sink, RecordType::Text)?;
    write_elflags_plex(sink, t.elflags, t.plex)?;
    write_i16(sink, RecordType::Layer, t.layer)?;
    write_i16(sink, RecordType::TextType, t.texttype)?;
    if let Some(p) = t.presentation {
        write_u16(sink, RecordType::Presentation, p)?;
    }
    if let Some(pt) = t.pathtype {
        write_i16(sink, RecordType::Pathtype, pt)?;
    }
    if let Some(w) = t.width {
        write_i32(sink, RecordType::Width, w)?;
    }
    if let Some(ref st) = t.strans {
        write_strans(sink, st)?;
    }
    write_i32_slice(sink, RecordType::Xy, &t.xy)?;
    write_str(sink, RecordType::String, t.string)?;
    Ok(())
}

fn write_node(
    sink: &mut impl Write,
    n: &Node<'_>,
    multi_xy: bool,
) -> Result<(), WriteError> {
    write_no_data(sink, RecordType::Node)?;
    write_elflags_plex(sink, n.elflags, n.plex)?;
    write_i16(sink, RecordType::Layer, n.layer)?;
    write_i16(sink, RecordType::Nodetype, n.nodetype)?;
    write_xy(sink, &n.xy, multi_xy)?;
    Ok(())
}

fn write_gds_box(
    sink: &mut impl Write,
    b: &GdsBox<'_>,
) -> Result<(), WriteError> {
    write_no_data(sink, RecordType::Box)?;
    write_elflags_plex(sink, b.elflags, b.plex)?;
    write_i16(sink, RecordType::Layer, b.layer)?;
    write_i16(sink, RecordType::BoxType, b.boxtype)?;
    write_i32_slice(sink, RecordType::Xy, &b.xy)?;
    Ok(())
}

// ==============================================================================
// Public API
// ==============================================================================

/// Writes [`GdsEvent`]s as binary GDSII records to an underlying byte sink.
///
/// Tracks element state internally so that ENDEL records are emitted at the
/// correct position — after all [`GdsEvent::Property`] events for an element.
#[derive(Debug)]
pub struct GdsWriter<W: Write> {
    sink: W,
    needs_endel: bool,
    multi_xy: bool,
}

impl<W: Write> GdsWriter<W> {
    /// Creates a new writer over the given sink.
    pub const fn new(sink: W) -> Self {
        Self { sink, needs_endel: false, multi_xy: false }
    }

    /// Allows elements with more vertices than one XY record can hold to be
    /// split across consecutive XY records.
    ///
    /// A record's `u16` length field caps one XY record at 8190 points. GDSII
    /// has no representation for a larger element, so by default one is
    /// reported as [`WriteError::RecordTooLarge`] and the caller decides
    /// whether to fracture it. Enabling this emits the `KLayout` `multi_xy`
    /// form instead: several consecutive XY records that
    /// [`crate::parser::GdsParser`] reads back as a single element. Readers
    /// that do not implement the convention will reject or misread the result.
    #[must_use]
    pub const fn with_multi_xy(mut self, multi_xy: bool) -> Self {
        self.multi_xy = multi_xy;
        self
    }

    /// Consumes the writer and returns the underlying sink.
    pub fn into_inner(self) -> W {
        self.sink
    }

    fn flush_endel(&mut self) -> Result<(), WriteError> {
        if self.needs_endel {
            write_no_data(&mut self.sink, RecordType::Endel)?;
            self.needs_endel = false;
        }
        Ok(())
    }

    /// Writes a single event as one or more GDS binary records.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::Io`] on I/O failure or [`WriteError::Float`] if a
    /// MAG/ANGLE/UNITS value is not representable as a GDS real.
    pub fn write_event(
        &mut self,
        event: &GdsEvent<'_>,
    ) -> Result<(), WriteError> {
        match event {
            GdsEvent::LibraryBegin(lib) => {
                self.write_library_begin(lib)?;
            }
            GdsEvent::StructureBegin(s) => {
                self.flush_endel()?;
                self.write_structure_begin(s)?;
            }
            GdsEvent::Element(elem) => {
                self.flush_endel()?;
                self.write_element(elem)?;
                self.needs_endel = true;
            }
            GdsEvent::Property(prop) => {
                write_i16(&mut self.sink, RecordType::Propattr, prop.attr)?;
                write_str(&mut self.sink, RecordType::Propvalue, prop.value)?;
            }
            GdsEvent::StructureEnd => {
                self.flush_endel()?;
                write_no_data(&mut self.sink, RecordType::EndStr)?;
            }
            GdsEvent::LibraryEnd => {
                self.flush_endel()?;
                write_no_data(&mut self.sink, RecordType::EndLib)?;
            }
        }
        Ok(())
    }

    fn write_library_begin(
        &mut self,
        lib: &LibraryBegin<'_>,
    ) -> Result<(), WriteError> {
        write_i16(&mut self.sink, RecordType::Header, lib.version)?;
        write_i16_slice(&mut self.sink, RecordType::BgnLib, lib.timestamps)?;
        write_str(&mut self.sink, RecordType::LibName, lib.lib_name)?;
        if let Some(reflibs) = lib.reflibs {
            write_str(&mut self.sink, RecordType::Reflibs, reflibs)?;
        }
        if let Some(fonts) = lib.fonts {
            write_str(&mut self.sink, RecordType::Fonts, fonts)?;
        }
        if let Some(attrtable) = lib.attrtable {
            write_str(&mut self.sink, RecordType::Attrtable, attrtable)?;
        }
        if let Some(r#gen) = lib.generations {
            write_i16(&mut self.sink, RecordType::Generations, r#gen)?;
        }
        write_two_f64s(
            &mut self.sink,
            RecordType::Units,
            lib.db_in_user,
            lib.db_in_meters,
        )?;
        Ok(())
    }

    fn write_structure_begin(
        &mut self,
        s: &StructureBegin<'_>,
    ) -> Result<(), WriteError> {
        write_i16_slice(&mut self.sink, RecordType::BgnStr, s.timestamps)?;
        write_str(&mut self.sink, RecordType::StrName, s.name)?;
        Ok(())
    }

    fn write_element(&mut self, elem: &Element<'_>) -> Result<(), WriteError> {
        // SREF/AREF/TEXT/BOX have a fixed, tiny vertex count, so they can never
        // overflow a record and take no part in XY splitting.
        let multi_xy = self.multi_xy;
        match elem {
            Element::Boundary(b) => write_boundary(&mut self.sink, b, multi_xy),
            Element::Path(p) => write_path(&mut self.sink, p, multi_xy),
            Element::Sref(s) => write_sref(&mut self.sink, s),
            Element::Aref(a) => write_aref(&mut self.sink, a),
            Element::Text(t) => write_text(&mut self.sink, t),
            Element::Node(n) => write_node(&mut self.sink, n, multi_xy),
            Element::Box(b) => write_gds_box(&mut self.sink, b),
        }
    }
}

/// Writes an entire event stream to a sink.
///
/// # Errors
///
/// Returns the first I/O or encoding error encountered.
pub fn write_all<'data>(
    sink: impl Write,
    events: impl IntoIterator<Item = GdsEvent<'data>>,
) -> Result<(), WriteError> {
    let mut writer = GdsWriter::new(sink);
    for event in events {
        writer.write_event(&event)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::{RecordBody, RecordIter};

    /// Coordinates that encode their own index, so a point dropped, duplicated,
    /// or reordered at a record boundary changes the result.
    fn indexed_coords(points: usize) -> Vec<I32> {
        (0..points)
            .flat_map(|i| {
                let i = i32::try_from(i).expect("point index fits i32");
                [I32::new(i), I32::new(-i)]
            })
            .collect()
    }

    fn write_boundary_bytes(
        xy: &[I32],
        multi_xy: bool,
    ) -> Result<Vec<u8>, WriteError> {
        let event = GdsEvent::Element(Element::Boundary(Boundary {
            elflags: None,
            plex: None,
            layer: 5,
            datatype: 3,
            xy: xy.into(),
        }));
        let mut writer = GdsWriter::new(Vec::new()).with_multi_xy(multi_xy);
        writer.write_event(&event)?;
        Ok(writer.into_inner())
    }

    /// Points carried by each XY record in `bytes`, in order.
    fn xy_record_point_counts(bytes: &[u8]) -> Vec<usize> {
        RecordIter::new(bytes)
            .map(|r| r.expect("record parse failed"))
            .filter(|r| r.header.record_type() == RecordType::Xy)
            .map(|r| (usize::from(r.header.length().get()) - 4) / 8)
            .collect()
    }

    #[test]
    fn multi_xy_splits_an_oversized_boundary() {
        let coords = indexed_coords(MAX_XY_POINTS_PER_RECORD + 61);
        let bytes = write_boundary_bytes(&coords, true).expect("write failed");
        assert_eq!(
            xy_record_point_counts(&bytes),
            [MAX_XY_POINTS_PER_RECORD, 61]
        );
    }

    #[test]
    fn multi_xy_split_preserves_every_coordinate() {
        let coords = indexed_coords(MAX_XY_POINTS_PER_RECORD + 61);
        let bytes = write_boundary_bytes(&coords, true).expect("write failed");
        let written: Vec<I32> = RecordIter::new(&bytes)
            .map(|r| r.expect("record parse failed"))
            .filter(|r| r.header.record_type() == RecordType::Xy)
            .flat_map(|r| match r.body {
                RecordBody::FourByteSignedInt(v) => v.to_vec(),
                other => panic!("expected an XY body, got {other:?}"),
            })
            .collect();
        assert_eq!(written, coords);
    }

    #[test]
    fn multi_xy_leaves_a_fitting_boundary_in_one_record() {
        let coords = indexed_coords(MAX_XY_POINTS_PER_RECORD);
        let bytes = write_boundary_bytes(&coords, true).expect("write failed");
        assert_eq!(xy_record_point_counts(&bytes), [MAX_XY_POINTS_PER_RECORD]);
    }

    #[test]
    fn oversized_boundary_errors_without_multi_xy() {
        // The default: GDSII cannot describe this element, so the caller is
        // told rather than handed a header that lies about its body length.
        let coords = indexed_coords(MAX_XY_POINTS_PER_RECORD + 61);
        let expected_body_len = coords.len() * 4;
        let err = write_boundary_bytes(&coords, false)
            .expect_err("expected RecordTooLarge");
        assert!(
            matches!(
                err,
                WriteError::RecordTooLarge {
                    record_type: RecordType::Xy,
                    body_len,
                    max: MAX_RECORD_BODY,
                } if body_len == expected_body_len
            ),
            "unexpected error: {err}"
        );
    }
}
