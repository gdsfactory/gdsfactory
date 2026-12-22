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
use crate::meta::{parse_property_borrowed, CONTEXT_CELL, INFO_KEY};
use crate::model::{
    Aref, Boundary, Cell, CellId, Element, GdsBox, Library, LibraryParts, Node, Path, Port,
    Property, Sref, Strans, Text, Units,
};
use crate::ports::{port_from_meta_with_units, ForeignProfiles, PORTS_PREFIX};
use crate::transform::Transform;
#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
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
    #[cfg(all(target_family = "wasm", target_feature = "simd128"))]
    if bytes.len() >= GDS_PARALLEL_MIN_BYTES {
        if let Some(builder) = ingest_fast(bytes) {
            return builder.finish(metadata);
        }
    }
    let mut builder = Builder::default();
    for event in parser::GdsParser::new(bytes) {
        builder.push(event?);
    }
    builder.finish(metadata)
}

// Below this size, slicing and thread-pool setup cost more than one streaming pass.
#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
const GDS_PARALLEL_MIN_BYTES: usize = 64 * 1024;

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
struct RawRecords<'a> {
    rest: &'a [u8],
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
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
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_i16(body: &[u8]) -> Option<i16> {
    if body.len() < 2 || !body.len().is_multiple_of(2) {
        return None;
    }
    Some(i16::from_be_bytes([body[0], body[1]]))
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_i32(body: &[u8]) -> Option<i32> {
    if body.len() < 4 || !body.len().is_multiple_of(4) {
        return None;
    }
    Some(i32::from_be_bytes([body[0], body[1], body[2], body[3]]))
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_optional_i16(records: &mut RawRecords<'_>, kind: u8) -> Option<Option<i16>> {
    if records.peek_is(kind) {
        raw_i16(records.take(kind, 0x02)?).map(Some)
    } else {
        Some(None)
    }
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_optional_i32(records: &mut RawRecords<'_>, kind: u8) -> Option<Option<i32>> {
    if records.peek_is(kind) {
        raw_i32(records.take(kind, 0x03)?).map(Some)
    } else {
        Some(None)
    }
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_elflags_plex(records: &mut RawRecords<'_>) -> Option<(Option<u16>, Option<i32>)> {
    let elflags = if records.peek_is(0x26) {
        let body = records.take(0x26, 0x01)?;
        if body.len() < 2 || !body.len().is_multiple_of(2) {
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

#[cfg(any(
    test,
    all(
        not(target_family = "wasm"),
        not(all(target_arch = "aarch64", target_endian = "little"))
    )
))]
fn decode_be_i32_scalar(chunks: &[[u8; 4]], dst: &mut [i32]) {
    for (slot, &[a, b, c, d]) in dst.iter_mut().zip(chunks) {
        *slot = i32::from_be_bytes([a, b, c, d]);
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    not(target_arch = "x86_64"),
    not(all(target_arch = "aarch64", target_endian = "little"))
))]
fn decode_be_i32(chunks: &[[u8; 4]], dst: &mut [i32]) {
    assert_eq!(chunks.len(), dst.len());
    decode_be_i32_scalar(chunks, dst);
}

#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
fn decode_be_i32(chunks: &[[u8; 4]], dst: &mut [i32]) {
    assert_eq!(chunks.len(), dst.len());
    // SAFETY: the loop bounds keep every 16-byte load and store inside the
    // input and output slices.
    unsafe { decode_be_i32_wasm(chunks, dst) }
}

#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
unsafe fn decode_be_i32_wasm(chunks: &[[u8; 4]], dst: &mut [i32]) {
    use core::arch::wasm32::*;
    let words = dst.len();
    let src = chunks.as_ptr().cast::<u8>();
    let out = dst.as_mut_ptr().cast::<u8>();
    let mut index = 0usize;
    unsafe {
        let shuffle = u8x16(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
        while index + 4 <= words {
            let bytes = std::ptr::read_unaligned(src.add(index * 4).cast::<v128>());
            let swapped = i8x16_swizzle(bytes, shuffle);
            std::ptr::write_unaligned(out.add(index * 4).cast::<v128>(), swapped);
            index += 4;
        }
        while index < words {
            let p = src.add(index * 4);
            dst[index] = i32::from_be_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
            index += 1;
        }
    }
}

#[cfg(all(
    not(target_family = "wasm"),
    target_arch = "aarch64",
    target_endian = "little"
))]
fn decode_be_i32(chunks: &[[u8; 4]], dst: &mut [i32]) {
    assert_eq!(chunks.len(), dst.len());
    // SAFETY: aarch64 always has NEON; the loop bounds keep every 16-byte
    // load and store inside `chunks` and `dst`.
    unsafe { decode_be_i32_neon(chunks, dst) }
}

#[cfg(all(
    not(target_family = "wasm"),
    target_arch = "aarch64",
    target_endian = "little"
))]
unsafe fn decode_be_i32_neon(chunks: &[[u8; 4]], dst: &mut [i32]) {
    use std::arch::aarch64::*;
    let words = dst.len();
    let src = chunks.as_ptr().cast::<u8>();
    let out = dst.as_mut_ptr();
    let mut index = 0usize;
    unsafe {
        while index + 8 <= words {
            let first = vld1q_u8(src.add(index * 4));
            let second = vld1q_u8(src.add((index + 4) * 4));
            vst1q_u8(out.add(index).cast::<u8>(), vrev32q_u8(first));
            vst1q_u8(out.add(index + 4).cast::<u8>(), vrev32q_u8(second));
            index += 8;
        }
        if index + 4 <= words {
            let bytes = vld1q_u8(src.add(index * 4));
            vst1q_u8(out.add(index).cast::<u8>(), vrev32q_u8(bytes));
            index += 4;
        }
        while index < words {
            let p = src.add(index * 4);
            *out.add(index) = i32::from_be_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
            index += 1;
        }
    }
}

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
const fn repeat_be_shuffle<const N: usize>() -> [i8; N] {
    const PATTERN: [i8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
    let mut mask = [0i8; N];
    let mut index = 0;
    while index < N {
        mask[index] = PATTERN[index & 15];
        index += 1;
    }
    mask
}

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
const BE_SHUFFLE_128: [i8; 16] = repeat_be_shuffle::<16>();

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
const BE_SHUFFLE_256: [i8; 32] = repeat_be_shuffle::<32>();

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
const BE_SHUFFLE_512: [i8; 64] = repeat_be_shuffle::<64>();

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
fn decode_be_i32(chunks: &[[u8; 4]], dst: &mut [i32]) {
    assert_eq!(chunks.len(), dst.len());
    if chunks.len() >= 16
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: the feature checks confirm AVX-512F and AVX-512BW; the
        // lengths are equal, so each masked load and store stays in bounds.
        unsafe { decode_be_i32_avx512(chunks, dst) };
    } else if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("ssse3")
    {
        // SAFETY: the feature checks confirm AVX2 and SSSE3; the loop and
        // tail bounds keep every load and store inside the slices.
        unsafe { decode_be_i32_avx2(chunks, dst) };
    } else {
        decode_be_i32_scalar(chunks, dst);
    }
}

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
#[target_feature(enable = "avx2,ssse3")]
unsafe fn decode_be_i32_avx2(chunks: &[[u8; 4]], dst: &mut [i32]) {
    use std::arch::x86_64::*;
    let words = dst.len();
    let src = chunks.as_ptr().cast::<u8>();
    let out = dst.as_mut_ptr();
    let mut index = 0usize;
    unsafe {
        let mask = _mm256_loadu_si256(BE_SHUFFLE_256.as_ptr().cast::<__m256i>());
        while index + 8 <= words {
            let bytes = _mm256_loadu_si256(src.add(index * 4).cast::<__m256i>());
            let swapped = _mm256_shuffle_epi8(bytes, mask);
            _mm256_storeu_si256(out.add(index).cast::<__m256i>(), swapped);
            index += 8;
        }
        if index + 2 <= words {
            let mask = _mm_loadu_si128(BE_SHUFFLE_128.as_ptr().cast::<__m128i>());
            if index + 4 <= words {
                let bytes = _mm_loadu_si128(src.add(index * 4).cast::<__m128i>());
                let swapped = _mm_shuffle_epi8(bytes, mask);
                _mm_storeu_si128(out.add(index).cast::<__m128i>(), swapped);
                index += 4;
            }
            if index + 2 <= words {
                let bytes = _mm_loadl_epi64(src.add(index * 4).cast::<__m128i>());
                let swapped = _mm_shuffle_epi8(bytes, mask);
                _mm_storel_epi64(out.add(index).cast::<__m128i>(), swapped);
                index += 2;
            }
        }
        while index < words {
            let p = src.add(index * 4);
            *out.add(index) = i32::from_be_bytes([*p, *p.add(1), *p.add(2), *p.add(3)]);
            index += 1;
        }
    }
}

#[cfg(all(not(target_family = "wasm"), target_arch = "x86_64"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn decode_be_i32_avx512(chunks: &[[u8; 4]], dst: &mut [i32]) {
    use std::arch::x86_64::*;
    let words = dst.len();
    let src = chunks.as_ptr().cast::<u8>();
    let out = dst.as_mut_ptr();
    let mut index = 0usize;
    unsafe {
        let mask = _mm512_loadu_si512(BE_SHUFFLE_512.as_ptr().cast::<__m512i>());
        while index < words {
            let take = (words - index).min(16);
            let byte_mask: u64 = if take == 16 {
                u64::MAX
            } else {
                (1u64 << (take * 4)) - 1
            };
            let word_mask: u16 = if take == 16 {
                0xffff
            } else {
                (1u16 << take) - 1
            };
            let bytes = _mm512_maskz_loadu_epi8(byte_mask, src.add(index * 4).cast::<i8>());
            let swapped = _mm512_shuffle_epi8(bytes, mask);
            _mm512_mask_storeu_epi32(out.add(index), word_mask, swapped);
            index += take;
        }
    }
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_append_xy(body: &[u8], xy: &mut Vec<i32>) -> Option<()> {
    let (chunks, rest) = body.as_chunks::<4>();
    if !rest.is_empty() {
        return None;
    }
    let start = xy.len();
    xy.resize(start + chunks.len(), 0);
    decode_be_i32(chunks, &mut xy[start..]);
    Some(())
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_read_xy(records: &mut RawRecords<'_>) -> Option<Vec<i32>> {
    let mut xy = Vec::new();
    raw_append_xy(records.take(0x10, 0x03)?, &mut xy)?;
    while records.peek_is(0x10) {
        raw_append_xy(records.take(0x10, 0x03)?, &mut xy)?;
    }
    Some(xy)
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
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
        if let Some(vec) = &mut heap {
            let start = vec.len();
            vec.resize(start + chunks.len(), 0);
            decode_be_i32(chunks, &mut vec[start..]);
        } else if len + chunks.len() <= inline.len() {
            decode_be_i32(chunks, &mut inline[len..len + chunks.len()]);
            len += chunks.len();
        } else {
            let mut vec = Vec::with_capacity((len + chunks.len()).max(20));
            vec.extend_from_slice(&inline[..len]);
            let start = vec.len();
            vec.resize(start + chunks.len(), 0);
            decode_be_i32(chunks, &mut vec[start..]);
            heap = Some(vec);
        }
        if !records.peek_is(0x10) {
            break;
        }
    }
    Some(match heap {
        Some(vec) => Contours::from(vec),
        None => Contours::from_inline_xy(inline, len),
    })
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_finish_element(records: &mut RawRecords<'_>) -> Option<()> {
    if records.peek_is(0x11) {
        records.take(0x11, 0x00)?;
        Some(())
    } else {
        None
    }
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn raw_read_properties(records: &mut RawRecords<'_>) -> Option<Vec<Property>> {
    let mut props = Vec::new();
    while records.peek_is(0x2B) {
        let attr = raw_i16(records.take(0x2B, 0x02)?)?;
        let body = records.take(0x2C, 0x06)?;
        let value = std::str::from_utf8(body)
            .ok()?
            .trim_end_matches('\0')
            .to_owned();
        props.push(Property { attr, value });
    }
    Some(props)
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn parse_simple_structure(structure: &[u8]) -> Option<CellBuilder> {
    let mut records = RawRecords { rest: structure };
    let bgn = records.take(0x05, 0x02)?;
    if !bgn.len().is_multiple_of(2) {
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
    let mut has_references = false;
    loop {
        match records.peek_kind()? {
            0x07 => {
                records.take(0x07, 0x00)?;
                break;
            }
            0x08 => {
                records.take(0x08, 0x00)?;
                let (elflags, plex) = if records.peek_is(0x0D) {
                    (None, None)
                } else {
                    raw_elflags_plex(&mut records)?
                };
                let layer = raw_i16(records.take(0x0D, 0x02)?)?;
                let datatype = raw_i16(records.take(0x0E, 0x02)?)?;
                let geometry = raw_read_xy_contours(&mut records)?;
                let props = raw_read_properties(&mut records)?;
                raw_finish_element(&mut records)?;
                include_xy(&mut bbox, geometry.exterior().xy);
                elements.push(Element::Boundary(Boundary {
                    elflags,
                    plex,
                    layer,
                    datatype,
                    geometry,
                    props,
                }));
            }
            0x09 => {
                records.take(0x09, 0x00)?;
                let (elflags, plex) = raw_elflags_plex(&mut records)?;
                let layer = raw_i16(records.take(0x0D, 0x02)?)?;
                let datatype = raw_i16(records.take(0x0E, 0x02)?)?;
                let pathtype = raw_optional_i16(&mut records, 0x21)?;
                let width = raw_optional_i32(&mut records, 0x0F)?;
                let bgn_extn = raw_optional_i32(&mut records, 0x30)?;
                let end_extn = raw_optional_i32(&mut records, 0x31)?;
                let xy = raw_read_xy(&mut records)?;
                let props = raw_read_properties(&mut records)?;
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
                    props,
                };
                bbox = bbox.union(path.stroked_bbox());
                elements.push(Element::Path(path));
            }
            0x0A => {
                records.take(0x0A, 0x00)?;
                let (elflags, plex) = raw_elflags_plex(&mut records)?;
                if records.peek_is(0x1A) || records.peek_is(0x1B) || records.peek_is(0x1C) {
                    return None;
                }
                let sname_body = records.take(0x12, 0x06)?;
                let sname = std::str::from_utf8(sname_body)
                    .ok()?
                    .trim_end_matches('\0')
                    .to_owned();
                let xy = raw_read_xy(&mut records)?;
                if xy.len() != 2 {
                    return None;
                }
                let props = raw_read_properties(&mut records)?;
                raw_finish_element(&mut records)?;
                has_references = true;
                elements.push(Element::Sref(Sref {
                    elflags,
                    plex,
                    sname,
                    target: None,
                    strans: None,
                    origin: [xy[0], xy[1]],
                    props,
                    exact: None,
                }));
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
        has_references,
        bbox: (!has_references).then_some(bbox),
    })
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn parse_structure(prefix: &[u8], structure: &[u8]) -> Result<CellBuilder, IngestError> {
    if let Some(cell) = parse_simple_structure(structure) {
        return Ok(cell);
    }
    let mut data = Vec::with_capacity(prefix.len() + structure.len());
    data.extend_from_slice(prefix);
    data.extend_from_slice(structure);
    let mut builder = Builder::default();
    let mut gds = parser::GdsParser::new(&data);
    let mut ended = false;
    while let Some(event) = gds.next() {
        match event? {
            GdsEvent::LibraryBegin(_) => {}
            GdsEvent::StructureEnd => {
                builder.push(GdsEvent::StructureEnd);
                ended = true;
                break;
            }
            GdsEvent::LibraryEnd => break,
            other => builder.push(other),
        }
    }
    if ended
        && !matches!(
            gds.next(),
            Some(Err(parser::ParseError::UnexpectedEof { .. }))
        )
    {
        return Err(IngestError::Parse(parser::ParseError::UnexpectedEof {
            context: "structure",
        }));
    }
    builder
        .cells
        .pop()
        .ok_or(IngestError::Parse(parser::ParseError::UnexpectedEof {
            context: "structure",
        }))
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn gds_prefix_builder(prefix: &[u8]) -> Option<Builder> {
    let mut header_parser = parser::GdsParser::new(prefix);
    let mut builder = Builder::default();
    match header_parser.next() {
        Some(Ok(GdsEvent::LibraryBegin(library))) => {
            builder.push(GdsEvent::LibraryBegin(library));
        }
        _ => return None,
    }
    if !matches!(
        header_parser.next(),
        Some(Err(parser::ParseError::UnexpectedEof { .. }))
    ) {
        return None;
    }
    Some(builder)
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
const GDS_BGNSTR: [u8; 4] = [0x00, 0x1c, 0x05, 0x02];
#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
const GDS_ENDSTR: [u8; 4] = [0x00, 0x04, 0x07, 0x00];
#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
const GDS_ENDLIB: [u8; 4] = [0x00, 0x04, 0x04, 0x00];

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn find_gds_starts_tail(
    bytes: &[u8],
    mut index: usize,
    mut starts: Vec<usize>,
) -> Option<Vec<usize>> {
    let limit = bytes.len().saturating_sub(3);
    while index < limit {
        if bytes[index..index + 4] == GDS_BGNSTR {
            starts.push(index);
            if starts.len() >= 1 << 20 {
                return None;
            }
        }
        index += 1;
    }
    Some(starts)
}

#[cfg(target_arch = "aarch64")]
fn find_gds_starts(bytes: &[u8]) -> Option<Vec<usize>> {
    use std::arch::aarch64::*;
    let mut starts = Vec::new();
    let len = bytes.len();
    let mut index = 0usize;
    // SAFETY: aarch64 always has NEON; the loop bound keeps every 4-byte
    // load at `index + 18` inside `bytes`.
    unsafe {
        let zeros = vdupq_n_u8(0);
        let bs1 = vdupq_n_u8(GDS_BGNSTR[1]);
        let bs2 = vdupq_n_u8(GDS_BGNSTR[2]);
        let bs3 = vdupq_n_u8(GDS_BGNSTR[3]);
        let ptr = bytes.as_ptr();
        while index + 19 <= len {
            let p = ptr.add(index);
            let v0 = vld1q_u8(p);
            let v1 = vld1q_u8(p.add(1));
            let v2 = vld1q_u8(p.add(2));
            let v3 = vld1q_u8(p.add(3));
            let bs = vandq_u8(
                vandq_u8(vceqq_u8(v0, zeros), vceqq_u8(v1, bs1)),
                vandq_u8(vceqq_u8(v2, bs2), vceqq_u8(v3, bs3)),
            );
            let lo = vgetq_lane_u64::<0>(vreinterpretq_u64_u8(bs)) & 0x8080_8080_8080_8080;
            let hi = vgetq_lane_u64::<1>(vreinterpretq_u64_u8(bs)) & 0x8080_8080_8080_8080;
            let mut emit = |mut mask: u64, base: usize| {
                while mask != 0 {
                    let lane = (mask.trailing_zeros() as usize) / 8;
                    starts.push(base + lane);
                    mask &= mask - 1;
                }
            };
            emit(lo, index);
            emit(hi, index + 8);
            if starts.len() >= 1 << 20 {
                return None;
            }
            index += 16;
        }
    }
    find_gds_starts_tail(bytes, index, starts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_gds_starts_avx2(bytes: &[u8]) -> Option<Vec<usize>> {
    use std::arch::x86_64::*;
    let mut starts = Vec::new();
    let len = bytes.len();
    let mut index = 0usize;
    // SAFETY: the loop bound keeps every 32-byte load at `p + 3` inside `bytes`.
    unsafe {
        let zero = _mm256_set1_epi8(0);
        let bs1 = _mm256_set1_epi8(GDS_BGNSTR[1] as i8);
        let bs2 = _mm256_set1_epi8(GDS_BGNSTR[2] as i8);
        let bs3 = _mm256_set1_epi8(GDS_BGNSTR[3] as i8);
        let ptr = bytes.as_ptr();
        while index + 35 <= len {
            let p = ptr.add(index);
            let v0 = _mm256_loadu_si256(p.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(1).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(p.add(2).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(p.add(3).cast::<__m256i>());
            let eq = _mm256_and_si256(
                _mm256_and_si256(_mm256_cmpeq_epi8(v0, zero), _mm256_cmpeq_epi8(v1, bs1)),
                _mm256_and_si256(_mm256_cmpeq_epi8(v2, bs2), _mm256_cmpeq_epi8(v3, bs3)),
            );
            let mut mask = _mm256_movemask_epi8(eq) as u32;
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                starts.push(index + lane);
                mask &= mask - 1;
            }
            if starts.len() >= 1 << 20 {
                return None;
            }
            index += 32;
        }
    }
    find_gds_starts_tail(bytes, index, starts)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn find_gds_starts_avx512(bytes: &[u8]) -> Option<Vec<usize>> {
    use std::arch::x86_64::*;
    let mut starts = Vec::new();
    let len = bytes.len();
    let mut index = 0usize;
    // SAFETY: the loop bound keeps every 64-byte load at `p + 3` inside `bytes`.
    unsafe {
        let zero = _mm512_set1_epi8(0);
        let bs1 = _mm512_set1_epi8(GDS_BGNSTR[1] as i8);
        let bs2 = _mm512_set1_epi8(GDS_BGNSTR[2] as i8);
        let bs3 = _mm512_set1_epi8(GDS_BGNSTR[3] as i8);
        let ptr = bytes.as_ptr();
        while index + 67 <= len {
            let p = ptr.add(index);
            let v0 = _mm512_loadu_si512(p.cast::<__m512i>());
            let v1 = _mm512_loadu_si512(p.add(1).cast::<__m512i>());
            let v2 = _mm512_loadu_si512(p.add(2).cast::<__m512i>());
            let v3 = _mm512_loadu_si512(p.add(3).cast::<__m512i>());
            let mut mask = _mm512_cmpeq_epi8_mask(v0, zero)
                & _mm512_cmpeq_epi8_mask(v1, bs1)
                & _mm512_cmpeq_epi8_mask(v2, bs2)
                & _mm512_cmpeq_epi8_mask(v3, bs3);
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                starts.push(index + lane);
                mask &= mask - 1;
            }
            if starts.len() >= 1 << 20 {
                return None;
            }
            index += 64;
        }
    }
    find_gds_starts_tail(bytes, index, starts)
}

#[cfg(target_arch = "x86_64")]
fn find_gds_starts(bytes: &[u8]) -> Option<Vec<usize>> {
    if std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
    {
        // SAFETY: the feature checks confirm both required AVX-512 targets.
        return unsafe { find_gds_starts_avx512(bytes) };
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the feature check confirms AVX2 support.
        return unsafe { find_gds_starts_avx2(bytes) };
    }
    find_gds_starts_tail(bytes, 0, Vec::new())
}

#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
fn find_gds_starts(bytes: &[u8]) -> Option<Vec<usize>> {
    // SAFETY: the loop bound keeps every 16-byte load at `index + 18` inside
    // `bytes`.
    unsafe { find_gds_starts_wasm(bytes) }
}

#[cfg(all(target_family = "wasm", target_feature = "simd128"))]
unsafe fn find_gds_starts_wasm(bytes: &[u8]) -> Option<Vec<usize>> {
    use core::arch::wasm32::*;
    let mut starts = Vec::new();
    let len = bytes.len();
    let mut index = 0usize;
    unsafe {
        let zero = u8x16_splat(0);
        let bs1 = u8x16_splat(GDS_BGNSTR[1]);
        let bs2 = u8x16_splat(GDS_BGNSTR[2]);
        let bs3 = u8x16_splat(GDS_BGNSTR[3]);
        let ptr = bytes.as_ptr();
        while index + 19 <= len {
            let p = ptr.add(index);
            let v0 = std::ptr::read_unaligned(p.cast::<v128>());
            let v1 = std::ptr::read_unaligned(p.add(1).cast::<v128>());
            let v2 = std::ptr::read_unaligned(p.add(2).cast::<v128>());
            let v3 = std::ptr::read_unaligned(p.add(3).cast::<v128>());
            let eq = v128_and(
                v128_and(i8x16_eq(v0, zero), i8x16_eq(v1, bs1)),
                v128_and(i8x16_eq(v2, bs2), i8x16_eq(v3, bs3)),
            );
            let mut mask = u32::from(i8x16_bitmask(eq));
            while mask != 0 {
                let lane = mask.trailing_zeros() as usize;
                starts.push(index + lane);
                mask &= mask - 1;
            }
            if starts.len() >= 1 << 20 {
                return None;
            }
            index += 16;
        }
    }
    find_gds_starts_tail(bytes, index, starts)
}

#[cfg(all(
    not(target_arch = "aarch64"),
    not(target_arch = "x86_64"),
    not(target_family = "wasm")
))]
fn find_gds_starts(bytes: &[u8]) -> Option<Vec<usize>> {
    find_gds_starts_tail(bytes, 0, Vec::new())
}

#[cfg(any(not(target_family = "wasm"), target_feature = "simd128"))]
fn ingest_fast(bytes: &[u8]) -> Option<Builder> {
    if !bytes.ends_with(&GDS_ENDLIB) {
        return None;
    }
    let endlib = bytes.len() - GDS_ENDLIB.len();
    if endlib < 4 || bytes[endlib - 4..endlib] != GDS_ENDSTR {
        return None;
    }
    let starts = find_gds_starts(bytes)?;
    if starts.len() < 2 {
        return None;
    }
    let first_index = starts
        .iter()
        .position(|&start| gds_prefix_builder(&bytes[..start]).is_some())?;
    let mut prefix_builder = gds_prefix_builder(&bytes[..starts[first_index]])?;
    let mut kept = Vec::with_capacity(starts.len());
    let first = starts[first_index];
    kept.push(first);
    for &start in &starts[first_index + 1..] {
        if start < endlib && start >= 4 && bytes[start - 4..start] == GDS_ENDSTR {
            kept.push(start);
        }
    }
    if kept.len() < 2 {
        return None;
    }
    let prefix = &bytes[..first];
    let mut ranges = Vec::with_capacity(kept.len());
    for pair in kept.windows(2) {
        ranges.push((pair[0], pair[1]));
    }
    ranges.push((*kept.last()?, endlib));
    #[cfg(not(target_family = "wasm"))]
    let cells = {
        use rayon::prelude::*;
        ranges
            .par_iter()
            .map(|&(start, end)| parse_structure(prefix, &bytes[start..end]))
            .collect::<Result<Vec<_>, _>>()
            .ok()?
    };
    #[cfg(target_family = "wasm")]
    let cells = ranges
        .iter()
        .map(|&(start, end)| parse_structure(prefix, &bytes[start..end]))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    prefix_builder.cells = cells;
    Some(prefix_builder)
}

#[cfg(not(target_family = "wasm"))]
fn ingest_parallel(bytes: &[u8]) -> Option<Builder> {
    if bytes.len() < GDS_PARALLEL_MIN_BYTES || rayon::current_num_threads() <= 1 {
        return None;
    }
    if let Some(builder) = ingest_fast(bytes) {
        return Some(builder);
    }
    ingest_parallel_streaming(bytes)
}

#[cfg(not(target_family = "wasm"))]
fn ingest_parallel_streaming(bytes: &[u8]) -> Option<Builder> {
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
        if let Ok((key, value)) = parse_property_borrowed(line) {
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
        let Ok((key, value)) = parse_property_borrowed(line) else {
            if line.contains(PORTS_PREFIX) {
                return Err(IngestError::InvalidPortMetadata(cell.into()));
            }
            continue;
        };
        if key.as_ref() == INFO_KEY {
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

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::{
        decode_be_i32, decode_be_i32_scalar, find_gds_starts, find_gds_starts_tail, GDS_BGNSTR,
    };

    #[test]
    fn coordinate_decode_matches_scalar_across_lengths() {
        for len in 0usize..=65 {
            let bytes: Vec<u8> = (0..len * 4).map(|i| (i * 37 + 11) as u8).collect();
            let chunks = bytes.as_chunks::<4>().0;
            let mut decoded = vec![0i32; len];
            decode_be_i32(chunks, &mut decoded);
            let mut expected = vec![0i32; len];
            decode_be_i32_scalar(chunks, &mut expected);
            assert_eq!(decoded, expected, "len {len}");
            for (slot, chunk) in decoded.iter().zip(chunks) {
                assert_eq!(*slot, i32::from_be_bytes(*chunk));
            }
        }
    }

    #[test]
    fn boundary_coords_match_slice_construction_across_tails() {
        use super::raw_read_xy_contours;
        use crate::Contours;

        fn xy_record(words: &[i32]) -> Vec<u8> {
            let length = (4 + words.len() * 4) as u16;
            let mut record = Vec::with_capacity(usize::from(length));
            record.extend_from_slice(&length.to_be_bytes());
            record.extend_from_slice(&[0x10, 0x03]);
            for word in words {
                record.extend_from_slice(&word.to_be_bytes());
            }
            record
        }

        for len in 0usize..=21 {
            let coords: Vec<i32> = (0..len)
                .map(|i| match i % 5 {
                    0 => i32::MIN,
                    1 => i32::MAX,
                    2 => -1,
                    3 => 0,
                    _ => (i as i32) * 4096 - 30_000,
                })
                .collect();
            for split in 0..=len {
                let mut bytes = xy_record(&coords[..split]);
                bytes.extend_from_slice(&xy_record(&coords[split..]));
                let mut records = super::RawRecords { rest: &bytes };
                let geometry = raw_read_xy_contours(&mut records).expect("boundary coordinates");
                assert_eq!(
                    geometry,
                    Contours::from_xy_slice(&coords),
                    "len {len} split {split}"
                );
                assert_eq!(geometry.exterior().xy, coords.as_slice());
                assert_eq!(geometry.hole_count(), 0);
            }
        }
    }

    #[test]
    fn marker_scan_matches_scalar_across_vector_boundaries() {
        for len in 0usize..=160 {
            let mut bytes: Vec<u8> = (0..len).map(|i| (i * 73 + 19) as u8).collect();
            let positions = [
                0,
                1,
                7,
                8,
                15,
                16,
                17,
                31,
                32,
                33,
                34,
                63,
                64,
                65,
                66,
                len.saturating_sub(4),
                len / 2,
            ];
            for pos in positions {
                if pos + 4 <= len {
                    bytes[pos..pos + 4].copy_from_slice(&GDS_BGNSTR);
                }
            }
            assert_eq!(
                find_gds_starts(&bytes),
                find_gds_starts_tail(&bytes, 0, Vec::new()),
                "len {len}"
            );
        }
    }
}
