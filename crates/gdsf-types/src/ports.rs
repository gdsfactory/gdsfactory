//! Port metadata. XS1 is self-contained. The public rectangle declaration is
//! only a projection for readers that do not understand the native stack.

use std::collections::{BTreeMap, HashMap};

use crate::meta::{parse_value, MetaValue};
use crate::model::{Port, Units, PORT_TYPE_INFO_KEY};
use crate::symbol_placement::PortDomain;
use crate::{Profile, ProfileOrigin};

/// The key prefix of a port entry, `kfactory:ports:<n>`.
pub const PORTS_PREFIX: &str = "kfactory:ports:";

/// The key prefix of gdsfactory's layout-level cross-section entry,
/// `kfactory:cross_section:<name>`: a map with the `width` (database units)
/// and the `layer_enclosure` it is drawn on.
pub const CROSS_SECTION_PREFIX: &str = "kfactory:cross_section:";

/// The key prefix of gdsfactory's layout-level layer-enclosure entry,
/// `kfactory:layer_enclosure:<name>`: a map whose `main_layer` is the layer a
/// cross-section is drawn on.
pub const LAYER_ENCLOSURE_PREFIX: &str = "kfactory:layer_enclosure:";

const XS: &str = "gdsf:xs";
const LABEL: &str = "gdsf:xs_name";
const ORIGIN: &str = "gdsf:origin";
const EXACT: &str = "gdsf:exact";
const ANGLE_KEY: &str = "gdsf:angle";
const DOMAIN_KEY: &str = "gdsf:domain";
const USER_KEY: &str = "gdsf:info";

/// Wrap a port heading into `[0, 360)`, keeping `0.0` positive zero.
#[inline]
#[must_use]
pub fn normalize_port_angle(angle: f64) -> f64 {
    let wrapped = angle.rem_euclid(360.0);
    // A tiny negative angle can round up to 360.0; normalize both ends.
    if wrapped >= 360.0 || wrapped == 0.0 {
        0.0
    } else {
        wrapped
    }
}

/// A port as its metadata entry ([`PORTS_PREFIX`]-suffixed key aside).
#[must_use]
pub fn port_to_meta(port: &Port) -> MetaValue {
    port_to_meta_with_units(port, Units::default())
}

pub(crate) fn port_to_meta_with_units(port: &Port, units: Units) -> MetaValue {
    // Expose ordinary metadata to other readers, but isolate keys in our
    // namespace so even a user field called "gdsf:angle" survives.
    let mut info = BTreeMap::new();
    let mut reserved = BTreeMap::new();
    let port_type = port.port_type();
    for (key, value) in &port.info {
        // set_port_type restores custom labels in info on read.
        if key == PORT_TYPE_INFO_KEY && PortDomain::parse(&port_type).is_none() {
            continue;
        }
        let map = if key.starts_with("gdsf:") {
            &mut reserved
        } else {
            &mut info
        };
        map.insert(key.clone(), MetaValue::from(value));
    }
    if !reserved.is_empty() {
        info.insert(USER_KEY.to_owned(), MetaValue::Map(reserved));
    }
    if PortDomain::from_port_type(&port_type) != Some(port.domain) {
        info.insert(
            DOMAIN_KEY.to_owned(),
            MetaValue::Text(port.domain.name().to_owned()),
        );
    }
    let profile = &port.cross_section;
    info.insert(XS.into(), MetaValue::Text(profile.wire()));
    if !profile.label().is_empty() {
        info.insert(LABEL.into(), MetaValue::Text(profile.label().into()));
    }
    if let Some(origin) = profile.origin() {
        info.insert(ORIGIN.into(), MetaValue::Text(origin.token().into()));
    }
    if let Some(point) = port.exact {
        info.insert(
            EXACT.into(),
            MetaValue::List(point.into_iter().map(MetaValue::Float).collect()),
        );
    }
    // A plain Trans uses integer database units; DCplxTrans carries
    // microns. Rounding the angle before choosing the variant would
    // misclassify e.g. 90.25 degrees as a quarter turn.
    // KLayout names a reflection by its axis. Reflecting across an
    // axis at θ maps the positive x direction to a heading of 2θ.
    let heading = normalize_port_angle(port.angle);
    let angle = if port.mirror { heading / 2.0 } else { heading };
    // Halving a heading can lose a bit if the mirror axis is subnormal.
    if port.mirror && angle * 2.0 != heading {
        info.insert(ANGLE_KEY.into(), MetaValue::Float(heading));
    }
    // A plain `Trans` covers the eight orientations of the square: rotations
    // in 90-degree steps and reflections whose axis is in 45-degree steps, so
    // a mirrored 90- or 270-degree heading is `m45` or `m135`.
    let (trans_key, trans) = if heading % 90.0 == 0.0 && (angle as i64) as f64 == angle {
        (
            "trans",
            MetaValue::Transform {
                mirror: port.mirror,
                angle: angle as i64,
                x: i64::from(port.position[0]),
                y: i64::from(port.position[1]),
            },
        )
    } else {
        (
            "dcplx_trans",
            MetaValue::DcplxTransform {
                mirror: port.mirror,
                angle,
                mag: 1.0,
                x: units.dbu_to_um(i64::from(port.position[0])),
                y: units.dbu_to_um(i64::from(port.position[1])),
            },
        )
    };
    let mut entry = BTreeMap::from([
        (
            "cross_section".to_owned(),
            MetaValue::Text(Rectangle::of(port).map_or_else(
                || {
                    format!(
                        "gdsf_xs_{:016x}",
                        crate::definition::fnv1a(&profile.encode())
                    )
                },
                Rectangle::name,
            )),
        ),
        ("info".to_owned(), MetaValue::Map(info)),
        ("name".to_owned(), MetaValue::Text(port.name.clone())),
        (trans_key.to_owned(), trans),
    ]);
    if port_type != PortDomain::Unspecified.name() {
        entry.insert("port_type".to_owned(), MetaValue::Text(port_type));
    }
    MetaValue::Map(entry)
}

/// The profiles a foreign (gdsfactory-written) file's layout-level metadata
/// names: its `kfactory:cross_section:<name>` and
/// `kfactory:layer_enclosure:<name>` entries. A foreign port's
/// `cross_section` text is looked up here ([`port_from_meta_in`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ForeignProfiles {
    /// Cross-section name to its layer enclosure's name and its width.
    cross_sections: HashMap<String, (String, i32)>,
    ambiguous: std::collections::HashSet<String>,
    /// Layer enclosure name to its main layer and datatype.
    enclosures: HashMap<String, (i16, i16)>,
}

impl ForeignProfiles {
    /// Records a layout-level metadata entry. Returns whether `key` is a
    /// cross-section or layer-enclosure entry; one that names no width or no
    /// main layer is skipped.
    pub fn add(&mut self, key: &str, value: &MetaValue) -> bool {
        // Reject repeated declarations, including malformed duplicates:
        // choosing the last declaration makes geometry depend on file order.
        if key
            .strip_prefix(CROSS_SECTION_PREFIX)
            .is_some_and(|n| self.cross_sections.contains_key(n))
            || key
                .strip_prefix(LAYER_ENCLOSURE_PREFIX)
                .is_some_and(|n| self.enclosures.contains_key(n))
        {
            self.ambiguous.insert(key.to_owned());
        }
        let MetaValue::Map(entry) = value else {
            return key.starts_with(CROSS_SECTION_PREFIX)
                || key.starts_with(LAYER_ENCLOSURE_PREFIX);
        };
        if let Some(name) = key.strip_prefix(CROSS_SECTION_PREFIX) {
            let width = match entry.get("width") {
                Some(MetaValue::Int(width) | MetaValue::Index(width)) => i32::try_from(*width).ok(),
                _ => None,
            };
            if let (Some(width), Some(MetaValue::Text(enclosure))) =
                (width, entry.get("layer_enclosure"))
            {
                self.cross_sections
                    .insert(name.to_owned(), (enclosure.clone(), width));
            }
            true
        } else if let Some(name) = key.strip_prefix(LAYER_ENCLOSURE_PREFIX) {
            if let Some(MetaValue::Layer {
                layer, datatype, ..
            }) = entry.get("main_layer")
            {
                self.enclosures.insert(name.to_owned(), (*layer, *datatype));
            }
            true
        } else {
            false
        }
    }

    /// The built-in profile a cross-section name resolves to: its main layer
    /// and width. `None` when either entry is missing.
    #[must_use]
    pub fn profile(&self, cross_section: &str) -> Option<Profile> {
        let (enclosure, width) = self.cross_sections.get(cross_section)?;
        if self
            .ambiguous
            .contains(&format!("{CROSS_SECTION_PREFIX}{cross_section}"))
            || self
                .ambiguous
                .contains(&format!("{LAYER_ENCLOSURE_PREFIX}{enclosure}"))
        {
            return None;
        }
        let (layer, datatype) = self.enclosures.get(enclosure)?;
        (*width > 0).then(|| Profile::rectangle(*layer, *datatype, *width))
    }
}

/// The entry of a port that an older file spreads over one
/// `kfactory:ports:<n>:<field>` entry per field. The oldest writers spelled
/// the transform as a text.
pub(crate) fn port_entry_from_fields(fields: BTreeMap<String, MetaValue>) -> MetaValue {
    let mut entry = BTreeMap::new();
    let mut info = BTreeMap::new();
    for (field, value) in fields {
        if let Some(key) = field.strip_prefix("info:") {
            info.insert(key.to_owned(), value);
            continue;
        }
        let tag = match field.as_str() {
            "trans" => "trans",
            "dcplx_trans" => "dcplxtrans",
            _ => "",
        };
        let value = match value {
            MetaValue::Text(text) if !tag.is_empty() => {
                parse_value(&format!("[{tag}:{text}]")).unwrap_or(MetaValue::Text(text))
            }
            value => value,
        };
        entry.insert(field, value);
    }
    entry.insert("info".to_owned(), MetaValue::Map(info));
    MetaValue::Map(entry)
}

/// The rectangle of an entry that names its `layer` and `width` itself.
fn inline_profile(entry: &BTreeMap<String, MetaValue>) -> Option<Profile> {
    let MetaValue::Layer {
        layer, datatype, ..
    } = entry.get("layer")?
    else {
        return None;
    };
    let (MetaValue::Int(width) | MetaValue::Index(width)) = entry.get("width")? else {
        return None;
    };
    let width = i32::try_from(*width).ok().filter(|width| *width > 0)?;
    Some(Profile::rectangle(*layer, *datatype, width))
}

/// Decode a self-contained port without layout-level profile declarations.
#[must_use]
pub fn port_from_meta(value: &MetaValue) -> Option<Port> {
    port_from_meta_in(value, &ForeignProfiles::default())
}

/// Decode a port, resolving a foreign `cross_section` through `profiles`.
/// An invalid name, transform or profile yields `None`.
#[must_use]
pub fn port_from_meta_in(value: &MetaValue, profiles: &ForeignProfiles) -> Option<Port> {
    port_from_meta_with_units(value, profiles, Units::default())
}

pub(crate) fn has_origin(value: &MetaValue) -> bool {
    let MetaValue::Map(entry) = value else {
        return false;
    };
    matches!(entry.get("info"), Some(MetaValue::Map(info)) if info.contains_key(XS) && info.contains_key(ORIGIN))
}

/// KLayout names the mirror axis. The port points at twice that angle.
fn read_transform(
    entry: &BTreeMap<String, MetaValue>,
    units: Units,
) -> Option<(f64, bool, [i32; 2])> {
    let (axis, mirror, position) = match (entry.get("trans"), entry.get("dcplx_trans")) {
        (
            Some(MetaValue::Transform {
                angle,
                mirror,
                x,
                y,
            }),
            None | Some(MetaValue::Nil),
        ) => (
            *angle as f64,
            *mirror,
            [i32::try_from(*x).ok()?, i32::try_from(*y).ok()?],
        ),
        (
            None | Some(MetaValue::Nil),
            Some(MetaValue::DcplxTransform {
                angle,
                mirror,
                x,
                y,
                ..
            }),
        ) => (
            *angle,
            *mirror,
            [units.um_to_dbu(*x).ok()?, units.um_to_dbu(*y).ok()?],
        ),
        _ => return None,
    };
    Some((if mirror { 2.0 * axis } else { axis }, mirror, position))
}

// A pre-XS1 reference used its factory's leaf name and a rounded transform.
// A separately declared rectangle may also carry a qualified reference, so
// the reference by itself does not establish which convention wrote the file.
fn rounded_reference(
    entry: &BTreeMap<String, MetaValue>,
    info: &BTreeMap<String, MetaValue>,
) -> bool {
    let (Some(MetaValue::Text(name)), Some(MetaValue::Map(reference))) =
        (entry.get("cross_section"), info.get("gdsf:reference"))
    else {
        return false;
    };
    matches!(reference.get("definition"), Some(MetaValue::Text(factory)) if factory.rsplit('.').next() == Some(name.as_str()))
        && matches!(reference.get("params"), Some(MetaValue::Map(_)))
        && matches!(info.get(ANGLE_KEY), Some(MetaValue::Float(_)))
}

pub(crate) fn port_from_meta_with_units(
    value: &MetaValue,
    profiles: &ForeignProfiles,
    units: Units,
) -> Option<Port> {
    let MetaValue::Map(entry) = value else {
        return None;
    };
    let MetaValue::Text(name) = entry.get("name")? else {
        return None;
    };
    let (mut angle, mut mirror, position) = read_transform(entry, units)?;

    let mut exact = None;
    let mut native = None;
    let mut rounded = false;
    if let Some(MetaValue::Map(info)) = entry.get("info") {
        if let Some(field) = info.get(XS) {
            let MetaValue::Text(text) = field else {
                return None;
            };
            let profile = Profile::from_wire(text).ok()?;
            let label = match info.get(LABEL) {
                Some(MetaValue::Text(label)) => label.clone(),
                _ => String::new(),
            };
            let origin = match info.get(ORIGIN) {
                Some(MetaValue::Text(token)) => ProfileOrigin::try_from(token.clone()).ok(),
                _ => None,
            };
            native = Some(profile.bind(label, origin));
            if let Some(MetaValue::List(coords)) = info.get(EXACT) {
                let [MetaValue::Float(x), MetaValue::Float(y)] = coords.as_slice() else {
                    return None;
                };
                if !x.is_finite()
                    || !y.is_finite()
                    || x.round() != f64::from(position[0])
                    || y.round() != f64::from(position[1])
                {
                    return None;
                }
                exact = Some([*x, *y]);
            }
        } else if rounded_reference(entry, info) {
            // These writers used DBU displacements even in DCplxTrans. An
            // external layer declaration cannot resolve that unit ambiguity.
            if !matches!(entry.get("trans"), Some(MetaValue::Transform { .. })) {
                return None;
            }
            rounded = true;
        }
        if let Some(MetaValue::Float(saved)) = info.get(ANGLE_KEY) {
            // Only restore precision that the transform cannot carry. A stale
            // angle must never rotate a port after a standard transform edit.
            if rounded && saved.round() == angle {
                angle = *saved;
                if let Some(MetaValue::Bool(reflected)) = info.get("gdsf:mirror") {
                    mirror = *reflected;
                }
            } else if native.is_some() && mirror && saved / 2.0 * 2.0 == angle {
                angle = *saved;
            }
        }
    }
    if !angle.is_finite() {
        return None;
    }
    let angle = normalize_port_angle(angle);
    let native_info = native.is_some() || rounded;
    let cross_section = native.or_else(|| match entry.get("cross_section") {
        Some(MetaValue::Text(name)) => profiles.profile(name),
        None => inline_profile(entry),
        _ => None,
    })?;
    let mut port = Port {
        name: name.clone(),
        position,
        exact,
        angle,
        cross_section,
        domain: PortDomain::Unspecified,
        info: crate::info::Info::new(),
        mirror,
    };
    if let Some(MetaValue::Text(port_type)) = entry.get("port_type") {
        port.set_port_type(port_type);
    }
    let Some(MetaValue::Map(info)) = entry.get("info") else {
        return Some(port);
    };
    // Foreign tools can use gdsf:* as ordinary user keys.
    for (key, value) in info {
        if native_info {
            match key.as_str() {
                XS | LABEL | ORIGIN | EXACT | DOMAIN_KEY | USER_KEY | ANGLE_KEY | "gdsf:mirror"
                | "gdsf:reference" => continue,
                // Older writers also copied the custom port type to info.
                PORT_TYPE_INFO_KEY
                    if matches!(entry.get(PORT_TYPE_INFO_KEY), Some(MetaValue::Text(_)))
                        && matches!(value, MetaValue::Text(label) if PortDomain::parse(label).is_none()) =>
                {
                    continue
                }
                _ => {}
            }
        }
        if let Some(value) = value.to_info() {
            port.info.insert(key.clone(), value);
        }
    }
    if !native_info {
        return Some(port);
    }
    if let Some(MetaValue::Text(domain)) = info.get(DOMAIN_KEY) {
        port.domain = PortDomain::parse(domain).unwrap_or(port.domain);
    }
    if let Some(MetaValue::Map(user)) = info.get(USER_KEY) {
        for (key, value) in user {
            if !key.starts_with("gdsf:") {
                continue;
            }
            let Some(value) = value.to_info() else {
                continue;
            };
            if port.info.insert(key.clone(), value).is_some() {
                return None;
            }
        }
    }
    Some(port)
}

/// Foreign readers resolve a profile by its layout-level name. "rect"
/// alone conflates every layer and width, and does not name a factory in
/// their registry. Only publish a symmetric profile we can describe exactly.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Rectangle {
    layer: i16,
    datatype: i16,
    width: i32,
}

/// The foreign projection must not advertise a different physical aperture.
pub fn projectable(port: &Port) -> bool {
    Rectangle::of(port).is_some()
}

impl Rectangle {
    fn of(port: &Port) -> Option<Self> {
        Self::from_profile(port.cross_section.value())
    }

    /// The foreign declaration describes a physical aperture. Preserve
    /// the complete native value (name, radius, domain, etc.) separately.
    fn from_profile(profile: &crate::CrossSection) -> Option<Self> {
        let [band] = profile.bands.as_slice() else {
            return None;
        };
        if profile.core_bands != [0] || band.max <= 0 || band.min != -band.max {
            return None;
        }
        Some(Self {
            layer: band.layer,
            datatype: band.datatype,
            width: band.max.checked_mul(2)?,
        })
    }

    fn enclosure(self) -> String {
        format!("gdsf_L{}_D{}", self.layer, self.datatype)
    }

    fn name(self) -> String {
        format!("{}_W{}", self.enclosure(), self.width)
    }
}

/// The layout context shared by GDS and OASIS. Emit each enclosure once,
/// before its cross sections, independent of cell and port traversal order.
pub(crate) fn profile_lines(library: &crate::model::Library) -> Vec<String> {
    use crate::meta::serialize_property;
    let profiles: std::collections::BTreeSet<_> = library
        .cells()
        .iter()
        .flat_map(|cell| cell.ports.iter())
        .filter_map(Rectangle::of)
        .collect();
    let mut lines = Vec::new();
    let mut previous = None;
    for profile in profiles {
        let Rectangle {
            layer,
            datatype,
            width,
        } = profile;
        let enclosure = profile.enclosure();
        if previous != Some((layer, datatype)) {
            let info = MetaValue::Map(BTreeMap::from([
                (
                    "main_layer".to_owned(),
                    MetaValue::Layer {
                        name: String::new(),
                        layer,
                        datatype,
                    },
                ),
                ("name".to_owned(), MetaValue::Text(enclosure.clone())),
                ("sections".to_owned(), MetaValue::List(Vec::new())),
            ]));
            lines.push(serialize_property(
                &format!("{LAYER_ENCLOSURE_PREFIX}{enclosure}"),
                &info,
            ));
            previous = Some((layer, datatype));
        }
        let info = MetaValue::Map(BTreeMap::from([
            ("layer_enclosure".to_owned(), MetaValue::Text(enclosure)),
            ("width".to_owned(), MetaValue::Int(i64::from(width))),
        ]));
        lines.push(serialize_property(
            &format!("{CROSS_SECTION_PREFIX}{}", profile.name()),
            &info,
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn builtin_port() -> Port {
        Port {
            name: "o1".to_owned(),
            position: [0, 100],
            exact: None,
            angle: 180.0,
            cross_section: Profile::rectangle(1, 5, 500),
            domain: PortDomain::Unspecified,
            info: crate::info::Info::new(),
            mirror: false,
        }
    }

    #[test]
    fn provenance_is_a_token_not_an_executable_recipe() {
        let mut port = builtin_port();
        port.cross_section = port.cross_section.bind(
            "demo.strip".into(),
            ProfileOrigin::new("demo.strip", crate::CellKey(123)),
        );
        let mut meta = port_to_meta(&port);
        assert_eq!(port_from_meta(&meta), Some(port));
        let MetaValue::Map(entry) = &mut meta else {
            panic!()
        };
        let Some(MetaValue::Map(info)) = entry.get_mut("info") else {
            panic!()
        };
        assert!(!info.contains_key("gdsf:reference"));
        info.insert(XS.into(), MetaValue::Text("2:broken".into()));
        assert!(port_from_meta(&meta).is_none());
    }

    #[test]
    fn port_headings_wrap_into_a_full_turn() {
        for (angle, expected) in [(-90.0, 270.0), (360.0, 0.0), (450.0, 90.0), (-270.0, 90.0)] {
            let mut port = builtin_port();
            port.angle = angle;
            let meta = port_to_meta(&port);
            let MetaValue::Map(entry) = &meta else {
                panic!("a map");
            };
            assert_eq!(
                entry.get("trans"),
                Some(&MetaValue::Transform {
                    mirror: false,
                    angle: expected as i64,
                    x: 0,
                    y: 100,
                }),
                "angle {angle}"
            );
            assert_eq!(
                port_from_meta(&meta).unwrap().angle,
                expected,
                "angle {angle}"
            );
        }
        let mut mirror = builtin_port();
        mirror.angle = -90.0;
        mirror.mirror = true;
        let meta = port_to_meta(&mirror);
        let MetaValue::Map(entry) = &meta else {
            panic!("a map");
        };
        assert_eq!(
            entry.get("trans"),
            Some(&MetaValue::Transform {
                mirror: true,
                angle: 135,
                x: 0,
                y: 100,
            })
        );
        let read = port_from_meta(&meta).unwrap();
        assert_eq!((read.angle, read.mirror), (270.0, true));
    }

    #[test]
    fn a_port_round_trips() {
        let port = builtin_port();
        let meta = port_to_meta(&port);
        let read = port_from_meta(&meta).expect("a port");
        assert_eq!(read, port);
    }

    #[test]
    fn a_name_without_a_declaration_is_not_geometry() {
        let value = crate::meta::parse_value(
            "{'cross_section'=>'strip','info'=>{'cross_section'=>'strip'},\
             'name'=>'o2','port_type'=>'optical','trans'=>[trans:r0 5000,0]}",
        )
        .unwrap();
        assert!(port_from_meta(&value).is_none());
    }

    fn foreign_profiles(lines: &[&str]) -> ForeignProfiles {
        let mut profiles = ForeignProfiles::default();
        for line in lines {
            let (key, value) = crate::meta::parse_property(line).unwrap();
            assert!(profiles.add(&key, &value), "{key} is a profile entry");
        }
        profiles
    }

    #[test]
    fn a_foreign_port_names_the_layer_and_width_of_its_cross_section() {
        let profiles = foreign_profiles(&[
            "META('kfactory:layer_enclosure:bf9155fe')={'main_layer'=>[layer:SLAB150 (2/0)],\
             'name'=>'bf9155fe','sections'=>()}",
            "META('kfactory:cross_section:bf9155fe_500')={'layer_enclosure'=>'bf9155fe',\
             'width'=>#500}",
            "META('kfactory:layer_enclosure:ab83b89f')={'main_layer'=>[layer:77/3],\
             'name'=>'ab83b89f','sections'=>()}",
            "META('kfactory:cross_section:ab83b89f_2000')={'layer_enclosure'=>'ab83b89f',\
             'width'=>#2000}",
        ]);
        let entry = |cross_section: &str| {
            crate::meta::parse_value(&format!(
                "{{'cross_section'=>'{cross_section}','info'=>{{}},'name'=>'o1',\
                 'port_type'=>'optical','trans'=>[trans:r180 0,0]}}"
            ))
            .unwrap()
        };
        let port = port_from_meta_in(&entry("bf9155fe_500"), &profiles).expect("a port");
        assert_eq!(port.cross_section, Profile::rectangle(2, 0, 500));
        assert_eq!(port.domain, PortDomain::Optical);
        let unnamed = port_from_meta_in(&entry("ab83b89f_2000"), &profiles).expect("a port");
        assert_eq!(unnamed.cross_section, Profile::rectangle(77, 3, 2000));
        // A cross-section with no entry falls back to the default layer.
        assert!(port_from_meta_in(&entry("unknown_500"), &profiles).is_none());
    }

    #[test]
    fn stale_native_pose_cannot_override_an_edited_transform() {
        for (transform, angle, mirror) in [
            ("'trans'=>[trans:r180 4000,-250]", 180.0, false),
            ("'trans'=>[trans:m135 4000,-250]", 270.0, true),
            (
                "'dcplx_trans'=>[dcplxtrans:r123.75 *1 4,-0.25]",
                123.75,
                false,
            ),
            (
                "'dcplx_trans'=>[dcplxtrans:m45.125 *1 4,-0.25]",
                90.25,
                true,
            ),
        ] {
            let value = crate::meta::parse_value(&format!(
                "{{'name'=>'p',{transform},'info'=>{{'gdsf:xs'=>'1:AQECAPMD9AMBAJBOAA',\
                 'gdsf:angle'=>##76.25,'gdsf:mirror'=>true}}}}"
            ))
            .unwrap();
            let port = port_from_meta(&value).unwrap();
            assert_eq!((port.angle, port.mirror), (angle, mirror));
            assert_eq!(port.position, [4000, -250]);
        }
    }

    #[test]
    fn a_foreign_users_info_cannot_turn_or_reclassify_a_port() {
        let profiles = foreign_profiles(&[
            "META('kfactory:layer_enclosure:e')={'main_layer'=>[layer:1/0]}",
            "META('kfactory:cross_section:strip')={'layer_enclosure'=>'e','width'=>#740}",
        ]);
        let value = crate::meta::parse_value(
            "{'name'=>'p','cross_section'=>'strip','port_type'=>'optical',\
             'dcplx_trans'=>[dcplxtrans:m38.125 *1 4,-0.25],\
             'info'=>{'gdsf:angle'=>##13.25,'gdsf:mirror'=>false,\
             'gdsf:domain'=>'electrical','gdsf:origin'=>'note','gdsf:info'=>'user'}}",
        )
        .unwrap();
        let port = port_from_meta_in(&value, &profiles).unwrap();
        assert_eq!((port.angle, port.mirror), (76.25, true));
        assert_eq!(port.domain, PortDomain::Optical);
        assert_eq!(port.info["gdsf:info"], "user".into());
        assert_eq!(
            port.info["gdsf:angle"],
            crate::info::InfoValue::Float(13.25)
        );
        assert_eq!(port.info["gdsf:mirror"], false.into());
        assert_eq!(port.info["gdsf:domain"], "electrical".into());
        assert!(!has_origin(&value));
        assert_eq!(port_from_meta(&port_to_meta(&port)), Some(port));
    }

    #[test]
    fn a_domain_is_written_only_when_the_type_does_not_communicate_it() {
        let mut port = builtin_port();
        port.set_port_type("vertical_te");
        let text = crate::meta::serialize_value(&port_to_meta(&port));
        assert!(!text.contains("gdsf:domain"));
        assert_eq!(text.matches("'port_type'").count(), 1);
        port.set_port_type("test");
        let encoded = port_to_meta(&port);
        assert!(crate::meta::serialize_value(&encoded).contains("'gdsf:domain'=>'optical'"));
        assert_eq!(port_from_meta(&encoded), Some(port));
    }

    #[test]
    fn editing_a_custom_type_keeps_the_independent_domain() {
        let value = crate::meta::parse_value(
            "{'name'=>'p','trans'=>[trans:r0 0,0],'port_type'=>'monitor',\
             'info'=>{'gdsf:xs'=>'1:AQECAPMD9AMBAJBOAA','gdsf:domain'=>'optical',\
             'port_type'=>'test'}}",
        )
        .unwrap();
        let port = port_from_meta(&value).unwrap();
        assert_eq!(port.domain, PortDomain::Optical);
        assert_eq!(port.port_type(), "monitor");
        assert_eq!(port.info[PORT_TYPE_INFO_KEY], "monitor".into());
    }

    #[test]
    fn escaped_user_fields_cannot_overwrite_sibling_metadata() {
        let entry = |extra: &str| {
            crate::meta::parse_value(&format!(
                "{{'name'=>'p','trans'=>[trans:r0 0,0],'info'=>{{\
                 'gdsf:xs'=>'1:AQECAPMD9AMBAJBOAA','label'=>'original',{extra}\
                 'gdsf:info'=>{{'label'=>'other','gdsf:note'=>'saved',\
                 'gdsf:unsupported'=>[trans:r0 0,0]}}}}}}"
            ))
            .unwrap()
        };
        let port = port_from_meta(&entry("")).unwrap();
        assert_eq!(port.info["label"], "original".into());
        assert_eq!(port.info["gdsf:note"], "saved".into());
        assert!(!port.info.contains_key("gdsf:unsupported"));
        assert!(port_from_meta(&entry("'gdsf:note'=>'ambiguous',")).is_none());
    }

    #[test]
    fn transforms_wrap_headings_outside_the_integer_and_half_angle_ranges() {
        let mut port = builtin_port();
        port.mirror = true;
        for angle in [90.0 * 2_f64.powi(60), f64::from_bits(1)] {
            port.angle = normalize_port_angle(angle);
            let meta = port_to_meta(&port);
            let read = crate::meta::parse_value(&crate::meta::serialize_value(&meta)).unwrap();
            assert_eq!(port_from_meta(&read).unwrap(), port);
        }
    }

    #[test]
    fn a_rounded_reference_needs_an_independent_profile_and_unambiguous_units() {
        let profiles = foreign_profiles(&[
            "META('kfactory:layer_enclosure:e')={'main_layer'=>[layer:1/0]}",
            "META('kfactory:cross_section:rect')={'layer_enclosure'=>'e','width'=>#740}",
            "META('kfactory:cross_section:gdsf_L1_D0_W740')={'layer_enclosure'=>'e','width'=>#740}",
        ]);
        let entry = |name: &str, transform: &str| {
            crate::meta::parse_value(&format!(
                "{{'name'=>'p','cross_section'=>'{name}',{transform},'info'=>{{\
                 'gdsf:reference'=>{{'definition'=>'gdsf.builtin.rect','params'=>{{}}}},\
                 'gdsf:angle'=>##90.25,'gdsf:mirror'=>true}}}}"
            ))
            .unwrap()
        };
        let old = entry("rect", "'trans'=>[trans:r90 4000,-250]");
        assert!(port_from_meta(&old).is_none());
        let p = port_from_meta_in(&old, &profiles).unwrap();
        assert_eq!((p.angle, p.mirror, p.position), (90.25, true, [4000, -250]));
        let ambiguous = entry("rect", "'dcplx_trans'=>[dcplxtrans:r76 *1 4000,-250]");
        assert!(port_from_meta_in(&ambiguous, &profiles).is_none());
        let declared = entry(
            "gdsf_L1_D0_W740",
            "'dcplx_trans'=>[dcplxtrans:m38.125 *1 4,-0.25]",
        );
        let p = port_from_meta_in(&declared, &profiles).unwrap();
        assert_eq!((p.angle, p.mirror, p.position), (76.25, true, [4000, -250]));
    }

    #[test]
    fn a_port_has_one_usable_transform() {
        let MetaValue::Map(mut entry) = port_to_meta(&builtin_port()) else {
            panic!()
        };
        entry.insert("dcplx_trans".into(), MetaValue::Nil);
        assert_eq!(
            port_from_meta(&MetaValue::Map(entry.clone())),
            Some(builtin_port())
        );
        entry.insert(
            "dcplx_trans".into(),
            crate::meta::parse_value("[dcplxtrans:r17 *1 12,5]").unwrap(),
        );
        assert!(port_from_meta(&MetaValue::Map(entry.clone())).is_none());
        entry.remove("dcplx_trans");
        entry.insert("trans".into(), MetaValue::Text("not a transform".into()));
        assert!(port_from_meta(&MetaValue::Map(entry.clone())).is_none());
        entry.remove("trans");
        assert!(port_from_meta(&MetaValue::Map(entry)).is_none());
    }

    #[test]
    fn a_domain_and_a_legacy_type_round_trip() {
        let mut port = builtin_port();
        port.domain = PortDomain::Electrical;
        let read = port_from_meta(&port_to_meta(&port)).expect("a port");
        assert_eq!(read, port);
        port.set_port_type("vertical_te");
        assert_eq!(port.domain, PortDomain::Optical);
        let read = port_from_meta(&port_to_meta(&port)).expect("a port");
        assert_eq!(read, port);
        assert_eq!(read.port_type(), "vertical_te");
    }

    #[test]
    fn foreign_port_info_keeps_supported_entries() {
        let value = crate::meta::parse_value(
            "{'name'=>'a','trans'=>[trans:r0 0,0],'info'=>{'gdsf:xs'=>'1:AQECAPMD9AMBAJBOAA','mode'=>'TM','origin'=>[trans:r0 15,20]}}",
        )
        .unwrap();
        let port = port_from_meta(&value).unwrap();
        assert_eq!(port.info["mode"], "TM".into());
        assert!(!port.info.contains_key("origin"));
    }

    #[test]
    fn an_unspecified_port_writes_no_type() {
        let MetaValue::Map(entry) = port_to_meta(&builtin_port()) else {
            panic!("a map");
        };
        assert!(!entry.contains_key("port_type"));
    }

    #[test]
    fn a_non_orthogonal_port_is_a_dcplx_trans() {
        let mut port = builtin_port();
        port.angle = 300.0;
        port.position = [30000, -51961];
        let MetaValue::Map(entry) = port_to_meta(&port) else {
            panic!("a map");
        };
        assert!(matches!(
            entry.get("dcplx_trans"),
            Some(MetaValue::DcplxTransform { angle: 300.0, .. })
        ));
        assert!(!entry.contains_key("trans"), "not an integer Trans");
        let read = port_from_meta(&MetaValue::Map(entry)).expect("a port");
        assert_eq!(read.angle, 300.0);
        assert_eq!(read.position, [30000, -51961]);
    }
}
