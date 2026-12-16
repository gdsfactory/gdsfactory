//! Port metadata. XS1 is self-contained. The public rectangle declaration is
//! only a projection for readers that do not understand the native stack.

use std::collections::{BTreeMap, HashMap};

use crate::meta::MetaValue;
use crate::model::{Port, Units};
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
const MIRROR_KEY: &str = "gdsf:mirror";
const USER_KEY: &str = "gdsf:info";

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
    for (key, value) in &port.info {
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
    info.insert(
        DOMAIN_KEY.to_owned(),
        MetaValue::Text(port.domain.name().to_owned()),
    );
    if port.mirror {
        info.insert(MIRROR_KEY.to_owned(), MetaValue::Bool(true));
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
    info.insert(ANGLE_KEY.to_owned(), MetaValue::Float(port.angle));
    // A plain Trans uses integer database units; DCplxTrans carries
    // microns. Rounding the angle before choosing the variant would
    // misclassify e.g. 90.25 degrees as a quarter turn.
    // KLayout names a reflection by its axis. Reflecting across an
    // axis at θ maps the positive x direction to a heading of 2θ.
    let angle = if port.mirror {
        port.angle / 2.0
    } else {
        port.angle
    };
    let (trans_key, trans) = if port.angle % 90.0 == 0.0 {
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
    let port_type = port.port_type();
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

/// The port an entry names, with no layout-level profiles to resolve a
/// foreign `cross_section` against. `None` when the entry has no name.
#[must_use]
pub fn port_from_meta(value: &MetaValue) -> Option<Port> {
    port_from_meta_in(value, &ForeignProfiles::default())
}

/// The port an entry names. A foreign entry's `cross_section` resolves
/// through `profiles` to a built-in layer + width profile. `None` when the
/// entry has no name.
#[must_use]
pub fn port_from_meta_in(value: &MetaValue, profiles: &ForeignProfiles) -> Option<Port> {
    port_from_meta_with_units(value, profiles, Units::default())
}

pub(crate) fn has_origin(value: &MetaValue) -> bool {
    matches!(value,MetaValue::Map(entry) if matches!(entry.get("info"),Some(MetaValue::Map(info)) if info.contains_key(ORIGIN)))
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
    let mut angle = 0.0;
    let mut position = [0, 0];
    let mut mirror = false;
    if let Some(MetaValue::Transform {
        mirror: reflected,
        angle: turn,
        x,
        y,
    }) = entry.get("trans")
    {
        mirror = *reflected;
        angle = *turn as f64;
        position = [i32::try_from(*x).ok()?, i32::try_from(*y).ok()?];
    } else if let Some(MetaValue::DcplxTransform {
        mirror: reflected,
        angle: turn,
        x,
        y,
        ..
    }) = entry.get("dcplx_trans")
    {
        mirror = *reflected;
        angle = *turn;
        position = [units.um_to_dbu(*x).ok()?, units.um_to_dbu(*y).ok()?];
    }

    if mirror {
        angle *= 2.0;
    }

    let mut exact = None;
    let mut native = None;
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
        }
        if let Some(MetaValue::Float(value)) = info.get(ANGLE_KEY) {
            angle = *value
        }
    }
    if !angle.is_finite() {
        return None;
    }
    let cross_section = native.or_else(|| match entry.get("cross_section") {
        Some(MetaValue::Text(name)) => profiles.profile(name),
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
    if let Some(MetaValue::Map(info)) = entry.get("info") {
        if let Some(MetaValue::Text(domain)) = info.get(DOMAIN_KEY) {
            if let Some(domain) = PortDomain::parse(domain) {
                port.domain = domain;
            }
        }
        if let Some(MetaValue::Bool(value)) = info.get(MIRROR_KEY) {
            port.mirror = *value;
        }
        let mut copy_fields = |fields: &BTreeMap<String, MetaValue>, reserved: bool| {
            for (key, value) in fields {
                if key.starts_with("gdsf:") != reserved {
                    continue;
                }
                if let Some(value) = value.to_info() {
                    port.info.insert(key.clone(), value);
                }
            }
        };
        copy_fields(info, false);
        if let Some(MetaValue::Map(reserved)) = info.get(USER_KEY) {
            copy_fields(reserved, true);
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
            "{'name'=>'a','info'=>{'gdsf:xs'=>'1:AQECAPMD9AMBAJBOAA','mode'=>'TM','origin'=>[trans:r0 15,20]}}",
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
