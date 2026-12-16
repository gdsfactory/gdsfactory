//! Encoding a port in KLayout's `$$$CONTEXT_INFO$$$` metadata.
//!
//! GDSII has no notion of a port, and gdsfactory carries ports as
//! `kfactory:ports:<n>` entries in the context structure — one per port, a map
//! with the port's `name`, its `trans` (position and rotation) and its
//! `cross_section`. gdsfactory10 writes the same keys, so a gdsfactory reader sees its
//! ports. The `cross_section` text is the leaf a PDK registry looks up
//! (`demo.xsections.strip` is written `strip`); the full reference stays under
//! the entry's `info` as `gdsf:reference`, so a gdsfactory10 port round-trips exactly,
//! and the exact angle is `gdsf:angle`. A port with a domain or a stored
//! legacy type writes gdsfactory's `port_type` (its [`Port::port_type`]), and
//! foreign entries use [`Port::set_port_type`]. Native entries carry the
//! physical domain separately, since a legacy type need not imply it.
//!
//! A port read from a foreign file carries no `gdsf:reference`. gdsfactory
//! names its profile instead: the entry's `cross_section` is the key of a
//! layout-level `kfactory:cross_section:<name>` entry (its `width` in database
//! units and its `layer_enclosure`), whose `kfactory:layer_enclosure:<name>`
//! entry names the `main_layer`. Such a port names the built-in profile of
//! that layer and width ([`ForeignProfiles`]); one
//! whose entries are missing names the built-in profile on the default layer.
//!

use std::collections::{BTreeMap, HashMap};

use crate::definition::{ParamValue, Params, Reference};
use crate::meta::MetaValue;
use crate::model::Port;
use crate::symbol_placement::PortDomain;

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

const REFERENCE_KEY: &str = "gdsf:reference";
const ANGLE_KEY: &str = "gdsf:angle";
const DOMAIN_KEY: &str = "gdsf:domain";
const MIRROR_KEY: &str = "gdsf:mirror";
const USER_KEY: &str = "gdsf:info";

/// A port as its metadata entry ([`PORTS_PREFIX`]-suffixed key aside).
#[must_use]
pub fn port_to_meta(port: &Port) -> MetaValue {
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
    info.insert(
        REFERENCE_KEY.to_owned(),
        reference_to_meta(&port.cross_section),
    );
    info.insert(ANGLE_KEY.to_owned(), MetaValue::Float(port.angle));
    let angle = port.angle.round() as i64;
    // A non-orthogonal angle is a `dcplx_trans`, which KLayout reads as a
    // complex transform; a plain `trans` is an integer quarter turn.
    let (trans_key, trans) = if angle % 90 == 0 {
        (
            "trans",
            MetaValue::Transform {
                angle,
                x: i64::from(port.position[0]),
                y: i64::from(port.position[1]),
            },
        )
    } else {
        (
            "dcplx_trans",
            MetaValue::DcplxTransform {
                angle,
                mag: 1.0,
                x: f64::from(port.position[0]),
                y: f64::from(port.position[1]),
            },
        )
    };
    let mut entry = BTreeMap::from([
        (
            "cross_section".to_owned(),
            MetaValue::Text(kfactory_cross_section_name(&port.cross_section.definition)),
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
    /// Layer enclosure name to its main layer and datatype.
    enclosures: HashMap<String, (i16, i16)>,
}

impl ForeignProfiles {
    /// Records a layout-level metadata entry. Returns whether `key` is a
    /// cross-section or layer-enclosure entry; one that names no width or no
    /// main layer is skipped.
    pub fn add(&mut self, key: &str, value: &MetaValue) -> bool {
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
    pub fn profile(&self, cross_section: &str) -> Option<Reference> {
        let (enclosure, width) = self.cross_sections.get(cross_section)?;
        let (layer, datatype) = self.enclosures.get(enclosure)?;
        Some(Reference::builtin(*layer, *datatype, *width))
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
    let MetaValue::Map(entry) = value else {
        return None;
    };
    let MetaValue::Text(name) = entry.get("name")? else {
        return None;
    };
    let mut angle = 0.0;
    let mut position = [0, 0];
    if let Some(MetaValue::Transform { angle: turn, x, y }) = entry.get("trans") {
        angle = *turn as f64;
        position = [i32::try_from(*x).ok()?, i32::try_from(*y).ok()?];
    } else if let Some(MetaValue::DcplxTransform {
        angle: turn, x, y, ..
    }) = entry.get("dcplx_trans")
    {
        angle = *turn as f64;
        position = [
            i32::try_from(x.round() as i64).ok()?,
            i32::try_from(y.round() as i64).ok()?,
        ];
    }

    // gdsfactory10's own entries restore the exact profile and angle; a foreign entry
    // names the built-in profile of the layer and width its `cross_section`
    // entry names, or the default layer when that entry is missing.
    let mut reference = None;
    if let Some(MetaValue::Map(info)) = entry.get("info") {
        reference = info.get(REFERENCE_KEY).and_then(reference_from_meta);
        if let Some(MetaValue::Float(exact)) = info.get(ANGLE_KEY) {
            angle = *exact;
        }
    }
    let cross_section = reference
        .or_else(|| match entry.get("cross_section") {
            Some(MetaValue::Text(name)) => profiles.profile(name),
            _ => None,
        })
        .unwrap_or_else(|| Reference::builtin(1, 0, 0));
    let mut port = Port {
        name: name.clone(),
        position,
        exact: None,
        angle,
        cross_section,
        domain: PortDomain::Unspecified,
        info: crate::info::Info::new(),
        mirror: false,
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
        port.mirror = matches!(info.get(MIRROR_KEY), Some(MetaValue::Bool(true)));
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

/// The name a PDK's cross-section registry is keyed by: the leaf of a
/// qualified factory (`demo.xsections.strip` → `strip`).
fn kfactory_cross_section_name(definition: &str) -> String {
    definition
        .rsplit_once('.')
        .map_or(definition, |(_, leaf)| leaf)
        .to_owned()
}

/// A reference as `{'definition'=>…,'params'=>{…}}`.
fn reference_to_meta(reference: &Reference) -> MetaValue {
    let params = reference
        .params
        .iter()
        .map(|(key, value)| (key.to_owned(), param_to_meta(value)))
        .collect();
    MetaValue::Map(BTreeMap::from([
        (
            "definition".to_owned(),
            MetaValue::Text(reference.definition.clone()),
        ),
        ("params".to_owned(), MetaValue::Map(params)),
    ]))
}

fn reference_from_meta(value: &MetaValue) -> Option<Reference> {
    let MetaValue::Map(map) = value else {
        return None;
    };
    let MetaValue::Text(definition) = map.get("definition")? else {
        return None;
    };
    let mut params = Params::new();
    if let Some(MetaValue::Map(entries)) = map.get("params") {
        for (key, value) in entries {
            params.set(key.clone(), param_from_meta(value)?);
        }
    }
    Some(Reference::new(definition.clone(), params))
}

fn param_to_meta(value: &ParamValue) -> MetaValue {
    match value {
        ParamValue::None => MetaValue::Nil,
        ParamValue::Int(value) => MetaValue::Int(*value),
        ParamValue::Float(value) => MetaValue::Float(*value),
        ParamValue::Str(value) => MetaValue::Text(value.clone()),
        ParamValue::Bool(value) => MetaValue::Bool(*value),
        ParamValue::CrossSection(reference) => tagged_reference(reference, "cross_section"),
        ParamValue::Cell(reference) => tagged_reference(reference, "cell"),
        ParamValue::Sequence(items) => MetaValue::List(items.iter().map(param_to_meta).collect()),
        ParamValue::Map(map) => MetaValue::Map(
            map.iter()
                .map(|(key, value)| (key.clone(), param_to_meta(value)))
                .collect(),
        ),
    }
}

/// A reference with its parameter kind, so a `Cell` parameter round-trips as
/// one rather than coming back a `CrossSection` (both serialize to the same
/// `{definition, params}` map otherwise).
fn tagged_reference(reference: &Reference, kind: &str) -> MetaValue {
    let MetaValue::Map(mut map) = reference_to_meta(reference) else {
        unreachable!("a reference serializes to a map")
    };
    map.insert("kind".to_owned(), MetaValue::Text(kind.to_owned()));
    MetaValue::Map(map)
}

fn param_from_meta(value: &MetaValue) -> Option<ParamValue> {
    Some(match value {
        MetaValue::Nil => ParamValue::None,
        MetaValue::Int(value) | MetaValue::Index(value) => ParamValue::Int(*value),
        MetaValue::Float(value) => ParamValue::Float(*value),
        MetaValue::Text(value) => ParamValue::Str(value.clone()),
        MetaValue::Bool(value) => ParamValue::Bool(*value),
        MetaValue::List(items) => {
            ParamValue::Sequence(items.iter().map(param_from_meta).collect::<Option<_>>()?)
        }
        // A reference is kind-tagged; an untagged map is a mapping parameter.
        MetaValue::Map(map) => match map.get("kind") {
            Some(MetaValue::Text(kind)) if kind == "cell" => {
                ParamValue::Cell(reference_from_meta(value)?)
            }
            Some(MetaValue::Text(_)) => ParamValue::CrossSection(reference_from_meta(value)?),
            _ => ParamValue::Map(
                map.iter()
                    .map(|(key, item)| Some((key.clone(), param_from_meta(item)?)))
                    .collect::<Option<_>>()?,
            ),
        },
        MetaValue::Transform { .. }
        | MetaValue::DcplxTransform { .. }
        | MetaValue::Layer { .. }
        | MetaValue::Raw(_) => return None,
    })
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
            cross_section: Reference::builtin(1, 5, 500),
            domain: PortDomain::Unspecified,
            info: crate::info::Info::new(),
            mirror: false,
        }
    }

    #[test]
    fn a_qualified_cross_section_is_written_as_its_leaf() {
        let mut port = builtin_port();
        port.cross_section = Reference::new("demo.xsections.strip", Params::new());
        let MetaValue::Map(entry) = port_to_meta(&port) else {
            panic!("a map");
        };
        assert_eq!(
            entry.get("cross_section"),
            Some(&MetaValue::Text("strip".to_owned()))
        );
        let read = port_from_meta(&MetaValue::Map(entry)).expect("a port");
        assert_eq!(read.cross_section.definition, "demo.xsections.strip");
    }

    #[test]
    fn a_port_round_trips() {
        let port = builtin_port();
        let meta = port_to_meta(&port);
        let read = port_from_meta(&meta).expect("a port");
        assert_eq!(read, port);
    }

    #[test]
    fn a_reference_with_nested_params_round_trips() {
        let mut params = Params::new();
        params.set("layer", ParamValue::Int(1));
        params.set("width", ParamValue::Float(0.5));
        params.set("name", ParamValue::Str("strip".to_owned()));
        params.set("on", ParamValue::Bool(true));
        params.set("shape", ParamValue::Sequence(vec![ParamValue::Int(1)]));
        params.set(
            "nested",
            ParamValue::CrossSection(Reference::builtin(2, 0, 100)),
        );
        let reference = Reference::new("demo.strip", params);
        let meta = reference_to_meta(&reference);
        assert_eq!(reference_from_meta(&meta), Some(reference));
    }

    #[test]
    fn a_cell_parameter_round_trips_as_a_cell() {
        let cell = ParamValue::Cell(Reference::builtin(2, 0, 100));
        let cross = ParamValue::CrossSection(Reference::builtin(3, 0, 200));
        assert_eq!(param_from_meta(&param_to_meta(&cell)), Some(cell));
        assert_eq!(param_from_meta(&param_to_meta(&cross)), Some(cross));
    }

    #[test]
    fn a_foreign_entry_without_gdsf_extras_still_reads() {
        let value = crate::meta::parse_value(
            "{'cross_section'=>'strip','info'=>{'cross_section'=>'strip'},\
             'name'=>'o2','port_type'=>'optical','trans'=>[trans:r0 5000,0]}",
        )
        .unwrap();
        let port = port_from_meta(&value).expect("a foreign port");
        assert_eq!(port.name, "o2");
        assert_eq!(port.position, [5000, 0]);
        assert_eq!(port.angle, 0.0);
        assert!(port.cross_section.is_builtin());
        assert_eq!(port.domain, PortDomain::Optical);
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
        assert_eq!(port.cross_section, Reference::builtin(2, 0, 500));
        assert_eq!(port.domain, PortDomain::Optical);
        let unnamed = port_from_meta_in(&entry("ab83b89f_2000"), &profiles).expect("a port");
        assert_eq!(unnamed.cross_section, Reference::builtin(77, 3, 2000));
        // A cross-section with no entry falls back to the default layer.
        let missing = port_from_meta_in(&entry("unknown_500"), &profiles).expect("a port");
        assert_eq!(missing.cross_section, Reference::builtin(1, 0, 0));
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
            "{'name'=>'a','info'=>{'mode'=>'TM','origin'=>[trans:r0 15,20]}}",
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
            Some(MetaValue::DcplxTransform { angle: 300, .. })
        ));
        assert!(!entry.contains_key("trans"), "not an integer Trans");
        let read = port_from_meta(&MetaValue::Map(entry)).expect("a port");
        assert_eq!(read.angle, 300.0);
        assert_eq!(read.position, [30000, -51961]);
    }
}
