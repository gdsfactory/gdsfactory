//! Physical terminals must remain usable after the factory and its cache disappear.
//! The selection label and optional historical producer belong to the binding,
//! not the numeric value shared by otherwise unrelated terminals.
use crate::{Band, CellKey, CrossSection, ParamValue, PortDomain, Reference};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const MAX_BANDS: usize = 1024;
const MAX_BYTES: usize = 32768;

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ProfileOrigin(String);

impl ProfileOrigin {
    pub fn new(name: &str, id: CellKey) -> Option<Self> {
        (id.0 != 0)
            .then(|| Self::try_from(crate::cell_name(name, id)).ok())
            .flatten()
    }
    pub fn token(&self) -> &str {
        &self.0
    }
    pub fn parts(&self) -> (&str, CellKey) {
        crate::parse_cell_name(&self.0).expect("validated origin")
    }
}
impl From<ProfileOrigin> for String {
    fn from(origin: ProfileOrigin) -> Self {
        origin.0
    }
}
impl TryFrom<String> for ProfileOrigin {
    type Error = &'static str;
    fn try_from(value: String) -> Result<Self, Self::Error> {
        if value.len() <= 1024
            && crate::parse_cell_name(&value).is_some_and(|(name, id)| {
                id.0 != 0
                    && name.split('.').all(|part| {
                        !part.is_empty() && part.chars().all(|c| c.is_alphanumeric() || c == '_')
                    })
                    && crate::cell_name(name, id) == value
            })
        {
            Ok(Self(value))
        } else {
            Err("invalid profile origin")
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Binding")]
pub struct Profile {
    value: Arc<CrossSection>,
    label: String,
    origin: Option<ProfileOrigin>,
}

#[derive(Deserialize)]
struct Binding {
    value: CrossSection,
    label: String,
    origin: Option<ProfileOrigin>,
}

impl TryFrom<Binding> for Profile {
    type Error = &'static str;
    fn try_from(binding: Binding) -> Result<Self, Self::Error> {
        Self::new(binding.value, binding.label, binding.origin)
    }
}

impl Profile {
    pub fn new(
        mut value: CrossSection,
        label: String,
        origin: Option<ProfileOrigin>,
    ) -> Result<Self, &'static str> {
        let n = value.bands.len();
        if !(1..=MAX_BANDS).contains(&n)
            || value
                .bands
                .iter()
                .any(|b| b.min == i32::MIN || b.max < b.min || b.max.checked_sub(b.min).is_none())
        {
            return Err("invalid physical band count or span");
        }
        if value.core_bands.is_empty()
            || value.core_bands.iter().any(|&i| i >= n)
            || value.core_bands.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid physical core indices");
        }
        value.simplify.sort_unstable();
        if value.radius_min < 0
            || value.simplify.iter().any(|&(i, t)| i >= n || t < 0)
            || value.simplify.windows(2).any(|p| p[0].0 == p[1].0)
        {
            return Err("invalid radius or band simplification");
        }
        value.name.clear();
        Ok(Self {
            value: Arc::new(value),
            label,
            origin,
        })
    }

    pub fn rectangle(layer: i16, datatype: i16, width: i32) -> Self {
        let lo = -(width / 2);
        let value = CrossSection::new("rect", vec![Band::new(layer, datatype, lo, lo + width)]);
        Self::new(value, "rect".into(), None).expect("valid rectangle")
    }

    pub fn value(&self) -> &CrossSection {
        &self.value
    }
    pub fn primary(&self) -> Band {
        self.value.bands[self.value.core_bands[0]]
    }
    pub fn label(&self) -> &str {
        &self.label
    }
    pub fn origin(&self) -> Option<&ProfileOrigin> {
        self.origin.as_ref()
    }
    pub fn bind(&self, label: String, origin: Option<ProfileOrigin>) -> Self {
        Self {
            value: self.value.clone(),
            label,
            origin,
        }
    }
    pub fn summary(&self) -> String {
        if self.label.is_empty() || self.label == "rect" {
            self.descriptor().summary()
        } else {
            self.label.clone()
        }
    }
    /// Inline parameter transport. No executable factory reference inside.
    pub fn descriptor(&self) -> Reference {
        let mut xs = (*self.value).clone();
        xs.name = self.label.clone();
        let mut r = Reference::from_profile(&xs);
        if let Some(origin) = self.origin() {
            r.params
                .set("origin", ParamValue::Str(origin.token().to_owned()));
        }
        r
    }

    /// XS1: fixed field order, unsigned lengths, ZigZag signed band fields.
    /// Keep identifiers outside the payload so equal values share table entries.
    pub fn encode(&self) -> Vec<u8> {
        let v = &self.value;
        let tag: u8 = match v.domain {
            PortDomain::Unspecified => 0,
            PortDomain::Optical => 1,
            PortDomain::Electrical => 2,
        };
        let radius = v.radius_min as u64;
        let simplify: Vec<_> = v
            .simplify
            .iter()
            .map(|&(i, t)| (i as u32, t as u64))
            .collect();
        postcard::to_allocvec(&(tag, &v.bands, &v.core_bands, radius, simplify))
            .expect("profile encodes")
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        // Decode counts before allocating; never deserialize an untrusted Vec length.
        fn take<'a, T: Deserialize<'a>>(input: &mut &'a [u8]) -> Result<T, &'static str> {
            let (v, rest) = postcard::take_from_bytes(input).map_err(|_| "malformed XS1 field")?;
            *input = rest;
            Ok(v)
        }
        fn count(input: &mut &[u8], limit: usize) -> Result<usize, &'static str> {
            let n = take::<u32>(input)? as usize;
            if n > limit || n > input.len() {
                return Err("invalid XS1 count");
            }
            Ok(n)
        }
        if bytes.len() > MAX_BYTES {
            return Err("oversized XS1 value");
        }
        let mut input = bytes;
        let domain = match take::<u8>(&mut input)? {
            0 => PortDomain::Unspecified,
            1 => PortDomain::Optical,
            2 => PortDomain::Electrical,
            _ => return Err("invalid XS1 domain"),
        };
        let n = count(&mut input, MAX_BANDS)?;
        let bands = (0..n)
            .map(|_| take(&mut input))
            .collect::<Result<Vec<Band>, _>>()?;
        let core_bands = (0..count(&mut input, n)?)
            .map(|_| take::<u32>(&mut input).map(|i| i as usize))
            .collect::<Result<_, _>>()?;
        let radius_min = take::<u64>(&mut input)? as i64;
        let simplify = (0..count(&mut input, n)?)
            .map(|_| take::<(u32, u64)>(&mut input).map(|(i, t)| (i as usize, t as i64)))
            .collect::<Result<_, _>>()?;
        let profile = Self::new(
            CrossSection {
                name: String::new(),
                bands,
                domain,
                core_bands,
                radius_min,
                simplify,
            },
            String::new(),
            None,
        )?;
        if !input.is_empty() || profile.encode() != bytes {
            return Err("noncanonical XS1 value");
        }
        Ok(profile)
    }
    pub fn wire(&self) -> String {
        format!("1:{}", URL_SAFE_NO_PAD.encode(self.encode()))
    }
    pub fn from_wire(wire: &str) -> Result<Self, &'static str> {
        let text = wire
            .strip_prefix("1:")
            .ok_or("unsupported profile version")?;
        if text.len() > MAX_BYTES * 4 / 3 + 2 {
            return Err("oversized XS1 text");
        }
        Self::decode(
            &URL_SAFE_NO_PAD
                .decode(text)
                .map_err(|_| "invalid profile base64")?,
        )
    }
}

/// An explicit authoring choice. Only a factory creates a live dependency.
/// Literals carry their grid even when nested inside arbitrary settings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CrossSectionSpec {
    Factory(Reference),
    Literal { dbu_m: f64, profile: Profile },
}

impl CrossSectionSpec {
    pub fn reference(&self) -> Reference {
        match self {
            Self::Factory(r) => r.clone(),
            Self::Literal { dbu_m, profile } => {
                let mut r = profile.descriptor();
                r.params.set("dbu_m", ParamValue::Float(*dbu_m));
                r
            }
        }
    }

    pub fn from_reference(r: &Reference) -> Self {
        if let Some(ParamValue::Float(dbu_m)) = r.params.get("dbu_m") {
            if let Some(xs) = crate::builtin_profile(r) {
                let origin = match r.params.get("origin") {
                    Some(ParamValue::Str(s)) => ProfileOrigin::try_from(s.clone()).ok(),
                    _ => None,
                };
                let name = xs.name.clone();
                if let Ok(profile) = Profile::new(xs, name, origin) {
                    return Self::Literal {
                        dbu_m: *dbu_m,
                        profile,
                    };
                }
            }
        }
        Self::Factory(r.clone())
    }
}

/// Terminal attributes are independent of how the aperture is obtained.
/// None means inherit, not an explicit unspecified domain or false mirror.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerminalAttributes {
    pub domain: Option<PortDomain>,
    pub mirror: Option<bool>,
    pub info: crate::Info,
}
impl TerminalAttributes {
    pub fn of(port: &crate::Port) -> Self {
        Self {
            domain: Some(port.domain),
            mirror: Some(port.mirror),
            info: port.info.clone(),
        }
    }
    pub fn apply(&self, port: &mut crate::Port) {
        if let Some(domain) = self.domain {
            port.set_domain(domain);
        }
        if let Some(mirror) = self.mirror {
            port.mirror = mirror;
        }
        port.info.extend(self.info.clone());
    }
}

/// Draft interfaces may have no physical source yet. Never encode this as a
/// rectangle of width zero: a real taper can have exactly that aperture.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PortBinding {
    Inherit,
    Explicit(CrossSectionSpec),
    /// A port explicitly exposed by an adapter, not an arbitrary member
    /// of its electrical net. The source must belong to the same net.
    InheritFrom {
        instance: String,
        port: String,
    },
}
impl PortBinding {
    pub fn accepts_source(&self, instance: &str, port: &str) -> bool {
        match self {
            Self::InheritFrom {
                instance: i,
                port: p,
            } => i == instance && p == port,
            _ => true,
        }
    }
    pub fn of(port: &crate::Port) -> Self {
        Self::on_grid(port, crate::Units::default())
    }
    pub fn on_grid(port: &crate::Port, units: crate::Units) -> Self {
        Self::Explicit(CrossSectionSpec::Literal {
            dbu_m: units.db_in_meters,
            profile: port.cross_section.clone(),
        })
    }
    pub fn literal(profile: Profile) -> Self {
        Self::Explicit(CrossSectionSpec::Literal {
            dbu_m: crate::Units::default().db_in_meters,
            profile,
        })
    }
    pub fn rectangle(layer: i16, datatype: i16, width: i32) -> Self {
        Self::literal(Profile::rectangle(layer, datatype, width))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cross_platform_vectors() {
        for (wire, primary, width) in [
            ("1:AQIEAtAPoB8OALsFvAUBAcA-AA", 1, 700),
            ("1:AQIEAtAPoB8OAK8JsAkBAcA-AA", 1, 1200),
            ("1:AgFiAPMD9gMBAAAA", 0, 501),
            (
                "1:AQUCAPMD9AMEAM8P0A8GAL8-wD4IAJ-cAaCcAQoAv7gCwLgCAQCQTgEEBQ",
                0,
                500,
            ),
        ] {
            let p = Profile::from_wire(wire).unwrap();
            assert_eq!(p.value().core_bands, [primary]);
            assert_eq!(p.primary().width(), width);
            assert_eq!(p.wire(), wire);
        }
    }

    #[test]
    fn bounded_decode() {
        for bytes in [
            &[0, 0xff, 0xff, 0xff, 0xff, 15][..],
            &[3, 1, 0, 0, 1, 2, 1, 0, 0, 0],
            &[0, 0x81, 0, 0, 0, 1, 2, 1, 0, 0, 0],
            &[0, 1, 0, 0, 1, 2, 1, 1, 0, 0],
            &[0, 1, 0, 0, 1, 2, 2, 0, 0, 0, 0],
        ] {
            assert!(Profile::decode(bytes).is_err());
        }
        let mut seed = 7u64;
        for n in 0..512 {
            let bytes = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed >> 56) as u8
                })
                .collect::<Vec<_>>();
            if let Ok(xs) = Profile::decode(&bytes) {
                assert_eq!(xs.encode(), bytes);
            }
        }
    }

    #[test]
    fn xs1_golden_and_rejections() {
        let mut xs = CrossSection::new("strip", vec![Band::new(1, 0, -250, 250)]);
        xs.radius_min = 10000;
        xs.domain = PortDomain::Optical;
        let p = Profile::new(xs, String::new(), None).unwrap();
        assert_eq!(p.wire(), "1:AQECAPMD9AMBAJBOAA");
        assert_eq!(Profile::from_wire(&p.wire()).unwrap(), p);
        let mut b = p.encode();
        for end in 0..b.len() {
            assert!(Profile::decode(&b[..end]).is_err())
        }
        b.push(0);
        assert!(Profile::decode(&b).is_err());
        for text in ["2:AA", "1:_____w", "1:AQECAPMD9AMBAJBOAA=="] {
            assert!(Profile::from_wire(text).is_err())
        }
        assert_eq!(Profile::rectangle(49, 0, 501).primary().max, 251);
    }
}
