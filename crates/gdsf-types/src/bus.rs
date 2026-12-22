//! Buses and explicit bus taps for schematics and circuit files.
//!
//! A **bus** is an index range on a name (`base[A:B]`): on an interface port,
//! a terminal's port or interface name, or a net name. Wires run in the
//! declared order — `d[15:0]` is MSB first (`d[15]` … `d[0]`) and `d[0:15]` is
//! LSB first (`d[0]` … `d[15]`). A single index (`d[3]`) is a scalar wire.
//!
//! A **tap** is an explicit [`Terminal::Tap`] naming the bus net and the
//! [`BusSlice`] of indices it takes (`7:4` or `3`), rather than an implicit
//! name collision. Connectivity stays explicit in `ModuleNet.terminals`, while
//! [`bus_nets`] and [`Module::bus_blast`](crate::Module::bus_blast) expand the
//! module once into per-wire scalar nets for layout, netlisting and simulation.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::schematic::{ModuleNet, Terminal};

/// A bus: a name with an index range, `base[A:B]`.
///
/// Its wires are `base[i]` in the declared order — `d[15:0]` is MSB first and
/// `d[0:15]` is LSB first. A single index (`d[3]`) is a scalar name, not a
/// `BusRange`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BusRange {
    /// The name the wires share (`d` in `d[15:0]`).
    pub base: String,
    /// The first index written.
    pub first: u32,
    /// The last index written.
    pub last: u32,
}

impl BusRange {
    /// Parses `base[A:B]`, or returns `None` for a scalar or malformed name.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        let (base, range) = name.strip_suffix(']')?.split_once('[')?;
        if base.is_empty() || base.contains('[') || base.contains(']') {
            return None;
        }
        let (first, last) = range.split_once(':')?;
        Some(Self {
            base: base.to_owned(),
            first: parse_index(first)?,
            last: parse_index(last)?,
        })
    }

    /// Number of wires in the bus (`|first - last| + 1`).
    #[must_use]
    pub fn width(&self) -> usize {
        self.first.abs_diff(self.last) as usize + 1
    }

    /// Lowest index covered by the bus.
    #[must_use]
    pub fn low(&self) -> u32 {
        self.first.min(self.last)
    }

    /// Highest index covered by the bus.
    #[must_use]
    pub fn high(&self) -> u32 {
        self.first.max(self.last)
    }

    /// Whether the bus runs from high index to low index (`first >= last`).
    #[must_use]
    pub fn is_msb_first(&self) -> bool {
        self.first >= self.last
    }

    /// Whether `index` lies within this bus's inclusive index range.
    #[must_use]
    pub fn contains_index(&self, index: u32) -> bool {
        index >= self.low() && index <= self.high()
    }

    /// The positional offset (`0..self.width()`) of `index` in declared order.
    #[must_use]
    pub fn position_of(&self, index: u32) -> Option<usize> {
        if !self.contains_index(index) {
            return None;
        }
        if self.first >= self.last {
            Some((self.first - index) as usize)
        } else {
            Some((index - self.first) as usize)
        }
    }

    /// The wire indices, in the declared order.
    pub fn indices(&self) -> impl Iterator<Item = u32> {
        range_indices(self.first, self.last)
    }

    /// The wire names (`base[i]`), in the declared order.
    pub fn wires(&self) -> impl Iterator<Item = String> + '_ {
        self.indices()
            .map(move |index| format!("{}[{index}]", self.base))
    }
}

impl fmt::Display for BusRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}[{}:{}]", self.base, self.first, self.last)
    }
}

/// An index slice on a bus: a range (`7:4`, `0:3`) or a single wire (`3`).
///
/// Serializes as its compact string spelling (`"7:4"` or `"3"`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BusSlice {
    /// The first index taken (inclusive).
    pub first: u32,
    /// The last index taken (inclusive).
    pub last: u32,
}

impl BusSlice {
    /// A single-wire slice (`index`).
    #[must_use]
    pub const fn single(index: u32) -> Self {
        Self {
            first: index,
            last: index,
        }
    }

    /// A range slice (`first:last`).
    #[must_use]
    pub const fn range(first: u32, last: u32) -> Self {
        Self { first, last }
    }

    /// Parses `"A:B"` or `"A"`.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        match text.split_once(':') {
            Some((first, last)) => Some(Self {
                first: parse_index(first)?,
                last: parse_index(last)?,
            }),
            None => {
                let index = parse_index(text)?;
                Some(Self::single(index))
            }
        }
    }

    /// Number of wires taken by this slice.
    #[must_use]
    pub fn width(&self) -> usize {
        self.first.abs_diff(self.last) as usize + 1
    }

    /// Lowest index taken.
    #[must_use]
    pub fn low(&self) -> u32 {
        self.first.min(self.last)
    }

    /// Highest index taken.
    #[must_use]
    pub fn high(&self) -> u32 {
        self.first.max(self.last)
    }

    /// The indices taken, in declared order.
    pub fn indices(&self) -> impl Iterator<Item = u32> {
        range_indices(self.first, self.last)
    }
}

impl fmt::Display for BusSlice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.first == self.last {
            write!(f, "{}", self.first)
        } else {
            write!(f, "{}:{}", self.first, self.last)
        }
    }
}

impl FromStr for BusSlice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("invalid bus slice {s:?} (expected `A:B` or `A`)"))
    }
}

impl Serialize for BusSlice {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for BusSlice {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

fn parse_index(text: &str) -> Option<u32> {
    (!text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
        .then(|| text.parse().ok())
        .flatten()
}

fn parse_single_indexed(name: &str) -> Option<(&str, u32)> {
    let (base, idx) = name.strip_suffix(']')?.split_once('[')?;
    if base.is_empty() || base.contains('[') || base.contains(']') {
        return None;
    }
    Some((base, parse_index(idx)?))
}

fn range_indices(first: u32, last: u32) -> impl Iterator<Item = u32> {
    let count = first.abs_diff(last) as usize + 1;
    let ascending = first <= last;
    (0..count).map(move |offset| {
        let offset = offset as u32;
        if ascending {
            first + offset
        } else {
            first - offset
        }
    })
}

/// Width of a port or net name in O(1): `|A-B|+1` for `base[A:B]`, else `1`.
#[must_use]
pub fn name_width(name: &str) -> usize {
    BusRange::parse(name).map_or(1, |bus| bus.width())
}

/// Width of a terminal, or `None` for width-polymorphic terminals (`Open`, `Ground`).
///
/// A port of an **iterated instance** (`inv[15:0].a`) is
/// `N · w` wide — its 1:1 fanout width; it also fits a `w`-wide net by
/// broadcast ([`iterated_port_widths`]).
#[must_use]
pub fn terminal_width(terminal: &Terminal) -> Option<usize> {
    match terminal {
        Terminal::Interface(name) => Some(name_width(name)),
        Terminal::Port { instance, port } => Some(name_width(instance) * name_width(port)),
        Terminal::Tap { slice, .. } => Some(slice.width()),
        Terminal::Open | Terminal::Ground | Terminal::Global(_) => None,
    }
}

/// Whether an instance name stands for several copies: `inv[15:0]` is an
/// **iterated instance** of 16 copies; `inv` and `inv[3]` are
/// scalar instances.
#[must_use]
pub fn is_iterated(instance: &str) -> bool {
    BusRange::parse(instance).is_some()
}

/// The copies an instance name stands for, in declared order: `inv[3:0]` →
/// `inv[3]`, `inv[2]`, `inv[1]`, `inv[0]`; a scalar name
/// stands for itself.
#[must_use]
pub fn instance_copies(instance: &str) -> Vec<String> {
    wires(instance)
}

/// For a port of an iterated instance, its `(fanout, broadcast)` widths:
/// `N · w` (copy `k` takes wires `k·w … k·w + w − 1`) and `w` (every copy joins
/// the same wires); `None` for any other terminal.
#[must_use]
pub fn iterated_port_widths(terminal: &Terminal) -> Option<(usize, usize)> {
    match terminal {
        Terminal::Port { instance, port } if is_iterated(instance) => {
            let per_copy = name_width(port);
            Some((name_width(instance) * per_copy, per_copy))
        }
        _ => None,
    }
}

/// Whether a pin is a **bus pin**: named with an index range
/// (`o[1:4]`) and grouping exactly that many member ports, its wires in
/// declared order.
#[must_use]
pub fn is_bus_pin(pin: &crate::definition::Pin) -> bool {
    BusRange::parse(&pin.name).is_some_and(|bus| bus.width() == pin.ports.len())
}

/// The member ports a name addresses through a bus pin: the
/// pin's whole range, a sub-range (in the name's own order) or a single wire
/// (`o[2]` of `o[1:4]` over `o1 … o4` is `o2`). `None` when no bus pin covers
/// every wire of `name`.
#[must_use]
pub fn bus_pin_members<'a>(pins: &'a [crate::definition::Pin], name: &str) -> Option<Vec<&'a str>> {
    let wanted = BusRange::parse(name).or_else(|| {
        let (base, index) = parse_single_indexed(name)?;
        Some(BusRange {
            base: base.to_owned(),
            first: index,
            last: index,
        })
    })?;
    pins.iter().find_map(|pin| {
        let bus = BusRange::parse(&pin.name)?;
        if bus.width() != pin.ports.len()
            || bus.base != wanted.base
            || wanted.low() < bus.low()
            || wanted.high() > bus.high()
        {
            return None;
        }
        wanted
            .indices()
            .map(|index| {
                bus.position_of(index)
                    .map(|position| pin.ports[position].as_str())
            })
            .collect::<Option<Vec<_>>>()
    })
}

/// Every wire a name stands for: a bus's wires in declared order, or the name itself.
#[must_use]
pub fn wires(name: &str) -> Vec<String> {
    BusRange::parse(name).map_or_else(|| vec![name.to_owned()], |bus| bus.wires().collect())
}

/// Wire names for a logical net of `width` wires: its `BusRange` wires if the
/// net is named as a bus, the net name itself if scalar (`width == 1`), or
/// `name[0]` … `name[width - 1]` for a plain-named bus net.
#[must_use]
pub fn net_wire_names(name: &str, width: usize) -> Vec<String> {
    match BusRange::parse(name) {
        Some(bus) => bus.wires().collect(),
        None if width == 1 => vec![name.to_owned()],
        None => (0..width).map(|wire| format!("{name}[{wire}]")).collect(),
    }
}

/// The `(low, high, msb_first)` index bounds of a net of `width` wires.
///
/// A bus-named net (`d[15:0]`) uses its declared indices; a plain-named net of
/// width `W` is indexed `0..=W-1` ascending.
#[must_use]
pub fn net_bus_bounds(name: &str, width: usize) -> (u32, u32, bool) {
    match BusRange::parse(name) {
        Some(bus) => (bus.low(), bus.high(), bus.is_msb_first()),
        None => (
            0,
            u32::try_from(width.saturating_sub(1)).unwrap_or(u32::MAX),
            false,
        ),
    }
}

/// The positional offset (`0..width`) of `index` within a net named `name`.
#[must_use]
pub fn net_index_position(name: &str, width: usize, index: u32) -> Option<usize> {
    match BusRange::parse(name) {
        Some(bus) => bus.position_of(index),
        None => {
            let pos = index as usize;
            (pos < width).then_some(pos)
        }
    }
}

/// The declared port a terminal's port name addresses: the exact port of that
/// name, or else the declared bus port whose wires contain every wire `name`
/// stands for (same wires in reversed order, a sub-range, or a single wire).
pub fn addressed_port<'a>(
    declared: impl IntoIterator<Item = &'a str>,
    name: &str,
) -> Option<&'a str> {
    let wanted_range = BusRange::parse(name);
    let wanted_single = if wanted_range.is_none() {
        parse_single_indexed(name)
    } else {
        None
    };
    let mut holder = None;
    for port in declared {
        if port == name {
            return Some(port);
        }
        if holder.is_some() {
            continue;
        }
        let Some(bus) = BusRange::parse(port) else {
            continue;
        };
        let covered = match (&wanted_range, wanted_single) {
            (Some(wanted), _) => {
                wanted.base == bus.base && wanted.low() >= bus.low() && wanted.high() <= bus.high()
            }
            (None, Some((base, index))) => base == bus.base && bus.contains_index(index),
            (None, None) => false,
        };
        if covered {
            holder = Some(port);
        }
    }
    holder
}

/// The width a net carries: every terminal shares one width, and a bus-named
/// net has that width too. `Open` and `Ground` fit any width; a net with no
/// sized terminals has width `1`.
///
/// # Errors
///
/// Returns a message naming the two widths that disagree.
pub fn check_net_widths(net: &ModuleNet) -> Result<usize, String> {
    let label = |terminal: &Terminal| match terminal {
        Terminal::Interface(name) => name.clone(),
        Terminal::Port { instance, port } if is_iterated(instance) => format!("{instance}.{port}"),
        Terminal::Port { port, .. } => port.clone(),
        Terminal::Tap { bus, slice } => format!("{bus}[{slice}]"),
        Terminal::Open | Terminal::Ground | Terminal::Global(_) => String::new(),
    };
    // Fixed widths first: the net's own name and every terminal that is not a
    // port of an iterated instance.
    let mut width: Option<(usize, String)> =
        BusRange::parse(&net.name).map(|bus| (bus.width(), net.name.clone()));
    for terminal in &net.terminals {
        if iterated_port_widths(terminal).is_some() {
            continue;
        }
        let Some(wide) = terminal_width(terminal) else {
            continue;
        };
        match &width {
            Some((agreed, by)) if *agreed != wide => {
                return Err(format!(
                    "{:?} is {wide} wide but {by:?} is {agreed}",
                    label(terminal)
                ));
            }
            Some(_) => {}
            None => width = Some((wide, label(terminal))),
        }
    }
    // An iterated port fans out (`N · w`) or broadcasts (`w`);
    // with nothing else to agree with, the iterated ports take their fanout.
    for terminal in &net.terminals {
        let Some((fanout, broadcast)) = iterated_port_widths(terminal) else {
            continue;
        };
        match &width {
            Some((agreed, _)) if *agreed == fanout || *agreed == broadcast => {}
            Some((agreed, by)) => {
                return Err(format!(
                    "{:?} is {fanout} wide ({broadcast} per copy) but {by:?} is {agreed}",
                    label(terminal)
                ));
            }
            None => width = Some((fanout, label(terminal))),
        }
    }
    Ok(width.map_or(1, |(agreed, _)| agreed))
}

/// Validates that `slice` is a valid `tap_width`-wide slice of `bus_name`.
///
/// # Errors
///
/// Returns a message if `slice` has the wrong width or falls outside the bus's
/// index bounds.
pub fn validate_tap_slice(
    bus_name: &str,
    bus_width: usize,
    tap_width: usize,
    slice: BusSlice,
) -> Result<(), String> {
    if slice.width() != tap_width {
        return Err(format!(
            "slice {slice} is {} wide but the tap is {tap_width}",
            slice.width()
        ));
    }
    let (low, high, _) = net_bus_bounds(bus_name, bus_width);
    if slice.low() < low || slice.high() > high {
        return Err(format!("slice {slice} is outside bus {bus_name:?}"));
    }
    Ok(())
}

/// Suggests the next unused `tap_width`-wide [`BusSlice`] on `bus_name`,
/// oriented in the bus's own direction.
///
/// Prefers aligned, completely unused slices from the lowest index upward; if
/// every wire is already tapped, falls back to the lowest `tap_width`-wide
/// slice in the bus's direction (`3:0` on `d[15:0]`, `0:3` on `d[0:15]`).
///
/// # Errors
///
/// Returns an error if `bus_name` does not exist, has invalid widths, or
/// `tap_width` is zero or wider than the bus.
pub fn next_tap_slice(
    nets: &[ModuleNet],
    bus_name: &str,
    tap_width: usize,
) -> Result<BusSlice, String> {
    let bus = nets
        .iter()
        .find(|net| net.name == bus_name)
        .ok_or_else(|| format!("no bus net named {bus_name:?}"))?;
    let bus_width = check_net_widths(bus)?;
    if tap_width == 0 || tap_width > bus_width {
        return Err(format!(
            "a {tap_width}-wide tap cannot take from the {bus_width}-wide bus {bus_name:?}"
        ));
    }
    let (low, high, msb_first) = net_bus_bounds(bus_name, bus_width);
    let span = u32::try_from(tap_width - 1).map_err(|e| e.to_string())?;
    // Bound the mask allocation for wide buses.
    let mut dense = (bus_width <= 65_536).then(|| vec![false; bus_width]);
    let mut sparse = HashSet::new();
    for terminal in nets.iter().flat_map(|net| &net.terminals) {
        let Terminal::Tap { bus, slice } = terminal else {
            continue;
        };
        if bus != bus_name {
            continue;
        }
        if let Some(used) = &mut dense {
            // Clip absolute wire indices before subtracting the bus origin.
            let first = slice.low().max(low);
            let last = slice.high().min(high);
            if first <= last {
                used[(first - low) as usize..=(last - low) as usize].fill(true);
            }
        } else {
            sparse.extend(slice.indices());
        }
    }
    let make = |start: u32| {
        if msb_first {
            BusSlice::range(start + span, start)
        } else {
            BusSlice::range(start, start + span)
        }
    };
    let is_free = |start: u32| match &dense {
        Some(used) => {
            let offset = (start - low) as usize;
            !used[offset..offset + tap_width].iter().any(|&used| used)
        }
        None => (start..=start + span).all(|idx| !sparse.contains(&idx)),
    };
    let max_start = high - span;
    // First pass: aligned chunks from low upward (e.g. 3:0, 7:4, 11:8, 15:12).
    let step = u32::try_from(tap_width).unwrap_or(u32::MAX);
    let mut start = low;
    while start <= max_start {
        if is_free(start) {
            return Ok(make(start));
        }
        match start.checked_add(step) {
            Some(next) => start = next,
            None => break,
        }
    }
    // Second pass: any contiguous free window.
    for start in low..=max_start {
        if is_free(start) {
            return Ok(make(start));
        }
    }
    // Fallback when every wire is already tapped: lowest slice in bus direction.
    Ok(make(low))
}

/// Whole-circuit validation for buses and explicit taps:
///
/// 1. Every net satisfies [`check_net_widths`].
/// 2. Every [`Terminal::Tap`] names an existing net (not itself) with a slice
///    within that bus's index bounds.
/// 3. Tap references form a DAG (no cycles).
/// 4. No two unrelated wire nets collide on the same blasted wire name.
///
/// # Errors
///
/// Returns the first bus or tap integrity violation found.
pub fn check_bus_nets(nets: &[ModuleNet]) -> Result<(), String> {
    let mut widths = Vec::with_capacity(nets.len());
    let mut by_name: HashMap<&str, usize> = HashMap::with_capacity(nets.len());
    for (index, net) in nets.iter().enumerate() {
        let width = check_net_widths(net).map_err(|err| format!("net {:?}: {err}", net.name))?;
        widths.push(width);
        by_name.insert(net.name.as_str(), index);
    }
    // Validate tap targets and bounds.
    for (index, net) in nets.iter().enumerate() {
        let tap_width = widths[index];
        for terminal in &net.terminals {
            let Terminal::Tap { bus, slice } = terminal else {
                continue;
            };
            if bus == &net.name {
                return Err(format!("net {:?} cannot tap itself", net.name));
            }
            let Some(&bus_index) = by_name.get(bus.as_str()) else {
                return Err(format!("net {:?} taps unknown bus {bus:?}", net.name));
            };
            validate_tap_slice(bus, widths[bus_index], tap_width, *slice)
                .map_err(|err| format!("net {:?}: {err}", net.name))?;
        }
    }
    // Cycle check (3-color DFS over net -> tapped bus edges).
    // 0 = unvisited, 1 = visiting, 2 = done.
    let mut state = vec![0u8; nets.len()];
    fn visit(
        node: usize,
        nets: &[ModuleNet],
        by_name: &HashMap<&str, usize>,
        state: &mut [u8],
    ) -> Result<(), String> {
        state[node] = 1;
        for terminal in &nets[node].terminals {
            if let Terminal::Tap { bus, .. } = terminal {
                let target = by_name[bus.as_str()];
                match state[target] {
                    1 => {
                        return Err(format!(
                            "bus tap cycle involving {:?} and {:?}",
                            nets[node].name, nets[target].name
                        ));
                    }
                    0 => visit(target, nets, by_name, state)?,
                    _ => {}
                }
            }
        }
        state[node] = 2;
        Ok(())
    }
    for index in 0..nets.len() {
        if state[index] == 0 {
            visit(index, nets, &by_name, &mut state)?;
        }
    }
    // Check for unrelated blasted wire-name collisions.
    let expanded = expand_bus_nets(nets, Some(&widths));
    let mut seen_wire_names: HashMap<&str, &str> = HashMap::new();
    for (wire_net, source_net) in &expanded {
        if let Some(&other_source) = seen_wire_names.get(wire_net.name.as_str()) {
            return Err(format!(
                "net {:?} collides with wire {:?} of net {:?}; add a tap to connect them or rename one",
                source_net, wire_net.name, other_source
            ));
        }
        seen_wire_names.insert(wire_net.name.as_str(), source_net);
    }
    Ok(())
}

/// Expands every bus and explicit [`Terminal::Tap`] into scalar per-wire nets.
///
/// - The `k`-th wire of a net pairs the `k`-th wire of each terminal on it
///   (`a[0:7]` to `b[7:0]` joins `a[0]` to `b[7]`).
/// - Explicit [`Terminal::Tap`] edges union the tap's wires into the tapped
///   bus's wires (keeping the tapped bus's canonical wire name); unrelated nets
///   never short by name alone.
/// - Wire nets that share a physical scalar terminal (`Interface` or `Port`)
///   also join so one physical wire is always one net.
/// - Malformed nets (if called on an unvalidated in-memory module) are carried
///   as written; [`check_bus_nets`] and [`CircuitFile::parse`](crate::CircuitFile::parse)
///   refuse them.
#[must_use]
pub fn bus_nets(nets: &[ModuleNet]) -> Vec<ModuleNet> {
    expand_bus_nets(nets, None)
        .into_iter()
        .map(|(net, _)| net)
        .collect()
}

/// An iterated port's per-wire terminals on a `width`-wide net, one list per
/// copy-wire group: fanout gives one `width`-long list (copy
/// `k` on wires `k·w …`), broadcast one `w`-long list per copy.
fn iterated_terminal_wires(terminal: &Terminal, width: usize) -> Option<Vec<Vec<Terminal>>> {
    let Terminal::Port { instance, port } = terminal else {
        return None;
    };
    let (fanout, _) = iterated_port_widths(terminal)?;
    let copies = instance_copies(instance);
    let port_wires = wires(port);
    let per_copy = |copy: &String| -> Vec<Terminal> {
        port_wires
            .iter()
            .map(|wire| Terminal::Port {
                instance: copy.clone(),
                port: wire.clone(),
            })
            .collect()
    };
    Some(if width == fanout {
        vec![copies.iter().flat_map(per_copy).collect()]
    } else {
        copies.iter().map(per_copy).collect()
    })
}

struct WireNode {
    net_index: usize,
    name: String,
    terminals: Vec<Terminal>,
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Unions `child` into `preferred_root`, keeping `preferred_root`'s representative.
fn uf_union_into(parent: &mut [usize], child: usize, preferred_root: usize) {
    let rc = uf_find(parent, child);
    let rp = uf_find(parent, preferred_root);
    if rc != rp {
        parent[rc] = rp;
    }
}

fn expand_bus_nets<'a>(
    nets: &'a [ModuleNet],
    known_widths: Option<&[usize]>,
) -> Vec<(ModuleNet, &'a str)> {
    let by_name: HashMap<&str, usize> = nets
        .iter()
        .enumerate()
        .map(|(idx, net)| (net.name.as_str(), idx))
        .collect();

    // Build one WireNode per (net, wire_pos).
    let mut nodes: Vec<WireNode> = Vec::new();
    // Per net: `Some((start_node_id, width))` for valid nets, `None` for invalid.
    let mut net_nodes: Vec<Option<(usize, usize)>> = Vec::with_capacity(nets.len());

    for (net_index, net) in nets.iter().enumerate() {
        let width = match known_widths {
            Some(widths) => Ok(widths[net_index]),
            None => check_net_widths(net),
        };
        let Ok(width) = width else {
            // Carry malformed net as-is without panicking.
            let start = nodes.len();
            nodes.push(WireNode {
                net_index,
                name: net.name.clone(),
                terminals: net
                    .terminals
                    .iter()
                    .filter(|t| !matches!(t, Terminal::Tap { .. }))
                    .cloned()
                    .collect(),
            });
            net_nodes.push(Some((start, 1)));
            continue;
        };
        let start = nodes.len();
        let names = net_wire_names(&net.name, width);
        // Pre-expand each non-tap terminal's wire names once per net.
        let expanded_terminals: Vec<Vec<Terminal>> = net
            .terminals
            .iter()
            .flat_map(|terminal| {
                // An iterated port expands per copy in place.
                if let Some(groups) = iterated_terminal_wires(terminal, width) {
                    return groups;
                }
                let single = match terminal {
                    Terminal::Interface(port) => Some(
                        wires(port)
                            .into_iter()
                            .map(Terminal::Interface)
                            .collect::<Vec<_>>(),
                    ),
                    Terminal::Port { instance, .. } if is_iterated(instance) => None,
                    Terminal::Port { instance, port } => Some(
                        wires(port)
                            .into_iter()
                            .map(|w| Terminal::Port {
                                instance: instance.clone(),
                                port: w,
                            })
                            .collect::<Vec<_>>(),
                    ),
                    Terminal::Open => Some(vec![Terminal::Open; width]),
                    Terminal::Ground => Some(vec![Terminal::Ground; width]),
                    Terminal::Global(name) => Some(vec![Terminal::Global(name.clone()); width]),
                    Terminal::Tap { .. } => None,
                };
                single.into_iter().collect()
            })
            .collect();
        for (pos, name) in names.into_iter().enumerate() {
            let mut terminals = Vec::with_capacity(expanded_terminals.len());
            for term_wires in &expanded_terminals {
                if let Some(t) = term_wires.get(pos) {
                    if !terminals.contains(t) {
                        terminals.push(t.clone());
                    }
                }
            }
            nodes.push(WireNode {
                net_index,
                name,
                terminals,
            });
        }
        net_nodes.push(Some((start, width)));
    }

    let mut parent: Vec<usize> = (0..nodes.len()).collect();

    // 1. Union explicit Terminal::Tap edges (tap wire -> bus wire).
    for (net_index, net) in nets.iter().enumerate() {
        let Some((tap_start, tap_width)) = net_nodes[net_index] else {
            continue;
        };
        for terminal in &net.terminals {
            let Terminal::Tap { bus, slice } = terminal else {
                continue;
            };
            if bus == &net.name || slice.width() != tap_width {
                continue;
            }
            let Some(&bus_index) = by_name.get(bus.as_str()) else {
                continue;
            };
            let Some((bus_start, bus_width)) = net_nodes[bus_index] else {
                continue;
            };
            for (pos, target_idx) in slice.indices().enumerate() {
                if let Some(bus_pos) = net_index_position(bus, bus_width, target_idx) {
                    uf_union_into(&mut parent, tap_start + pos, bus_start + bus_pos);
                }
            }
        }
    }

    // 2. Union wires that share a physical scalar terminal (Interface or Port).
    let mut by_terminal: HashMap<Terminal, usize> = HashMap::new();
    for (node_id, node) in nodes.iter().enumerate() {
        let terminals: Vec<Terminal> = node
            .terminals
            .iter()
            .filter(|t| matches!(t, Terminal::Interface(_) | Terminal::Port { .. }))
            .cloned()
            .collect();
        for terminal in terminals {
            if let Some(&first_node) = by_terminal.get(&terminal) {
                // Keep the canonical bus representative if one side was tapped into a bus;
                // otherwise prefer the earlier root.
                let r_first = uf_find(&mut parent, first_node);
                let r_curr = uf_find(&mut parent, node_id);
                if r_first != r_curr {
                    uf_union_into(&mut parent, r_curr, r_first);
                }
            } else {
                by_terminal.insert(terminal, node_id);
            }
        }
    }

    // 3. Gather components in deterministic root order.
    let mut root_order: Vec<usize> = Vec::new();
    let mut root_slot: HashMap<usize, usize> = HashMap::new();
    let mut result: Vec<(ModuleNet, &'a str)> = Vec::new();

    for node_id in 0..nodes.len() {
        let root = uf_find(&mut parent, node_id);
        let slot = match root_slot.get(&root).copied() {
            Some(slot) => slot,
            None => {
                let slot = result.len();
                root_order.push(root);
                root_slot.insert(root, slot);
                let root_node = &nodes[root];
                result.push((
                    ModuleNet {
                        name: root_node.name.clone(),
                        terminals: root_node.terminals.clone(),
                    },
                    nets[root_node.net_index].name.as_str(),
                ));
                slot
            }
        };
        let target = &mut result[slot].0.terminals;
        for terminal in &nodes[node_id].terminals {
            if !target.contains(terminal) {
                target.push(terminal.clone());
            }
        }
    }

    // Sort output so roots appear in their own `nodes` order (i.e. bus order in `nets`),
    // even when a tap net appeared before its bus in `nets`.
    let mut indexed: Vec<(usize, (ModuleNet, &'a str))> =
        root_order.into_iter().zip(result).collect();
    indexed.sort_by_key(|(root, _)| *root);
    indexed.into_iter().map(|(_, entry)| entry).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::definition::{Pin, PortSpec};
    use crate::schematic::ModuleBuilder;

    fn port(instance: &str, port: &str) -> Terminal {
        Terminal::Port {
            instance: instance.to_owned(),
            port: port.to_owned(),
        }
    }

    fn tap(bus: &str, slice: &str) -> Terminal {
        Terminal::Tap {
            bus: bus.to_owned(),
            slice: slice.parse().unwrap(),
        }
    }

    fn terminals_of<'a>(nets: &'a [ModuleNet], name: &str) -> &'a [Terminal] {
        &nets
            .iter()
            .find(|n| n.name == name)
            .unwrap_or_else(|| panic!("no net {name:?} in {nets:?}"))
            .terminals
    }

    #[test]
    fn bus_range_lists_wires_in_declared_order() {
        let msb = BusRange::parse("d[15:0]").unwrap();
        assert_eq!(msb.width(), 16);
        assert!(msb.is_msb_first());
        assert_eq!(msb.position_of(15), Some(0));
        assert_eq!(msb.position_of(0), Some(15));
        assert_eq!(msb.position_of(16), None);
        let members: Vec<_> = msb.wires().collect();
        assert_eq!(members[0], "d[15]");
        assert_eq!(members[15], "d[0]");

        let lsb = BusRange::parse("d[0:3]").unwrap();
        assert!(!lsb.is_msb_first());
        assert_eq!(
            lsb.wires().collect::<Vec<_>>(),
            ["d[0]", "d[1]", "d[2]", "d[3]"]
        );

        for scalar in [
            "d[3]",
            "d",
            "d[a:b]",
            "d[3:]",
            "[1:0]",
            "d[1:0]x",
            "d[-1:0]",
            "d[1:0][2:0]",
        ] {
            assert_eq!(BusRange::parse(scalar), None, "{scalar}");
        }
        assert_eq!(wires("d[1:0]"), ["d[1]", "d[0]"]);
        assert_eq!(wires("clk"), ["clk"]);
        assert_eq!(name_width("d[15:0]"), 16);
        assert_eq!(name_width("clk"), 1);
    }

    #[test]
    fn bus_slice_parses_formats_and_roundtrips_json() {
        let range: BusSlice = "7:4".parse().unwrap();
        assert_eq!(range, BusSlice::range(7, 4));
        assert_eq!(range.width(), 4);
        assert_eq!(range.indices().collect::<Vec<_>>(), [7, 6, 5, 4]);
        assert_eq!(range.to_string(), "7:4");
        assert_eq!(serde_json::to_string(&range).unwrap(), "\"7:4\"");
        assert_eq!(serde_json::from_str::<BusSlice>("\"7:4\"").unwrap(), range);

        let single: BusSlice = "3".parse().unwrap();
        assert_eq!(single, BusSlice::single(3));
        assert_eq!(single.width(), 1);
        assert_eq!(single.to_string(), "3");
        assert_eq!(serde_json::to_string(&single).unwrap(), "\"3\"");

        for bad in ["", "a", "3:", ":3", "1:2:3", "-1", " 3"] {
            assert!(BusSlice::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn check_net_widths_enforces_uniform_width() {
        let net = |name: &str, terminals| ModuleNet {
            name: name.to_owned(),
            terminals,
        };
        let bus = net(
            "d[15:0]",
            vec![Terminal::Interface("d[15:0]".into()), port("u1", "q[0:15]")],
        );
        assert_eq!(check_net_widths(&bus), Ok(16));

        let with_tap = net("low", vec![port("u1", "a[3:0]"), tap("d[15:0]", "3:0")]);
        assert_eq!(check_net_widths(&with_tap), Ok(4));

        let open = net(
            "n",
            vec![port("u1", "q[3:0]"), Terminal::Open, Terminal::Ground],
        );
        assert_eq!(check_net_widths(&open), Ok(4));
        assert_eq!(check_net_widths(&net("n", vec![])), Ok(1));

        let mixed = net("n", vec![port("u1", "q[15:0]"), port("u2", "a[7:0]")]);
        assert!(check_net_widths(&mixed).unwrap_err().contains("16"));

        let bad_tap = net("n", vec![port("u1", "a[3:0]"), tap("d[15:0]", "2:0")]);
        assert!(check_net_widths(&bad_tap).is_err());

        let misnamed = net("d[7:0]", vec![port("u1", "q[3:0]")]);
        assert!(check_net_widths(&misnamed).is_err());
    }

    #[test]
    fn bus_blast_pairs_by_position_and_resolves_explicit_taps() {
        let module = ModuleBuilder::new("m")
            .port(PortSpec::new(
                "d[15:0]",
                crate::PortBinding::rectangle(1, 0, 500),
            ))
            .pin(Pin {
                name: "bus".into(),
                ports: vec!["d[15:0]".into()],
            })
            .net("x", vec![port("u1", "a[0:7]"), port("u2", "b[7:0]")])
            .net(
                "d[15:0]",
                vec![Terminal::Interface("d[15:0]".into()), port("u1", "q[15:0]")],
            )
            // Tap with an arbitrary name (not d[7:4]): still joins d[7]..d[4]!
            .net(
                "mid_nibble",
                vec![port("u3", "a[3:0]"), tap("d[15:0]", "7:4")],
            )
            // Chained single-bit tap off the nibble tap (index 3 of plain mid_nibble = a[0] = d[4]).
            .net("lsb_mid", vec![port("u4", "b"), tap("mid_nibble", "3")])
            .build();

        assert!(check_bus_nets(&module.body.nets).is_ok());
        let blasted = module.bus_blast();

        assert_eq!(blasted.interface.ports.len(), 16);
        assert_eq!(blasted.interface.ports[0].name, "d[15]");
        assert_eq!(blasted.interface.ports[15].name, "d[0]");
        assert_eq!(blasted.interface.pins[0].ports.len(), 16);

        assert_eq!(
            terminals_of(&blasted.body.nets, "x[0]"),
            [port("u1", "a[0]"), port("u2", "b[7]")]
        );
        assert_eq!(
            terminals_of(&blasted.body.nets, "d[7]"),
            [
                Terminal::Interface("d[7]".into()),
                port("u1", "q[7]"),
                port("u3", "a[3]"),
            ]
        );
        assert_eq!(
            terminals_of(&blasted.body.nets, "d[4]"),
            [
                Terminal::Interface("d[4]".into()),
                port("u1", "q[4]"),
                port("u3", "a[0]"),
                port("u4", "b"),
            ]
        );
        assert_eq!(blasted.body.nets.len(), 8 + 16);
    }

    #[test]
    fn tap_can_appear_before_its_bus_and_keep_bus_canonical_name() {
        let nets = vec![
            ModuleNet {
                name: "sub".into(),
                terminals: vec![port("u2", "x[1:0]"), tap("d[3:0]", "1:0")],
            },
            ModuleNet {
                name: "d[3:0]".into(),
                terminals: vec![port("u1", "q[3:0]")],
            },
        ];
        assert!(check_bus_nets(&nets).is_ok());
        let blasted = bus_nets(&nets);
        assert_eq!(blasted.len(), 4);
        assert_eq!(
            blasted.iter().map(|n| n.name.as_str()).collect::<Vec<_>>(),
            ["d[3]", "d[2]", "d[1]", "d[0]"]
        );
        assert_eq!(
            terminals_of(&blasted, "d[1]"),
            [port("u1", "q[1]"), port("u2", "x[1]")]
        );
    }

    #[test]
    fn bus_concatenation_is_two_taps_onto_a_wider_bus() {
        let nets = vec![
            ModuleNet {
                name: "wide[7:0]".into(),
                terminals: vec![port("dst", "in[7:0]")],
            },
            ModuleNet {
                name: "hi".into(),
                terminals: vec![port("src_hi", "out[3:0]"), tap("wide[7:0]", "7:4")],
            },
            ModuleNet {
                name: "lo".into(),
                terminals: vec![port("src_lo", "out[3:0]"), tap("wide[7:0]", "3:0")],
            },
        ];
        assert!(check_bus_nets(&nets).is_ok());
        let blasted = bus_nets(&nets);
        assert_eq!(blasted.len(), 8);
        assert_eq!(
            terminals_of(&blasted, "wide[7]"),
            [port("dst", "in[7]"), port("src_hi", "out[3]")]
        );
        assert_eq!(
            terminals_of(&blasted, "wide[0]"),
            [port("dst", "in[0]"), port("src_lo", "out[0]")]
        );
    }

    #[test]
    fn unrelated_nets_never_short_by_name_and_collisions_are_refused() {
        // Without a Tap terminal, a scalar net `d[3]` must NOT silently short to `d[15:0]`.
        let nets = vec![
            ModuleNet {
                name: "d[15:0]".into(),
                terminals: vec![port("u1", "q[15:0]")],
            },
            ModuleNet {
                name: "d[3]".into(),
                terminals: vec![port("u2", "x")],
            },
        ];
        let err = check_bus_nets(&nets).unwrap_err();
        assert!(err.contains("collides"), "{err}");
        // Even in bus_nets directly, they stay separate nets.
        let blasted = bus_nets(&nets);
        assert_eq!(blasted.len(), 17);
    }

    #[test]
    fn tap_named_like_bus_slice_with_explicit_tap_is_valid() {
        let nets = vec![
            ModuleNet {
                name: "d[15:0]".into(),
                terminals: vec![port("u1", "q[15:0]")],
            },
            ModuleNet {
                name: "d[3:0]".into(),
                terminals: vec![port("u2", "a[3:0]"), tap("d[15:0]", "3:0")],
            },
        ];
        assert!(check_bus_nets(&nets).is_ok());
        let blasted = bus_nets(&nets);
        assert_eq!(blasted.len(), 16);
    }

    #[test]
    fn check_bus_nets_rejects_cycles_self_taps_and_out_of_bounds() {
        let cycle = vec![
            ModuleNet {
                name: "a[3:0]".into(),
                terminals: vec![port("u1", "q[3:0]"), tap("b[3:0]", "3:0")],
            },
            ModuleNet {
                name: "b[3:0]".into(),
                terminals: vec![port("u2", "r[3:0]"), tap("a[3:0]", "3:0")],
            },
        ];
        assert!(check_bus_nets(&cycle).unwrap_err().contains("cycle"));

        let self_tap = vec![ModuleNet {
            name: "a[3:0]".into(),
            terminals: vec![port("u1", "q[3:0]"), tap("a[3:0]", "3:0")],
        }];
        assert!(check_bus_nets(&self_tap).unwrap_err().contains("itself"));

        let oob = vec![
            ModuleNet {
                name: "d[7:0]".into(),
                terminals: vec![port("u1", "q[7:0]")],
            },
            ModuleNet {
                name: "t".into(),
                terminals: vec![port("u2", "a"), tap("d[7:0]", "8")],
            },
        ];
        assert!(check_bus_nets(&oob).unwrap_err().contains("outside"));
    }

    #[test]
    fn next_tap_slice_auto_increments_free_slices() {
        let mut nets = vec![ModuleNet {
            name: "d[3:0]".into(),
            terminals: vec![port("u1", "q[3:0]")],
        }];
        assert_eq!(next_tap_slice(&nets, "d[3:0]", 1), Ok(BusSlice::single(0)));
        nets.push(ModuleNet {
            name: "t0".into(),
            terminals: vec![port("u2", "a"), tap("d[3:0]", "0")],
        });
        assert_eq!(next_tap_slice(&nets, "d[3:0]", 1), Ok(BusSlice::single(1)));
        // 2-wide nibble skips 0..=1 (bit 0 used) and picks aligned 3:2 in MSB order.
        assert_eq!(
            next_tap_slice(&nets, "d[3:0]", 2),
            Ok(BusSlice::range(3, 2))
        );
        // When all bits are used, falls back to lowest slice in bus direction.
        for bit in 1..4 {
            nets.push(ModuleNet {
                name: format!("t{bit}"),
                terminals: vec![
                    port("u2", &format!("p{bit}")),
                    tap("d[3:0]", &bit.to_string()),
                ],
            });
        }
        assert_eq!(
            next_tap_slice(&nets, "d[3:0]", 2),
            Ok(BusSlice::range(1, 0))
        );

        // LSB-first bus preserves ascending direction.
        let lsb = vec![ModuleNet {
            name: "q[0:7]".into(),
            terminals: vec![port("u1", "q[0:7]")],
        }];
        assert_eq!(next_tap_slice(&lsb, "q[0:7]", 4), Ok(BusSlice::range(0, 3)));
    }

    #[test]
    fn addressed_port_resolves_bus_subranges_and_single_wires() {
        let declared = ["in[3:0]", "out[3:0]", "en"];
        assert_eq!(addressed_port(declared, "en"), Some("en"));
        assert_eq!(addressed_port(declared, "in[3:0]"), Some("in[3:0]"));
        assert_eq!(addressed_port(declared, "in[0:3]"), Some("in[3:0]"));
        assert_eq!(addressed_port(declared, "out[2:1]"), Some("out[3:0]"));
        assert_eq!(addressed_port(declared, "out[0]"), Some("out[3:0]"));
        assert_eq!(addressed_port(declared, "out[4]"), None);
        assert_eq!(addressed_port(declared, "o1"), None);
    }

    #[test]
    fn shared_scalar_port_joins_wire_nets() {
        let nets = vec![
            ModuleNet {
                name: "link[3:0]".into(),
                terminals: vec![port("u1", "out[3:0]"), port("u2", "in[0:3]")],
            },
            ModuleNet {
                name: "side".into(),
                terminals: vec![port("u2", "in[1]"), port("u3", "x")],
            },
        ];
        let blasted = bus_nets(&nets);
        assert_eq!(blasted.len(), 4);
        let holder = blasted
            .iter()
            .find(|net| net.terminals.contains(&port("u2", "in[1]")))
            .unwrap();
        assert_eq!(holder.name, "link[2]");
        assert_eq!(
            holder.terminals,
            [port("u1", "out[2]"), port("u2", "in[1]"), port("u3", "x")]
        );
    }

    #[test]
    fn iterated_port_fans_out_on_a_bus_and_broadcasts_on_a_scalar() {
        let nets = vec![
            ModuleNet {
                name: "q[3:0]".into(),
                terminals: vec![port("ff[3:0]", "q"), port("u", "d[3:0]")],
            },
            ModuleNet {
                name: "clk".into(),
                terminals: vec![port("ff[3:0]", "clk"), port("gen", "out")],
            },
        ];
        assert_eq!(check_net_widths(&nets[0]), Ok(4));
        assert_eq!(check_net_widths(&nets[1]), Ok(1));
        check_bus_nets(&nets).unwrap();
        let blasted = bus_nets(&nets);
        // 1:1 fanout: copy k of ff[3:0] on wire k of q[3:0].
        assert_eq!(
            terminals_of(&blasted, "q[3]"),
            [port("ff[3]", "q"), port("u", "d[3]")]
        );
        assert_eq!(
            terminals_of(&blasted, "q[0]"),
            [port("ff[0]", "q"), port("u", "d[0]")]
        );
        // Broadcast: every copy's clk joins the one clk wire.
        assert_eq!(
            terminals_of(&blasted, "clk"),
            [
                port("ff[3]", "clk"),
                port("ff[2]", "clk"),
                port("ff[1]", "clk"),
                port("ff[0]", "clk"),
                port("gen", "out"),
            ]
        );
    }

    #[test]
    fn iterated_bus_port_fans_out_copy_major_and_other_widths_are_refused() {
        // Two copies of a 2-wide port fan out over a 4-wide bus, copy-major.
        let net = ModuleNet {
            name: "d[3:0]".into(),
            terminals: vec![port("x[1:0]", "a[1:0]")],
        };
        assert_eq!(check_net_widths(&net), Ok(4));
        let blasted = bus_nets(std::slice::from_ref(&net));
        assert_eq!(terminals_of(&blasted, "d[3]"), [port("x[1]", "a[1]")]);
        assert_eq!(terminals_of(&blasted, "d[2]"), [port("x[1]", "a[0]")]);
        assert_eq!(terminals_of(&blasted, "d[0]"), [port("x[0]", "a[0]")]);
        // Neither fanout (8) nor broadcast (1) on a 3-wide net.
        let bad = ModuleNet {
            name: "z[2:0]".into(),
            terminals: vec![port("inv[7:0]", "y")],
        };
        let error = check_net_widths(&bad).unwrap_err();
        assert!(error.contains("8 wide (1 per copy)"), "{error}");
        // Alone, iterated ports take their fanout width.
        let alone = ModuleNet {
            name: "n".into(),
            terminals: vec![port("a[3:0]", "y"), port("b[3:0]", "x")],
        };
        assert_eq!(check_net_widths(&alone), Ok(4));
        assert_eq!(instance_copies("inv[1:0]"), ["inv[1]", "inv[0]"]);
        assert_eq!(instance_copies("inv"), ["inv"]);
        assert!(is_iterated("inv[3:0]") && !is_iterated("inv[3]"));
    }

    #[test]
    fn bus_pins_address_their_member_ports() {
        let pins = [
            Pin {
                name: "o[1:4]".into(),
                ports: vec!["o1".into(), "o2".into(), "o3".into(), "o4".into()],
            },
            Pin {
                name: "p".into(),
                ports: vec!["a".into(), "b".into()],
            },
            // Wrong member count: not a bus pin.
            Pin {
                name: "e[1:3]".into(),
                ports: vec!["e1".into()],
            },
        ];
        assert!(is_bus_pin(&pins[0]) && !is_bus_pin(&pins[1]) && !is_bus_pin(&pins[2]));
        assert_eq!(bus_pin_members(&pins, "o[2]"), Some(vec!["o2"]));
        assert_eq!(
            bus_pin_members(&pins, "o[4:1]"),
            Some(vec!["o4", "o3", "o2", "o1"])
        );
        assert_eq!(bus_pin_members(&pins, "o[2:3]"), Some(vec!["o2", "o3"]));
        assert_eq!(bus_pin_members(&pins, "o[5]"), None);
        assert_eq!(bus_pin_members(&pins, "e[1]"), None);
        assert_eq!(bus_pin_members(&pins, "a"), None);
    }
}
