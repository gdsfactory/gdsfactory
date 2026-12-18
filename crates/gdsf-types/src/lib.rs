//! Domain types for GDSII layouts.
//!
//! This crate is the storage-independent description of a layout: cells,
//! elements, ports, connectivity and geometry. It owns the step that turns
//! parsed [`gdsii`] events into those types ([`ingest`]), the definition model
//! for parametric components ([`definition`]), and the schematic projection
//! ([`schematic`]).
//!
//! It knows nothing about persistence. See `gdsf-db` for the store.
//!
//! See `examples/inspect.rs` for a tour of the underlying parser's event
//! stream.

pub mod artifact;
pub mod bbox;
pub mod boolean;
pub mod bus;
pub mod check;
pub mod circuit;
mod contours;
pub use contours::{Contour, Contours};
pub mod conventions;
pub mod cross_section;
mod profile;
pub use profile::{CrossSectionSpec, PortBinding, Profile, ProfileOrigin, TerminalAttributes};
pub mod definition;
pub mod error;
pub mod export;
pub mod fracture;
pub mod geometry;
pub mod info;
pub mod ingest;
pub mod junction;
pub mod meta;
pub mod model;
pub mod oasis;
pub mod ports;
pub mod process;
pub mod routing;
pub mod routing_graph;
pub use junction::Cardinal;
pub mod schematic;
pub mod schematic_layout;
pub mod select;
mod setting;
pub mod simplify;
pub mod stroke;
pub mod symbol_edit;
pub mod symbol_placement;
pub mod symbols;
pub mod tech;
pub mod transform;

pub use artifact::{
    call_key, flatten_inputs, Artifact, FactoryKind, FactoryRecord, FileInput, NameBinding,
    Payload, RecordedCircuit, Revisions,
};
pub use bbox::Bbox;
pub use bus::{
    addressed_port, bus_nets, bus_pin_members, check_bus_nets, check_net_widths, instance_copies,
    is_bus_pin, is_iterated, iterated_port_widths, name_width, net_bus_bounds, net_index_position,
    net_wire_names, next_tap_slice, terminal_width, validate_tap_slice, wires, BusRange, BusSlice,
};
pub use check::{CheckKind, CheckRecord, CheckReport, CheckStatus, SubmissionRef};
pub use circuit::{
    array_base, CircuitError, CircuitFile, CircuitInstance, CircuitInstanceSchematic, CircuitParam,
    CircuitPort, CircuitPortSchematic, CircuitRepair, NoSchematic, CIRCUIT_MARKER,
};
pub use cross_section::{
    builtin_profile, extrude, unify_route_profile, Band, CrossSection, CrossSectionRealization,
    Extrusion,
};
pub use definition::{
    cell_name, definition_id, interface_from_ports, interface_on_grid, parse_cell_name,
    parse_reference, parse_reference_with, parse_scalar, CellKey, CodeHash, ContextId,
    DefinitionError, DefinitionId, DefinitionKind, DefinitionMeta, Interface, LayoutPortPlacement,
    ParamSpec, ParamType, ParamValue, Params, Pin, PortPlacement, PortSpec, Provenance, Provider,
    Realization, Reference, Side, SourceLocation, BUILTIN_CROSS_SECTION,
    BUILTIN_INLINE_CROSS_SECTION,
};
pub use error::IngestError;
pub use export::{to_gds, to_gds_with_options, GdsWriteError, GdsWriteOptions};
pub use info::{Info, InfoValue};
pub use ingest::ingest;
pub use meta::{
    parse_property, parse_value, serialize_property, serialize_value, MetaError, MetaValue,
    CONTEXT_CELL, DEFINITION_KEY, INFO_KEY, SETTINGS_KEY,
};
pub use model::{
    Aref, Boundary, Cell, CellId, Element, ElementKind, GdsBox, LayerKey, Library, Node, Path,
    Port, Property, Sref, Strans, Text, UnitError, Units,
};
pub use oasis::{from_oasis, to_oasis, to_oasis_with_options, OasisReadError, OasisWriteError};
pub use ports::{
    port_from_meta, port_from_meta_in, port_to_meta, ForeignProfiles, CROSS_SECTION_PREFIX,
    LAYER_ENCLOSURE_PREFIX, PORTS_PREFIX,
};
pub use process::{ContextRecord, ProcessEntry, ProcessKind};
pub use routing::{
    builtin_materializer, builtin_materializer_reference, materialize_polygons, route_spine,
    simplify_spine, Materializer, BUILTIN_MATERIALIZER,
};
pub use routing_graph::{
    graph_segments, make_net_global, plant_net_flag, point_on_segment, point_on_spine,
    relabel_net_flag, remove_net_flag, rename_net, set_tap_slice, slide_flags_on_segment,
    slide_segment, unused_net_name, Endpoint, GraphAnchor, GraphEdge, GraphSegment, NetGraph,
    TapAnchor,
};
pub use schematic::{
    canonical_global_terminal, default_sketch_width, global_of, is_ground_name, is_grounded,
    layout_shapes, Array, Coordinate, FacetTextOffsets, FlagAnchor, Instance, LayoutFacet, Mirror,
    Module, ModuleBody, ModuleBuilder, ModuleNet, NetFlag, Note, Placement, RelativePlacement,
    RouteGroup, SchematicFacet, Sketch, Terminal, TextOffsets,
};
pub use schematic_layout::{
    anchor_interface, orthogonal_route, schematic_from_layout, symbol_for, PORT_PITCH,
    SYMBOL_HEIGHT, SYMBOL_WIDTH,
};
pub use setting::Setting;
pub use simplify::simplify;
pub use symbol_placement::PortDomain;
pub use symbols::{
    clockwise_port_order, layout_symbol_mismatches, parse_svg, parse_svg_screen, PortAnchor, Shape,
    Symbol, SymbolError, SymbolLibrary, SymbolPort,
};
pub use tech::{
    Bias, BroadLayer, DerivedLayer, Hatch, LayerLevel, LayerMap, LayerSpec, LayerStack, LayerView,
    LayerViews, LogicalLayer, Material, Operation,
};
pub use transform::Transform;
