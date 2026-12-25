# Name index

Every one of the 1628 names the mirror requires, with its kind, its
[disposition](index.md) and its note. The site search indexes this page.

<!-- gen:name-index:start -->

*Generated from [`mirror.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/mirror.toml) by `just docs-gen`; do not edit by hand.*

| name | kind | status | note |
| --- | --- | --- | --- |
| `gdsfactory.AsymmetricCrossSection` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.CONF` | value | fully ported | gdsfactory9's global ``CONF`` as a permissive namespace gdsfactory10 never reads. |
| `gdsfactory.Component` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.ComponentAllAngle` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.ComponentBase` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.ComponentReference` | - | removed | gdsfactory10's placed reference is `Instance`; the old ComponentReference name is not carried |
| `gdsfactory.Constants` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.CrossSection` | class | fully ported | A cross-section: an ordered list of `((layer, datatype), min, max)` bands |
| `gdsfactory.DPin` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.DiffResult` | class | fully ported | A geometry comparison result (gdsfactory9's ``DiffResult``). |
| `gdsfactory.Instance` | class | fully ported | A reference placed in a component, returned by `add_ref` and `<<`: read |
| `gdsfactory.LayerDiff` | class | fully ported | One layer's difference (gdsfactory9's ``LayerDiff``). |
| `gdsfactory.LayerEnum` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.PATH` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.Path` | class | fully ported | A polyline, gdsfactory10's stand-in for gdsfactory9's ``Path``. |
| `gdsfactory.Pdk` | class | removed with an alternative | Use gf.Technology with a module-level TECH binding. |
| `gdsfactory.Pin` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.Port` | class | fully ported | A port, read-only: a component's or a placed reference's, in microns. |
| `gdsfactory.ProtoPin` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.Region` | - | removed | gdsfactory10 does not depend on klayout; there is no Region type |
| `gdsfactory.Schematic` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.SymmetricCrossSection` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory._cell.ComponentAllAngleFunc` | class | fully ported | Protocol for an all-angle cell factory, as gdsfactory9's. |
| `gdsfactory._cell.ComponentFunc` | class | fully ported | Protocol for a cell factory, as gdsfactory9's. |
| `gdsfactory._cell.ComponentParams` | value | fully ported | Parameter specification variable. |
| `gdsfactory._cell.cell` | function | semi-ported | removed: add_port_layers (gdsfactory10 has no netlist layer mapping; draw port markers with `add_pins` / `create_pin`), cache (the store is the cache), debug_names (gdsfactory10 names a cell <module>.<leaf>, not by its parameters), drop_params (gdsfactory10 keys an artifact by every declared parameter; dropping one would collapse distinct calls onto one artifact), info (set `component.info` in the cell body; gdsfactory10 keeps one place for a cell's info), layout_cache (the store is the cache), lvs_equivalent_ports (gdsfactory10 has no factory registry (kfactory's `kcl.factories`) to record it on), overwrite_existing (the store is the cache), schematic_function (gdsfactory10's schematic is a circuit file (`schematic=`), not a function), set_name (the store names a cell from its artifact; an unnamed cell has no gdsfactory10 meaning), set_settings (the store records every call's parameters as the component's settings), snap_ports (gdsfactory10 keeps exact port centres; snapping happens when GDS is written), with_module_name (gdsfactory10 already qualifies a cell name with its module) |
| `gdsfactory._cell.cell_with_module_name` | function | fully ported | gdsfactory9's `cell_with_module_name`; gdsfactory10's `cell` already qualifies. |
| `gdsfactory._cell.schematic_cell` | function | fully ported | gdsfactory9's `schematic_cell`; gdsfactory10 cannot realize a Python `Schematic` |
| `gdsfactory._cell.vcell` | function | fully ported | gdsfactory9's `vcell`; gdsfactory10 has no virtual references, so it is `cell` |
| `gdsfactory._deprecation.deprecate` | function | fully ported | Warn that `old_name` is deprecated, as gdsfactory9's. |
| `gdsfactory._kcl.clear_cache` | function | semi-ported |  |
| `gdsfactory._kcl.temporary_kcl` | function | semi-ported |  |
| `gdsfactory.add_padding` | function | fully ported | Add padding layers to a component, as gdsfactory9's. |
| `gdsfactory.add_padding.add_padding` | function | fully ported | Add padding layers to a component, as gdsfactory9's. |
| `gdsfactory.add_padding.add_padding_container` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_padding.add_padding_to_size` | function | fully ported | Grow a component to a size with padding layers, as gdsfactory9's. |
| `gdsfactory.add_padding.add_padding_to_size_container` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_padding.get_padding_points` | function | semi-ported |  |
| `gdsfactory.add_padding_container` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_padding_to_size` | function | fully ported | Grow a component to a size with padding layers, as gdsfactory9's. |
| `gdsfactory.add_pins` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``add_pins.py``. |
| `gdsfactory.add_pins.AddInstanceLabelFunction` | class | fully ported | Protocol for a per-instance label function. |
| `gdsfactory.add_pins.AddPinFunction` | class | fully ported | Protocol for a per-port pin function. |
| `gdsfactory.add_pins.AddPinPathFunction` | class | fully ported | Protocol for a pin-drawing function. |
| `gdsfactory.add_pins.AddPinsFunction` | class | fully ported | Protocol for a per-instance pin function. |
| `gdsfactory.add_pins.add_bbox` | function | fully ported | Add a bbox outline to a component, as gdsfactory9's. |
| `gdsfactory.add_pins.add_bbox_siepic` | function | fully ported | A copy of `component` without the port layers, plus a bbox, as gdsfactory9's. |
| `gdsfactory.add_pins.add_electrical_pins` | function | semi-ported | removed: pin_type (gdsfactory10's stored pin record is (name, ports) and no gdsfactory10 consumer reads a DC/RF tag; persisting it would add a store field for nothing to read) |
| `gdsfactory.add_pins.add_instance_label` | function | fully ported | Add a label at a reference in a component, as gdsfactory9's. |
| `gdsfactory.add_pins.add_outline` | function | fully ported | Add the device outline bbox on a layer, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pin_inside1nm` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pin_inside2um` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pin_path` | function | fully ported | Add a half-out path pin to a port, as gdsfactory9's (SiEPIC-compatible). |
| `gdsfactory.add_pins.add_pin_rectangle` | function | fully ported | Add a half-out rectangle pin to a port, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pin_rectangle_inside` | function | fully ported | Add a square pin towards the inside of a port, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pin_triangle` | function | fully ported | Add a triangle pin pointing out of a port, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pins` | function | fully ported | Add pin markers to a component's ports, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pins_and_outline` | function | semi-ported |  |
| `gdsfactory.add_pins.add_pins_center` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pins_container` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pins_inside1nm` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pins_inside2um` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pins_siepic` | function | fully ported | Add SiEPIC pins to a component, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pins_siepic_container` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pins_siepic_electrical` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_pins_siepic_optical` | function | fully ported | Add SiEPIC pins to a component, as gdsfactory9's. |
| `gdsfactory.add_pins.add_pins_triangle` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.add_pins.add_settings_label` | function | semi-ported |  |
| `gdsfactory.add_pins.get_pin_triangle_polygon_tip` | function | fully ported | The triangle polygon and tip for a port, as gdsfactory9's. |
| `gdsfactory.add_pins.nm` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.add_ports` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``add_ports.py``. |
| `gdsfactory.add_ports.add_ports_from_boxes` | function | fully ported | Add a port per marker box, as gdsfactory9's. |
| `gdsfactory.add_ports.add_ports_from_labels` | function | fully ported | Add a port at each label's position, as gdsfactory9's. |
| `gdsfactory.add_ports.add_ports_from_markers_center` | function | fully ported | Add a port at each marker's center, as gdsfactory9's. |
| `gdsfactory.add_ports.add_ports_from_markers_inside` | function | fully ported | Add a port inside each marker, as gdsfactory9's. |
| `gdsfactory.add_ports.add_ports_from_markers_square` | function | fully ported | Add a port at each square marker, as gdsfactory9's. |
| `gdsfactory.add_ports.add_ports_from_siepic_pins` | function | fully ported | Add a port at each SiEPIC pin path's center, as gdsfactory9's. |
| `gdsfactory.boolean` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``boolean.py``. |
| `gdsfactory.boolean.boolean` | function | fully ported | gdsfactory9's `boolean(a, b, operation="not", layer=…, layer1=…, |
| `gdsfactory.boolean.get_ref_shapes` | function | semi-ported |  |
| `gdsfactory.cell` | function | semi-ported | removed: add_port_layers (gdsfactory10 has no netlist layer mapping; draw port markers with `add_pins` / `create_pin`), cache (the store is the cache), debug_names (gdsfactory10 names a cell <module>.<leaf>, not by its parameters), drop_params (gdsfactory10 keys an artifact by every declared parameter; dropping one would collapse distinct calls onto one artifact), info (set `component.info` in the cell body; gdsfactory10 keeps one place for a cell's info), layout_cache (the store is the cache), lvs_equivalent_ports (gdsfactory10 has no factory registry (kfactory's `kcl.factories`) to record it on), overwrite_existing (the store is the cache), schematic_function (gdsfactory10's schematic is a circuit file (`schematic=`), not a function), set_name (the store names a cell from its artifact; an unnamed cell has no gdsfactory10 meaning), set_settings (the store records every call's parameters as the component's settings), snap_ports (gdsfactory10 keeps exact port centres; snapping happens when GDS is written), with_module_name (gdsfactory10 already qualifies a cell name with its module) |
| `gdsfactory.cell_with_module_name` | function | fully ported | gdsfactory9's `cell_with_module_name`; gdsfactory10's `cell` already qualifies. |
| `gdsfactory.clear_cache` | function | semi-ported |  |
| `gdsfactory.cli.Migration` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.app` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.diff` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.from_updk_command` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.gds_diff` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.install_git_diff` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.install_klayout_genericpdk` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.layermap_to_dataclass` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.merge_gds` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.show` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.version` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.watch` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.cli.write_cells` | - | removed | The `gdsf` command line for gdsfactory10 ships in a separate distribution |
| `gdsfactory.component.AddPortError` | class | fully ported | Raised when adding a port fails (gdsfactory9's ``AddPortError``). |
| `gdsfactory.component.Component` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.component.ComponentAllAngle` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.component.ComponentBase` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.component.ComponentReference` | - | removed | gdsfactory10's placed reference is `Instance`; the old ComponentReference name is not carried |
| `gdsfactory.component.Route` | class | fully ported | Special type indicating an unconstrained type. |
| `gdsfactory.component.boolean_and` | function | semi-ported | alternative: region1->component1, region2->component2 |
| `gdsfactory.component.boolean_not` | function | semi-ported | alternative: region1->component1, region2->component2 |
| `gdsfactory.component.boolean_operations` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.component.boolean_or` | function | semi-ported | alternative: region1->component1, region2->component2 |
| `gdsfactory.component.boolean_xor` | function | semi-ported | alternative: region1->component1, region2->component2 |
| `gdsfactory.component.cell_without_validator` | function | fully ported | gdsfactory9's `cell_without_validator`; forwards to `gdsfactory.cell`. |
| `gdsfactory.component.container` | function | fully ported | A new component holding a reference to `component`, as gdsfactory9's. |
| `gdsfactory.component.copy` | function | semi-ported |  |
| `gdsfactory.component.ensure_tuple_of_tuples` | function | fully ported | Points as a tuple of `(x, y)` tuples, as gdsfactory9's. |
| `gdsfactory.component.nets_to_connections` | function | fully ported | Merge a netlist's nets into a connections dict, as gdsfactory9's. |
| `gdsfactory.component.points_to_polygon` | function | semi-ported |  |
| `gdsfactory.component.size` | function | semi-ported |  |
| `gdsfactory.component_functions._alias.CellAlias` | class | review | needs a porting decision |
| `gdsfactory.component_functions._get_component.ComponentFallbackWarning` | class | review | needs a porting decision |
| `gdsfactory.component_functions._get_component.get_component` | function | fully ported | Resolve a cell factory and call it, returning its `Component`. |
| `gdsfactory.component_functions.analog` | value | fully ported | Analog component factories. |
| `gdsfactory.component_functions.analog.inductors.inductor` | function | fully ported | Create a 2-turn inductor. |
| `gdsfactory.component_functions.analog.inductors.spiral_inductor` | function | fully ported | Polygonal spiral inductor. |
| `gdsfactory.component_functions.analog.interdigital_capacitor.interdigital_capacitor` | function | fully ported | Generate an interdigital capacitor component with ports on both ends. |
| `gdsfactory.component_functions.analog.interdigitated_electrodes.interdigitated_electrodes` | function | fully ported | Interdigitated electrode pattern. |
| `gdsfactory.component_functions.analog.transformers.get_extended_layer_stack` | function | review | needs a porting decision |
| `gdsfactory.component_functions.analog.transformers.stacked_transformer` | function | fully ported | Stacked transformer. |
| `gdsfactory.component_functions.analog.transformers.symmetric_transformer` | function | fully ported | Symmetric (interleaved) transformer. |
| `gdsfactory.component_functions.analog.transformers.transformer_concentric_secondary` | function | fully ported | Single-turn octagonal coil, the secondary of transformer_concentric. |
| `gdsfactory.component_functions.analog.transformers.via3` | function | fully ported | Via connecting M3 <-> M4, mirroring via1/via2/viac's shape (0.7x0.7um squares, 1um enclosure, 2um pitch) but on VIA3_LAYER. |
| `gdsfactory.component_functions.bends` | value | fully ported | Bends component factories. |
| `gdsfactory.component_functions.bends.bend_circular.bend_circular` | function | fully ported | Returns a radial arc. |
| `gdsfactory.component_functions.bends.bend_circular.bend_circular_all_angle` | function | fully ported | Returns a radial arc. |
| `gdsfactory.component_functions.bends.bend_circular_heater.bend_circular_heater` | function | fully ported | Creates an arc of arclength `theta` starting at angle `start_angle`. |
| `gdsfactory.component_functions.bends.bend_euler.bend_euler` | function | fully ported | Regular degree euler bend. |
| `gdsfactory.component_functions.bends.bend_euler.bend_euler_all_angle` | function | fully ported | Regular degree euler bend. |
| `gdsfactory.component_functions.bends.bend_euler.bend_euler_s` | function | fully ported | Sbend made of 2 euler bends. |
| `gdsfactory.component_functions.bends.bend_modified_hermite.bend_modified_hermite` | function | fully ported | Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> . |
| `gdsfactory.component_functions.bends.bend_modified_hermite.bend_modified_hermite_all_angle` | function | fully ported | Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> . |
| `gdsfactory.component_functions.bends.bend_modified_hermite.bend_modified_hermite_s` | function | fully ported | Sbend made of 2 modified Hermite bends. |
| `gdsfactory.component_functions.bends.bend_s.bend_s` | function | fully ported | Return S bend with bezier curve. |
| `gdsfactory.component_functions.bends.bend_s.bend_s_offset` | function | fully ported | Return S bend made of two bends with a straight section. |
| `gdsfactory.component_functions.bends.bend_s.bezier` | function | fully ported | Returns Bezier bend. |
| `gdsfactory.component_functions.bends.bend_topic.bend_topic` | function | fully ported | Returns a regular degree Third Order Polynomial Interconnected Circular (TOPIC) bend component. |
| `gdsfactory.component_functions.bends.bend_topic.bend_topic_all_angle` | function | fully ported | Returns a Third Order Polynomial Interconnected Circular (TOPIC) bend component of arbitrary angle. |
| `gdsfactory.component_functions.bends.bend_topic.bend_topic_s` | function | fully ported | Sbend made of 2 topic bends. |
| `gdsfactory.component_functions.containers.add_fiber_array_optical_south_electrical_north.add_fiber_array_optical_south_electrical_north` | function | fully ported | Returns a fiber array with Optical gratings on South and Electrical pads on North. |
| `gdsfactory.component_functions.containers.add_termination.add_termination` | function | fully ported | Returns component with terminator on some ports. |
| `gdsfactory.component_functions.containers.add_trenches.add_trenches` | function | fully ported | Return inverted component with trenches. |
| `gdsfactory.component_functions.containers.array_component.array` | function | fully ported | Returns a Component containing a regular array of references. |
| `gdsfactory.component_functions.containers.array_hexagonal.array_hexagonal` | function | fully ported | Returns a hexagonal close-packed array of components. |
| `gdsfactory.component_functions.containers.array_polar.array_polar` | function | fully ported | Returns a polar/circular array of components. |
| `gdsfactory.component_functions.containers.copy_layers.copy_layers` | function | fully ported | Returns a component with the geometry copied in different layers. |
| `gdsfactory.component_functions.containers.extend_ports_list.extend_ports_list` | function | fully ported | Returns a component with an extension attached to a list of ports. |
| `gdsfactory.component_functions.containers.extension.extend_ports` | function | semi-ported | removed: extension_port_names (Connect a custom extension and expose its contacts with add_port.) |
| `gdsfactory.component_functions.containers.pack_doe.generate_doe` | function | fully ported | A DOE's components and their settings: `settings` zipped column-wise, or |
| `gdsfactory.component_functions.containers.pack_doe.pack_doe` | function | review | needs a porting decision |
| `gdsfactory.component_functions.containers.pack_doe.pack_doe_grid` | function | fully ported | Packs a component DOE (Design of Experiment) using grid. |
| `gdsfactory.component_functions.containers.splitter_chain.splitter_chain` | function | fully ported | Chain of splitters. |
| `gdsfactory.component_functions.containers.splitter_tree.splitter_tree` | function | fully ported | Tree of power splitters. |
| `gdsfactory.component_functions.couplers` | value | fully ported | Couplers component factories. |
| `gdsfactory.component_functions.couplers.coupler.coupler` | function | fully ported | Symmetric coupler. |
| `gdsfactory.component_functions.couplers.coupler.coupler_straight` | function | fully ported | Coupler_straight with two parallel straights. |
| `gdsfactory.component_functions.couplers.coupler.coupler_symmetric` | function | fully ported | Two coupled straights with bends. |
| `gdsfactory.component_functions.couplers.coupler90.coupler90` | function | fully ported | Straight coupled to a bend. |
| `gdsfactory.component_functions.couplers.coupler90bend.coupler90bend` | function | fully ported | Returns 2 coupled bends. |
| `gdsfactory.component_functions.couplers.coupler_adiabatic.coupler_adiabatic` | function | fully ported | Returns 50/50 adiabatic coupler. |
| `gdsfactory.component_functions.couplers.coupler_asymmetric.coupler_asymmetric` | function | fully ported | Bend coupled to straight waveguide. |
| `gdsfactory.component_functions.couplers.coupler_bent.coupler_bent` | function | fully ported | Returns Broadband SOI curved / straight directional coupler. |
| `gdsfactory.component_functions.couplers.coupler_bent.coupler_bent_half` | function | fully ported | Returns Broadband SOI curved / straight directional coupler. |
| `gdsfactory.component_functions.couplers.coupler_broadband.coupler_broadband` | function | fully ported | Returns broadband coupler component. |
| `gdsfactory.component_functions.couplers.coupler_full.coupler_full` | function | fully ported | Adiabatic Full coupler. |
| `gdsfactory.component_functions.couplers.coupler_pulley.coupler_pulley` | function | fully ported | Returns a disc or ring with a pulley-coupled waveguide. |
| `gdsfactory.component_functions.couplers.coupler_ring.coupler_ring` | function | fully ported | Coupler for ring. |
| `gdsfactory.component_functions.couplers.coupler_straight_asymmetric.coupler_straight_asymmetric` | function | fully ported | Coupler with two parallel straights of different widths. |
| `gdsfactory.component_functions.detectors` | value | fully ported | Detectors component factories. |
| `gdsfactory.component_functions.detectors.detector_ge.ge_detector_straight_si_contacts` | function | fully ported | Returns a straight Ge on Si detector with silicon contacts. |
| `gdsfactory.component_functions.dies` | value | fully ported | Dies component factories. |
| `gdsfactory.component_functions.dies.align.add_frame` | function | fully ported | Returns component with a frame around it. |
| `gdsfactory.component_functions.dies.align.align_wafer` | function | fully ported | Returns cross inside a frame to align wafer. |
| `gdsfactory.component_functions.dies.die.die` | function | fully ported | Returns die with optional markers marking the boundary of the die. |
| `gdsfactory.component_functions.dies.die_frame_with_pads.die_frame` | function | fully ported | Returns a rectangular die floorplan. |
| `gdsfactory.component_functions.dies.die_frame_with_pads.die_frame_phix` | function | fully ported | A die_frame with grating couplers and pads. |
| `gdsfactory.component_functions.dies.die_frame_with_pads.die_frame_phix_dc` | function | fully ported | A PHIX die frame with DC pads only. |
| `gdsfactory.component_functions.dies.die_frame_with_pads.die_frame_phix_rf` | function | fully ported | A PHIX die frame with DC and RF pads. |
| `gdsfactory.component_functions.dies.die_frame_with_pads.die_frame_rf` | function | fully ported | Returns a rectangular die floorplan sized for RF dies. |
| `gdsfactory.component_functions.dies.die_frame_with_pads.die_frame_with_pads` | function | fully ported | A die_frame with grating couplers and pads. |
| `gdsfactory.component_functions.dies.die_with_pads.die_with_pads` | function | fully ported | A die with grating couplers and pads. |
| `gdsfactory.component_functions.dies.seal_ring.seal_ring` | function | fully ported | Returns a continuous seal ring boundary at the chip/die. |
| `gdsfactory.component_functions.dies.seal_ring.seal_ring_segmented` | function | fully ported | Segmented Seal ring. |
| `gdsfactory.component_functions.dies.wafer.wafer` | function | fully ported | Returns complete wafer. Useful for mask aligner steps. |
| `gdsfactory.component_functions.edge_couplers` | value | fully ported | Edge couplers component factories. |
| `gdsfactory.component_functions.edge_couplers.edge_coupler_array.edge_coupler_array` | function | fully ported | Fiber array edge coupler based on an inverse taper. |
| `gdsfactory.component_functions.edge_couplers.edge_coupler_array.edge_coupler_array_with_loopback` | function | fully ported | Fiber array edge coupler. |
| `gdsfactory.component_functions.edge_couplers.edge_coupler_array.edge_coupler_silicon` | function | fully ported | Edge coupler for silicon photonics. |
| `gdsfactory.component_functions.filters` | value | fully ported | Filters component factories. |
| `gdsfactory.component_functions.filters.awg.awg` | function | fully ported | Returns an Arrayed Waveguide grating. |
| `gdsfactory.component_functions.filters.awg.free_propagation_region` | function | fully ported | Free propagation region. |
| `gdsfactory.component_functions.filters.dbr.dbr` | function | fully ported | Distributed Bragg Reflector. |
| `gdsfactory.component_functions.filters.dbr.dbr_cell` | function | fully ported | Distributed Bragg Reflector unit cell. |
| `gdsfactory.component_functions.filters.dbr_tapered.dbr_tapered` | function | fully ported | Distributed Bragg Reflector Cell class. |
| `gdsfactory.component_functions.filters.fiber.fiber` | function | fully ported | Returns a fiber. |
| `gdsfactory.component_functions.filters.fiber_array.fiber_array` | function | fully ported | Returns a fiber array. |
| `gdsfactory.component_functions.filters.loop_mirror.loop_mirror` | function | fully ported | Returns Sagnac loop_mirror. |
| `gdsfactory.component_functions.filters.mode_converter.mode_converter` | function | fully ported | Returns Mode converter from TE0 to TE1. |
| `gdsfactory.component_functions.filters.polarization_splitter_rotator.polarization_splitter_rotator` | function | fully ported | Returns polarization splitter rotator. |
| `gdsfactory.component_functions.filters.terminator.terminator` | function | fully ported | Returns doped taper to terminate waveguides. |
| `gdsfactory.component_functions.filters.terminator_spiral.terminator_spiral` | function | fully ported | Returns doped taper to terminate waveguides. |
| `gdsfactory.component_functions.grating_couplers` | value | fully ported | Grating couplers component factories. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_array.grating_coupler_array` | function | fully ported | Array of grating couplers. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_dual_pol.grating_coupler_dual_pol` | function | fully ported | 2 dimensional, dual polarization grating coupler. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_elliptical.grating_coupler_elliptical` | function | fully ported | Grating coupler with parametrization based on Lumerical FDTD simulation. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_elliptical_arbitrary.grating_coupler_elliptical_arbitrary` | function | fully ported | Grating coupler with parametrization based on Lumerical FDTD simulation. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_elliptical_arbitrary.grating_coupler_elliptical_uniform` | function | fully ported | Grating coupler with parametrization based on Lumerical FDTD simulation. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_elliptical_lumerical.grating_coupler_elliptical_lumerical` | function | fully ported | Returns a grating coupler from lumerical inverse design 3D optimization. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_elliptical_trenches.grating_coupler_elliptical_trenches` | function | fully ported | Returns Grating coupler with defined trenches. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_loss.grating_coupler_loss` | function | fully ported | Grating coupler test structure for de-embeding fiber array. |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_rectangular.grating_coupler_rectangular` | function | fully ported | Grating coupler with rectangular shapes (not elliptical). |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_rectangular_arbitrary.grating_coupler_rectangular_arbitrary` | function | fully ported | Grating coupler uniform with rectangular shape (not elliptical). |
| `gdsfactory.component_functions.grating_couplers.grating_coupler_tree.grating_coupler_tree` | function | fully ported | Array of straights connected with grating couplers. |
| `gdsfactory.component_functions.mems` | value | fully ported | Mems component factories. |
| `gdsfactory.component_functions.mems.anchored_flexure.anchored_flexure` | function | fully ported | Returns a flexure hinge between two pads. |
| `gdsfactory.component_functions.mems.bent_beam.bent_beam` | function | fully ported | Returns a V-shaped bent beam thermal actuator. |
| `gdsfactory.component_functions.mems.bolometer.bolometer` | function | fully ported | Returns a bolometer thermal detector. |
| `gdsfactory.component_functions.mems.cantilever.cantilever` | function | fully ported | Returns a simple cantilever beam with an anchor. |
| `gdsfactory.component_functions.mems.comb_drive.comb_drive` | function | fully ported | Returns a comb drive actuator with interdigitated fingers and folded springs. |
| `gdsfactory.component_functions.mems.doubly_clamped_beam.doubly_clamped_beam` | function | fully ported | Returns a doubly clamped beam fixed at both ends. |
| `gdsfactory.component_functions.mems.folded_spring.folded_spring` | function | fully ported | Returns a folded flexure spring (serpentine meander). |
| `gdsfactory.component_functions.mems.gear.gear` | function | fully ported | Returns a gear with simplified trapezoidal teeth. |
| `gdsfactory.component_functions.microfluidics` | value | fully ported | Microfluidics component factories. |
| `gdsfactory.component_functions.microfluidics.arrow_junction.arrow_junction` | function | fully ported | Returns a microfluidic arrow (Y) junction. |
| `gdsfactory.component_functions.microfluidics.h_junction.h_junction` | function | fully ported | Returns a microfluidic H-junction. |
| `gdsfactory.component_functions.microfluidics.meander_channel.meander_channel` | function | fully ported | Returns a microfluidic meander (serpentine) channel. |
| `gdsfactory.component_functions.microfluidics.t_junction.t_junction` | function | fully ported | Returns a microfluidic T-junction. |
| `gdsfactory.component_functions.mmis` | value | fully ported | Mmis component factories. |
| `gdsfactory.component_functions.mmis.mmi.mmi` | function | fully ported | Mxn MultiMode Interferometer (MMI). |
| `gdsfactory.component_functions.mmis.mmi1x2.mmi1x2` | function | fully ported | 1x2 MultiMode Interferometer (MMI). |
| `gdsfactory.component_functions.mmis.mmi1x2_with_sbend.mmi1x2_with_sbend` | function | fully ported | Returns 1x2 splitter for Cband. |
| `gdsfactory.component_functions.mmis.mmi1x2_with_sbend.mmi_widths` | function | fully ported | The `mmi1x2_with_sbend` core profile: gdsfactory9's cubic interpolation of |
| `gdsfactory.component_functions.mmis.mmi2x2.mmi2x2` | function | fully ported | Mmi 2x2. |
| `gdsfactory.component_functions.mmis.mmi2x2_with_sbend.mmi2x2_with_sbend` | function | fully ported | Returns mmi2x2 for Cband. |
| `gdsfactory.component_functions.mmis.mmi_90degree_hybrid.mmi_90degree_hybrid` | function | fully ported | 90 degree hybrid based on a 4x4 MMI. |
| `gdsfactory.component_functions.mmis.mmi_tapered.mmi_tapered` | function | fully ported | Mxn MultiMode Interferometer (MMI). |
| `gdsfactory.component_functions.mzis` | value | fully ported | Mzis component factories. |
| `gdsfactory.component_functions.mzis.mzi.mzi` | function | fully ported | Mzi. |
| `gdsfactory.component_functions.mzis.mzi_lattice.mzi_lattice` | function | fully ported | Mzi lattice filter. |
| `gdsfactory.component_functions.mzis.mzi_lattice.mzi_lattice_mmi` | function | fully ported | Mzi lattice filter, with MMI couplers. |
| `gdsfactory.component_functions.mzis.mzi_pads_center.mzi_pads_center` | function | fully ported | Return Mzi phase shifter with pads in the middle. |
| `gdsfactory.component_functions.mzis.mzit.mzit` | function | fully ported | Mzi tolerant to fabrication variations. |
| `gdsfactory.component_functions.mzis.mzit.mzit_lattice` | function | fully ported | Mzi fab tolerant lattice filter. |
| `gdsfactory.component_functions.pads` | value | fully ported | Pads component factories. |
| `gdsfactory.component_functions.pads.bump_pad.bump_pad` | function | fully ported | Returns rectangular pad with ports. |
| `gdsfactory.component_functions.pads.bump_pad.bump_pad_grid` | function | fully ported | Returns 2D array of bump pads. |
| `gdsfactory.component_functions.pads.pad.pad` | function | fully ported | Returns rectangular pad with ports. |
| `gdsfactory.component_functions.pads.pad.pad_array` | function | fully ported | Returns 2D array of pads. |
| `gdsfactory.component_functions.pads.pad_gsg.pad_gs` | function | fully ported | Returns a ground-signal pad. |
| `gdsfactory.component_functions.pads.pad_gsg.pad_gsg` | function | fully ported | Returns a ground-signal-ground pad with electrical pins. |
| `gdsfactory.component_functions.pads.pad_gsg.pad_gsg_short` | function | fully ported | Returns high speed GSG pads for calibrating the RF probes. |
| `gdsfactory.component_functions.pads.pads_shorted.pads_shorted` | function | fully ported | Returns a 1D array of shorted_pads. |
| `gdsfactory.component_functions.pads.rectangle_with_slits.rectangle_with_slits` | function | fully ported | Returns a rectangle with slits. |
| `gdsfactory.component_functions.pcms` | value | fully ported | Pcms component factories. |
| `gdsfactory.component_functions.pcms.alignment_mark_cross.alignment_mark_cross` | function | fully ported | Custom alignment cross mark for lithography alignment. |
| `gdsfactory.component_functions.pcms.cavity.cavity` | function | fully ported | Returns  cavity from a coupler and a mirror. |
| `gdsfactory.component_functions.pcms.cdsem_all.cdsem_all` | function | fully ported | Column with all optical PCMs. |
| `gdsfactory.component_functions.pcms.cdsem_bend180.cdsem_bend180` | function | fully ported | Returns CDSEM structures. |
| `gdsfactory.component_functions.pcms.cdsem_coupler.cdsem_coupler` | function | fully ported | Returns 2 coupled waveguides gap sweep. |
| `gdsfactory.component_functions.pcms.cdsem_straight.cdsem_straight` | function | fully ported | Returns straight waveguide lines width sweep. |
| `gdsfactory.component_functions.pcms.cdsem_straight_density.cdsem_straight_density` | function | fully ported | Returns sweep of dense straight lines. |
| `gdsfactory.component_functions.pcms.cdsem_straight_density.gaps` | value | fully ported | Built-in immutable sequence. |
| `gdsfactory.component_functions.pcms.cdsem_straight_density.widths` | value | fully ported | Built-in immutable sequence. |
| `gdsfactory.component_functions.pcms.cutback_2x2.bendu_double` | function | fully ported | Returns double bend. |
| `gdsfactory.component_functions.pcms.cutback_2x2.cutback_2x2` | function | fully ported | Returns a daisy chain of splitters for measuring their loss. |
| `gdsfactory.component_functions.pcms.cutback_2x2.straight_double` | function | fully ported | Returns double straight. |
| `gdsfactory.component_functions.pcms.cutback_bend.cutback_bend` | function | fully ported | We recommend using cutback_bend90 instead for a smaller footprint. |
| `gdsfactory.component_functions.pcms.cutback_bend.cutback_bend180` | function | fully ported | Returns cutback to measure u bend loss. |
| `gdsfactory.component_functions.pcms.cutback_bend.cutback_bend90` | function | fully ported | Returns bend90 cutback. |
| `gdsfactory.component_functions.pcms.cutback_bend.staircase` | function | fully ported | Returns staircase. |
| `gdsfactory.component_functions.pcms.cutback_component.cutback_component` | function | fully ported | Returns a daisy chain of components for measuring their loss. |
| `gdsfactory.component_functions.pcms.cutback_splitter.cutback_splitter` | function | fully ported | Returns a daisy chain of splitters for measuring their loss. |
| `gdsfactory.component_functions.pcms.greek_cross.greek_cross` | function | fully ported | Simple greek cross with via stacks at the endpoints. |
| `gdsfactory.component_functions.pcms.greek_cross.greek_cross_with_pads` | function | fully ported | A `greek_cross` under four probe pads, each pad wired to the cross by a |
| `gdsfactory.component_functions.pcms.litho_calipers.litho_calipers` | function | fully ported | Vernier caliper structure to test lithography alignment. |
| `gdsfactory.component_functions.pcms.litho_ruler.litho_ruler` | function | fully ported | Ruler structure for lithographic measurement. |
| `gdsfactory.component_functions.pcms.litho_steps.litho_steps` | function | fully ported | Positive + negative tone linewidth test. |
| `gdsfactory.component_functions.pcms.resistance_meander.resistance_meander` | function | fully ported | Return meander to test resistance. |
| `gdsfactory.component_functions.pcms.resistance_meander.resistance_meander_net` | function | fully ported | Returns the meander wire, without the pads. |
| `gdsfactory.component_functions.pcms.resistance_meander.resistance_meander_row` | function | fully ported | Returns a meander row with the corner square that joins it to the next row. |
| `gdsfactory.component_functions.pcms.resistance_sheet.resistance_sheet` | function | fully ported | Returns Sheet resistance. |
| `gdsfactory.component_functions.pcms.resolution_test_pattern.resolution_test_pattern` | function | fully ported | Radial Siemens star resolution test pattern. |
| `gdsfactory.component_functions.pcms.ruler.ruler` | function | fully ported | Ruler structure for lithographic measurement. |
| `gdsfactory.component_functions.pcms.vernier_scale.vernier_scale` | function | fully ported | Vernier scale for overlay measurement. |
| `gdsfactory.component_functions.pcms.verniers.verniers` | function | fully ported | Returns a component with verniers. |
| `gdsfactory.component_functions.pcms.version_stamp.pixel` | function | fully ported | Returns a square pixel, the building block of the QR code. |
| `gdsfactory.component_functions.pcms.version_stamp.qrcode` | function | fully ported | Returns QRCode. |
| `gdsfactory.component_functions.pcms.version_stamp.version_stamp` | function | fully ported | Component with module version and date. |
| `gdsfactory.component_functions.quantum` | value | fully ported | Quantum component factories. |
| `gdsfactory.component_functions.quantum.coupler_capacitive.coupler_capacitive` | function | fully ported | Creates a capacitive coupler for quantum circuits. |
| `gdsfactory.component_functions.quantum.coupler_capacitive.coupler_interdigital` | function | fully ported | Creates an interdigital capacitive coupler. |
| `gdsfactory.component_functions.quantum.coupler_capacitive.coupler_tunable` | function | fully ported | Creates a tunable capacitive coupler with voltage control. |
| `gdsfactory.component_functions.quantum.flux_qubit.flux_qubit` | function | fully ported | Creates a flux qubit (persistent current qubit). |
| `gdsfactory.component_functions.quantum.flux_qubit.flux_qubit_asymmetric` | function | fully ported | Creates an asymmetric flux qubit for reduced flux noise sensitivity. |
| `gdsfactory.component_functions.quantum.resonator.resonator_cpw` | function | fully ported | Creates a half-wave coplanar waveguide (CPW) resonator. |
| `gdsfactory.component_functions.quantum.resonator.resonator_lumped` | function | fully ported | Creates a lumped element resonator: an interdigital capacitor in series with a meander inductor. |
| `gdsfactory.component_functions.quantum.resonator.resonator_quarter_wave` | function | fully ported | Creates a quarter-wave coplanar waveguide resonator. |
| `gdsfactory.component_functions.quantum.transmon.transmon` | function | fully ported | Creates a transmon qubit with Josephson junction. |
| `gdsfactory.component_functions.quantum.transmon.transmon_circular` | function | fully ported | Creates a circular transmon qubit with Josephson junction. |
| `gdsfactory.component_functions.rings` | value | fully ported | Rings component factories. |
| `gdsfactory.component_functions.rings.disk.disk` | function | fully ported | Disk Resonator. |
| `gdsfactory.component_functions.rings.disk.disk_heater` | function | fully ported | Disk Resonator with top metal heater. |
| `gdsfactory.component_functions.rings.ring.ring` | function | fully ported | Returns a ring. |
| `gdsfactory.component_functions.rings.ring_crow.ring_asymmetric` | function | fully ported | An asymmetric ring with straight waveguides between the bends. |
| `gdsfactory.component_functions.rings.ring_crow.ring_crow` | function | fully ported | Coupled ring resonators. |
| `gdsfactory.component_functions.rings.ring_crow_couplers.ring_crow_couplers` | function | fully ported | Coupled ring resonators with coupler components between gaps. |
| `gdsfactory.component_functions.rings.ring_double.ring_double` | function | fully ported | Returns a double bus ring. |
| `gdsfactory.component_functions.rings.ring_double_bend_coupler.ring_double_bend_coupler` | function | fully ported | Returns ring with double curved couplers. |
| `gdsfactory.component_functions.rings.ring_heater.ring_double_heater` | function | fully ported | Returns a double bus ring with heater on top. |
| `gdsfactory.component_functions.rings.ring_pn.ring_double_pn` | function | fully ported | Returns add-drop pn ring with optional doped heater. |
| `gdsfactory.component_functions.rings.ring_pn.ring_single_pn` | function | fully ported | Returns single pn ring with optional doped heater. |
| `gdsfactory.component_functions.rings.ring_single.ring_single` | function | fully ported | Returns a single ring resonator with a directional coupler. |
| `gdsfactory.component_functions.rings.ring_single_array.ring_single_array` | function | fully ported | Ring of single bus connected with straights. |
| `gdsfactory.component_functions.rings.ring_single_bend_coupler.coupler_bend` | function | fully ported | Compact curved coupler with bezier escape. |
| `gdsfactory.component_functions.rings.ring_single_bend_coupler.coupler_ring_bend` | function | fully ported | Two back-to-back coupler_bend. |
| `gdsfactory.component_functions.rings.ring_single_bend_coupler.ring_single_bend_coupler` | function | fully ported | Returns ring with curved coupler. |
| `gdsfactory.component_functions.rings.ring_single_dut.ring_single_dut` | function | fully ported | Single bus ring made of two couplers (ct: top, cb: bottom) connected. |
| `gdsfactory.component_functions.shapes` | value | fully ported | Shapes component factories. |
| `gdsfactory.component_functions.shapes.C.C` | function | fully ported | C geometry with ports on both ends. |
| `gdsfactory.component_functions.shapes.L.L` | function | fully ported | Generates an 'L' geometry with ports on both ends. |
| `gdsfactory.component_functions.shapes.bbox.bbox` | function | fully ported | Returns bounding box rectangle from coordinates. |
| `gdsfactory.component_functions.shapes.bbox.bbox_to_points` | function | fully ported | Returns bounding box rectangle with offsets. |
| `gdsfactory.component_functions.shapes.circle.circle` | function | fully ported | Generate a circle geometry. |
| `gdsfactory.component_functions.shapes.circle_wave.circle_wave` | function | fully ported | Returns a circle with a sinusoidal boundary variation. |
| `gdsfactory.component_functions.shapes.compass.compass` | function | fully ported | Rectangle with ports on each edge (north, south, east, and west). |
| `gdsfactory.component_functions.shapes.cross.cross` | function | fully ported | Returns a cross from two rectangles of length and width. |
| `gdsfactory.component_functions.shapes.dash.dash` | function | fully ported | Returns a dash shape with Bezier-curved tapered tips. |
| `gdsfactory.component_functions.shapes.ellipse.ellipse` | function | fully ported | Returns ellipse component. |
| `gdsfactory.component_functions.shapes.fiducial_squares.fiducial_squares` | function | fully ported | Returns fiducials with two squares. |
| `gdsfactory.component_functions.shapes.fractal.fractal` | function | fully ported | Returns a fractal pattern. |
| `gdsfactory.component_functions.shapes.nxn.nxn` | function | fully ported | Returns a nxn component with nxn ports (west, east, north, south). |
| `gdsfactory.component_functions.shapes.pie_arc.pie_arc` | function | fully ported | Returns a pie-shaped arc (sector/wedge), centered at origin. |
| `gdsfactory.component_functions.shapes.rect_su_shape.rect_su_shape` | function | fully ported | Returns a rectangular S- or U-shaped routing structure. |
| `gdsfactory.component_functions.shapes.rect_taper.rect_taper` | function | fully ported | Returns a rectangle connected to a linear taper. |
| `gdsfactory.component_functions.shapes.rectangle.rectangle` | function | fully ported | Returns a rectangle. |
| `gdsfactory.component_functions.shapes.rectangle.rectangles` | function | fully ported | Returns overimposed rectangles. |
| `gdsfactory.component_functions.shapes.regular_polygon.regular_polygon` | function | fully ported | Returns a regular N-sided polygon, with ports on each edge. |
| `gdsfactory.component_functions.shapes.rounded_rectangle.rounded_rectangle` | function | fully ported | Returns a rectangle with rounded corners, centered at origin. |
| `gdsfactory.component_functions.shapes.star.star` | function | fully ported | Returns a star shape with alternating inner and outer radii. |
| `gdsfactory.component_functions.shapes.torus.torus` | function | fully ported | Returns a torus (annular sector / ring sector) centered at origin. |
| `gdsfactory.component_functions.shapes.torus_wave.torus_wave` | function | fully ported | Returns a torus (full ring) with sinusoidal boundary modulation. |
| `gdsfactory.component_functions.shapes.triangles.triangle` | function | fully ported | Return triangle. |
| `gdsfactory.component_functions.shapes.triangles.triangle2` | function | fully ported | Return 2 triangles (bot, top). |
| `gdsfactory.component_functions.shapes.triangles.triangle4` | function | fully ported | Return 4 triangles. |
| `gdsfactory.component_functions.spirals` | value | fully ported | Spirals component factories. |
| `gdsfactory.component_functions.spirals.delay_snake.delay_snake` | function | fully ported | Returns Snake with a starting bend and 180 bends. |
| `gdsfactory.component_functions.spirals.delay_snake2.delay_snake2` | function | fully ported | Returns Snake with a starting straight and 180 bends. |
| `gdsfactory.component_functions.spirals.delay_snake_sbend.delay_snake_sbend` | function | fully ported | Returns compact Snake with sbend in the middle. |
| `gdsfactory.component_functions.spirals.spiral.spiral` | function | fully ported | Returns a spiral double (spiral in, and then out). |
| `gdsfactory.component_functions.spirals.spiral_archimedes.spiral_archimedes` | function | fully ported | Returns an Archimedes spiral: r = (separation + width) / (2 * pi) * theta. |
| `gdsfactory.component_functions.spirals.spiral_double.spiral_double` | function | fully ported | Returns a spiral double (spiral in, and then out). |
| `gdsfactory.component_functions.spirals.spiral_fermat.spiral_fermat` | function | fully ported | Returns a Fermat spiral: r = a * sqrt(theta). |
| `gdsfactory.component_functions.spirals.spiral_heater.spiral_racetrack` | function | fully ported | Returns Racetrack-Spiral. |
| `gdsfactory.component_functions.spirals.spiral_heater.spiral_racetrack_fixed_length` | function | fully ported | Returns Racetrack-Spiral with a specified total length. |
| `gdsfactory.component_functions.spirals.spiral_heater.spiral_racetrack_heater_doped` | function | fully ported | Returns spiral racetrack with a heater between the loops. |
| `gdsfactory.component_functions.spirals.spiral_heater.spiral_racetrack_heater_metal` | function | fully ported | Returns spiral racetrack with a heater above. |
| `gdsfactory.component_functions.spirals.spiral_inductor.spiral_inductor` | function | fully ported | Polygonal spiral inductor. |
| `gdsfactory.component_functions.spirals.spiral_logarithmic.spiral_logarithmic` | function | fully ported | Returns a logarithmic spiral: r = a * exp(b * theta). |
| `gdsfactory.component_functions.spirals.spiral_rectangular.spiral_rectangular` | function | fully ported | Returns a rectangular/Manhattan spiral as a polygon. |
| `gdsfactory.component_functions.superconductors` | value | fully ported | Superconductors component factories. |
| `gdsfactory.component_functions.superconductors.hline.hline` | function | fully ported | Creates a horizontal straight line component with ports on east and west sides. |
| `gdsfactory.component_functions.superconductors.optimal_90deg.optimal_90deg` | function | fully ported | Returns optimally-rounded 90 degree bend that is sharp on the outer corner. |
| `gdsfactory.component_functions.superconductors.optimal_hairpin.optimal_hairpin` | function | fully ported | Returns an optimally-rounded hairpin geometry, with a 180 degree turn. |
| `gdsfactory.component_functions.superconductors.optimal_step.optimal_step` | function | fully ported | Returns an optimally-rounded step geometry. |
| `gdsfactory.component_functions.superconductors.snspd.snspd` | function | fully ported | Creates an optimally-rounded SNSPD. |
| `gdsfactory.component_functions.superconductors.ytron.ytron_round` | function | fully ported | Ytron structure for superconducting nanowires. |
| `gdsfactory.component_functions.tapers` | value | fully ported | Tapers component factories. |
| `gdsfactory.component_functions.tapers.ramp.ramp` | function | fully ported | Return a ramp component. |
| `gdsfactory.component_functions.tapers.taper.taper` | function | fully ported | Linear taper, which tapers only the main cross section section. |
| `gdsfactory.component_functions.tapers.taper.taper_nc_sc` | function | fully ported | Taper from nitride to strip. |
| `gdsfactory.component_functions.tapers.taper.taper_sc_nc` | function | fully ported | Taper from strip to nitride. |
| `gdsfactory.component_functions.tapers.taper.taper_strip_to_ridge` | function | fully ported | Linear taper from strip to rib. |
| `gdsfactory.component_functions.tapers.taper.taper_strip_to_ridge_trenches` | function | fully ported | Defines taper using trenches to define the etch. |
| `gdsfactory.component_functions.tapers.taper_adiabatic.taper_adiabatic` | function | fully ported | Returns a straight adiabatic_taper from an effective index callable. |
| `gdsfactory.component_functions.tapers.taper_cross_section.taper_cross_section` | function | fully ported | Returns taper transition between cross_section1 and cross_section2. |
| `gdsfactory.component_functions.tapers.taper_from_csv.taper_from_csv` | function | fully ported | Returns taper from CSV file. |
| `gdsfactory.component_functions.tapers.taper_hecken.taper_hecken` | function | fully ported | Creates a Hecken-tapered microstrip. |
| `gdsfactory.component_functions.tapers.taper_meander.taper_meander` | function | fully ported | Create a meander from arrays of x-positions and widths. |
| `gdsfactory.component_functions.tapers.taper_parabolic.taper_parabolic` | function | fully ported | Returns a parabolic_taper. |
| `gdsfactory.component_functions.texts` | value | fully ported | Texts component factories. |
| `gdsfactory.component_functions.texts.text.text` | function | fully ported | Text shapes. |
| `gdsfactory.component_functions.texts.text.text_klayout` | function | review | needs a porting decision |
| `gdsfactory.component_functions.texts.text.text_lines` | function | fully ported | Returns a Component from a text lines. |
| `gdsfactory.component_functions.texts.text_freetype.text_freetype` | function | fully ported | Returns text Component. |
| `gdsfactory.component_functions.texts.text_rectangular.text_rectangular` | function | fully ported | Pixel based font, guaranteed to be manhattan, without acute angles. |
| `gdsfactory.component_functions.texts.text_rectangular.text_rectangular_multi_layer` | function | fully ported | Returns rectangular text in different layers. |
| `gdsfactory.component_functions.texts.text_rectangular_font.character_a` | value | review | needs a porting decision |
| `gdsfactory.component_functions.texts.text_rectangular_font.pixel_array` | function | fully ported | Returns a pixel component from a string representing the pixels. |
| `gdsfactory.component_functions.texts.text_rectangular_font.rectangular_font` | function | fully ported | The pixel table as `{character: [row, ...]}`, rows top to bottom. |
| `gdsfactory.component_functions.vias` | value | fully ported | Vias component factories. |
| `gdsfactory.component_functions.vias.via.via` | function | fully ported | Rectangular via. |
| `gdsfactory.component_functions.vias.via.via_circular` | function | fully ported | Circular via. |
| `gdsfactory.component_functions.vias.via_chain.via_chain` | function | fully ported | Via chain to extract via resistance. |
| `gdsfactory.component_functions.vias.via_corner.via_corner` | function | fully ported | Returns Corner via. |
| `gdsfactory.component_functions.vias.via_stack.via_stack` | function | fully ported | Rectangular via array stack. |
| `gdsfactory.component_functions.vias.via_stack.via_stack_corner45` | function | fully ported | Rectangular via array stack at a 45 degree angle. |
| `gdsfactory.component_functions.vias.via_stack.via_stack_corner45_extended` | function | fully ported | Rectangular via array stack at a 45 degree angle. |
| `gdsfactory.component_functions.vias.via_stack_with_offset.via_stack_with_offset` | function | fully ported | Rectangular layer transition with offset between layers. |
| `gdsfactory.component_functions.waveguides` | value | fully ported | Waveguides component factories. |
| `gdsfactory.component_functions.waveguides.crossing_waveguide.crossing` | function | fully ported | Waveguide crossing. |
| `gdsfactory.component_functions.waveguides.crossing_waveguide.crossing45` | function | fully ported | Returns 45deg crossing with bends. |
| `gdsfactory.component_functions.waveguides.crossing_waveguide.crossing_arm` | function | fully ported | Returns crossing arm. |
| `gdsfactory.component_functions.waveguides.crossing_waveguide.crossing_etched` | function | fully ported | Waveguide crossing. |
| `gdsfactory.component_functions.waveguides.crossing_waveguide.crossing_linear_taper` | function | fully ported | Returns Crossing based on a taper. |
| `gdsfactory.component_functions.waveguides.straight.straight` | function | fully ported | Returns a Straight waveguide. |
| `gdsfactory.component_functions.waveguides.straight.straight_all_angle` | function | fully ported | Returns a Straight waveguide with offgrid ports. |
| `gdsfactory.component_functions.waveguides.straight.straight_array` | function | fully ported | Array of straights connected with grating couplers. |
| `gdsfactory.component_functions.waveguides.straight.wire_straight` | function | fully ported | Returns a Straight waveguide. |
| `gdsfactory.component_functions.waveguides.straight_heater_doped.straight_heater_doped_rib` | function | fully ported | Returns a doped thermal phase shifter. |
| `gdsfactory.component_functions.waveguides.straight_heater_doped.straight_heater_doped_strip` | function | fully ported | Top view. |
| `gdsfactory.component_functions.waveguides.straight_heater_meander.straight_heater_meander` | function | fully ported | Returns a meander based heater. |
| `gdsfactory.component_functions.waveguides.straight_heater_meander_doped.straight_heater_meander_doped` | function | fully ported | Returns a meander based heater. |
| `gdsfactory.component_functions.waveguides.straight_heater_metal.straight_heater_metal_simple` | function | fully ported | Returns a thermal phase shifter that has properly fixed electrical connectivity to extract a suitable electrical netlist and models. |
| `gdsfactory.component_functions.waveguides.straight_heater_metal.straight_heater_metal_undercut` | function | fully ported | Returns a thermal phase shifter. |
| `gdsfactory.component_functions.waveguides.straight_piecewise.straight_piecewise` | function | fully ported | Create a component with a piecewise-defined straight waveguide. |
| `gdsfactory.component_functions.waveguides.straight_pin.straight_pin` | function | fully ported | Returns rib waveguide with doping and via_stacks used for PN and PIN modulators. |
| `gdsfactory.component_functions.waveguides.straight_pin_slot.straight_pin_slot` | function | fully ported | Returns a PIN straight waveguide with slotted via. |
| `gdsfactory.component_functions.waveguides.wire.wire_corner` | function | fully ported | Returns 45 degrees electrical corner wire. |
| `gdsfactory.component_functions.waveguides.wire.wire_corner45` | function | fully ported | Returns 90 degrees electrical corner wire. |
| `gdsfactory.component_functions.waveguides.wire.wire_corner45_straight` | function | fully ported | Returns 45 degrees wire straight ends. |
| `gdsfactory.component_functions.waveguides.wire.wire_corner_sections` | function | fully ported | Returns 90 degrees electrical corner wire, where all cross_section sections properly represented. |
| `gdsfactory.component_layout.parse_coordinate` | function | fully ported | Translate a list, tuple or `Port` to an `(x, y)` coordinate, as gdsfactory9's. |
| `gdsfactory.component_layout.parse_move` | function | fully ported | A move's `(dx, dy)`, as gdsfactory9's. |
| `gdsfactory.component_layout.pprint_ports` | function | fully ported | Print the ports as a table, as gdsfactory9's. |
| `gdsfactory.component_layout.reflect_points` | function | fully ported | Reflect points across the line `p1`-`p2`, as |
| `gdsfactory.component_layout.rotate_points` | function | fully ported | Rotate points around `center`, as `gf.component_layout.rotate_points`. |
| `gdsfactory.components.analog.inductors.inductor` | function | fully ported | Create a 2-turn inductor. |
| `gdsfactory.components.analog.inductors.spiral_inductor` | function | fully ported | Polygonal spiral inductor. |
| `gdsfactory.components.analog.interdigital_capacitor.interdigital_capacitor` | function | fully ported | Generate an interdigital capacitor component with ports on both ends. |
| `gdsfactory.components.analog.interdigitated_electrodes.interdigitated_electrodes` | function | fully ported | Interdigitated electrode pattern. |
| `gdsfactory.components.analog.transformers.stacked_transformer` | function | fully ported | Stacked transformer. |
| `gdsfactory.components.analog.transformers.symmetric_transformer` | function | fully ported | Symmetric (interleaved) transformer. |
| `gdsfactory.components.analog.transformers.transformer_concentric_secondary` | function | fully ported | Single-turn octagonal coil, the secondary of transformer_concentric. |
| `gdsfactory.components.analog.transformers.via3` | function | fully ported | Via connecting M3 <-> M4, mirroring via1/via2/viac's shape (0.7x0.7um squares, 1um enclosure, 2um pitch) but on VIA3_LAYER. |
| `gdsfactory.components.bends` | value | fully ported | Bends component factories. |
| `gdsfactory.components.bends.bend_circular.bend_circular` | function | fully ported | Returns a radial arc. |
| `gdsfactory.components.bends.bend_circular.bend_circular180` | function | fully ported | `bend_circular` turned half round. |
| `gdsfactory.components.bends.bend_circular.bend_circular_all_angle` | function | fully ported | Returns a radial arc. |
| `gdsfactory.components.bends.bend_circular_heater.bend_circular_heater` | function | fully ported | Creates an arc of arclength `theta` starting at angle `start_angle`. |
| `gdsfactory.components.bends.bend_euler.bend_euler` | function | fully ported | Regular degree euler bend. |
| `gdsfactory.components.bends.bend_euler.bend_euler180` | function | fully ported | `bend_euler` turned half round. |
| `gdsfactory.components.bends.bend_euler.bend_euler_all_angle` | function | fully ported | Regular degree euler bend. |
| `gdsfactory.components.bends.bend_euler.bend_euler_s` | function | fully ported | Sbend made of 2 euler bends. |
| `gdsfactory.components.bends.bend_modified_hermite.bend_modified_hermite` | function | fully ported | Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> . |
| `gdsfactory.components.bends.bend_modified_hermite.bend_modified_hermite180` | function | fully ported | `bend_modified_hermite` through 180 degrees. |
| `gdsfactory.components.bends.bend_modified_hermite.bend_modified_hermite_all_angle` | function | fully ported | Modified Hermite curve, described in "Low-Loss Silicon Nitride Bent Waveguides at O-Band with Modified Hermite Curves", Donghao Li et al, <https://www.mdpi.com/2304-6732/13/2/175> . |
| `gdsfactory.components.bends.bend_modified_hermite.bend_modified_hermite_s` | function | fully ported | Sbend made of 2 modified Hermite bends. |
| `gdsfactory.components.bends.bend_s.bend_s` | function | fully ported | Return S bend with bezier curve. |
| `gdsfactory.components.bends.bend_s.bend_s_offset` | function | fully ported | Return S bend made of two bends with a straight section. |
| `gdsfactory.components.bends.bend_s.bezier` | function | fully ported | Returns Bezier bend. |
| `gdsfactory.components.bends.bend_topic.bend_topic` | function | fully ported | Returns a regular degree Third Order Polynomial Interconnected Circular (TOPIC) bend component. |
| `gdsfactory.components.bends.bend_topic.bend_topic180` | function | fully ported | `bend_topic` turned half round (gdsfactory9's `bend_topic180`). |
| `gdsfactory.components.bends.bend_topic.bend_topic_all_angle` | function | fully ported | Returns a Third Order Polynomial Interconnected Circular (TOPIC) bend component of arbitrary angle. |
| `gdsfactory.components.bends.bend_topic.bend_topic_s` | function | fully ported | Sbend made of 2 topic bends. |
| `gdsfactory.components.containers.add_fiber_array_optical_south_electrical_north.add_fiber_array_optical_south_electrical_north` | function | fully ported | Returns a fiber array with Optical gratings on South and Electrical pads on North. |
| `gdsfactory.components.containers.add_termination.add_termination` | function | fully ported | Returns component with terminator on some ports. |
| `gdsfactory.components.containers.add_termination.taper_terminator` | function | fully ported | A `taper` ending at `0.1`, as gdsfactory9's `taper_terminator`. |
| `gdsfactory.components.containers.add_trenches.add_trenches` | function | fully ported | Return inverted component with trenches. |
| `gdsfactory.components.containers.add_trenches.add_trenches90` | function | fully ported | `add_trenches` on a `bend_euler` with no trench top or left and a full |
| `gdsfactory.components.containers.array_component` | value | fully ported |  |
| `gdsfactory.components.containers.array_component.array` | function | fully ported | Returns a Component containing a regular array of references. |
| `gdsfactory.components.containers.array_hexagonal.array_hexagonal` | function | fully ported | Returns a hexagonal close-packed array of components. |
| `gdsfactory.components.containers.array_polar.array_polar` | function | fully ported | Returns a polar/circular array of components. |
| `gdsfactory.components.containers.component_sequence.SequenceGenerator` | class | fully ported | gdsfactory9's sequence generator: a start, a repeated middle and an end. |
| `gdsfactory.components.containers.component_sequence.component_sequence` | function | fully ported | A cascade of the components a sequence string spells, connected in order. |
| `gdsfactory.components.containers.component_sequence.parse_component_name` | function | fully ported | A symbol, and whether it is prefixed with `!` (mirror it). |
| `gdsfactory.components.containers.copy_layers.copy_layers` | function | fully ported | Returns a component with the geometry copied in different layers. |
| `gdsfactory.components.containers.extend_ports_list.extend_ports_list` | function | fully ported | Returns a component with an extension attached to a list of ports. |
| `gdsfactory.components.containers.extension` | value | fully ported |  |
| `gdsfactory.components.containers.extension.DEG2RAD` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.components.containers.extension.extend_ports` | function | semi-ported | removed: extension_port_names (Connect a custom extension and expose its contacts with add_port.) |
| `gdsfactory.components.containers.extension.line` | function | fully ported | The four corners of the `width`-wide rectangle spanning `p_start` to |
| `gdsfactory.components.containers.extension.move_polar_rad_copy` | function | fully ported | Returns the points of a position (pos) with angle, shifted by length. |
| `gdsfactory.components.containers.pack_doe.pack_doe` | function | review | needs a porting decision |
| `gdsfactory.components.containers.pack_doe.pack_doe_grid` | function | fully ported | Packs a component DOE (Design of Experiment) using grid. |
| `gdsfactory.components.containers.splitter_chain.splitter_chain` | function | fully ported | Chain of splitters. |
| `gdsfactory.components.containers.splitter_tree.mzi1x2_2x2_heater` | function | fully ported | A `mzi` with an `mmi1x2` splitter, an `mmi2x2` combiner and a |
| `gdsfactory.components.containers.splitter_tree.splitter_tree` | function | fully ported | Tree of power splitters. |
| `gdsfactory.components.containers.splitter_tree.switch_tree` | function | fully ported | gdsfactory9's `switch_tree`: a `splitter_tree` of `mzi1x2_2x2_heater`s at |
| `gdsfactory.components.couplers` | value | fully ported | Couplers component factories. |
| `gdsfactory.components.couplers.coupler.coupler` | function | fully ported | Symmetric coupler. |
| `gdsfactory.components.couplers.coupler.coupler_straight` | function | fully ported | Coupler_straight with two parallel straights. |
| `gdsfactory.components.couplers.coupler.coupler_symmetric` | function | fully ported | Two coupled straights with bends. |
| `gdsfactory.components.couplers.coupler90.coupler90` | function | fully ported | Straight coupled to a bend. |
| `gdsfactory.components.couplers.coupler90.coupler90circular` | function | fully ported | `coupler90` with a circular bend. |
| `gdsfactory.components.couplers.coupler90bend.coupler90bend` | function | fully ported | Returns 2 coupled bends. |
| `gdsfactory.components.couplers.coupler_adiabatic.coupler_adiabatic` | function | fully ported | Returns 50/50 adiabatic coupler. |
| `gdsfactory.components.couplers.coupler_asymmetric.coupler_asymmetric` | function | fully ported | Bend coupled to straight waveguide. |
| `gdsfactory.components.couplers.coupler_bent.coupler_bent` | function | fully ported | Returns Broadband SOI curved / straight directional coupler. |
| `gdsfactory.components.couplers.coupler_bent.coupler_bent_half` | function | fully ported | Returns Broadband SOI curved / straight directional coupler. |
| `gdsfactory.components.couplers.coupler_broadband.coupler_broadband` | function | fully ported | Returns broadband coupler component. |
| `gdsfactory.components.couplers.coupler_full.coupler_full` | function | fully ported | Adiabatic Full coupler. |
| `gdsfactory.components.couplers.coupler_pulley.coupler_pulley` | function | fully ported | Returns a disc or ring with a pulley-coupled waveguide. |
| `gdsfactory.components.couplers.coupler_ring.coupler_ring` | function | fully ported | Coupler for ring. |
| `gdsfactory.components.couplers.coupler_straight_asymmetric.coupler_straight_asymmetric` | function | fully ported | Coupler with two parallel straights of different widths. |
| `gdsfactory.components.detectors.detector_ge.ge_detector_straight_si_contacts` | function | fully ported | Returns a straight Ge on Si detector with silicon contacts. |
| `gdsfactory.components.dies` | value | fully ported | Dies component factories. |
| `gdsfactory.components.dies.align.add_frame` | function | fully ported | Returns component with a frame around it. |
| `gdsfactory.components.dies.align.align_wafer` | function | fully ported | Returns cross inside a frame to align wafer. |
| `gdsfactory.components.dies.die.die` | function | fully ported | Returns die with optional markers marking the boundary of the die. |
| `gdsfactory.components.dies.die_frame_with_pads.die_frame` | function | fully ported | Returns a rectangular die floorplan. |
| `gdsfactory.components.dies.die_frame_with_pads.die_frame_phix` | function | fully ported | A die_frame with grating couplers and pads. |
| `gdsfactory.components.dies.die_frame_with_pads.die_frame_phix_dc` | function | fully ported | A PHIX die frame with DC pads only. |
| `gdsfactory.components.dies.die_frame_with_pads.die_frame_phix_rf` | function | fully ported | A PHIX die frame with DC and RF pads. |
| `gdsfactory.components.dies.die_frame_with_pads.die_frame_rf` | function | fully ported | Returns a rectangular die floorplan sized for RF dies. |
| `gdsfactory.components.dies.die_frame_with_pads.die_frame_with_pads` | function | fully ported | A die_frame with grating couplers and pads. |
| `gdsfactory.components.dies.die_with_pads.die_with_pads` | function | fully ported | A die with grating couplers and pads. |
| `gdsfactory.components.dies.seal_ring.seal_ring` | function | fully ported | Returns a continuous seal ring boundary at the chip/die. |
| `gdsfactory.components.dies.seal_ring.seal_ring_segmented` | function | fully ported | Segmented Seal ring. |
| `gdsfactory.components.dies.wafer.wafer` | function | fully ported | Returns complete wafer. Useful for mask aligner steps. |
| `gdsfactory.components.edge_couplers.edge_coupler_array.edge_coupler_array` | function | fully ported | Fiber array edge coupler based on an inverse taper. |
| `gdsfactory.components.edge_couplers.edge_coupler_array.edge_coupler_array_with_loopback` | function | fully ported | Fiber array edge coupler. |
| `gdsfactory.components.edge_couplers.edge_coupler_array.edge_coupler_silicon` | function | fully ported | Edge coupler for silicon photonics. |
| `gdsfactory.components.filters` | value | fully ported | Filters component factories. |
| `gdsfactory.components.filters.awg.awg` | function | fully ported | Returns an Arrayed Waveguide grating. |
| `gdsfactory.components.filters.awg.free_propagation_region` | function | fully ported | Free propagation region. |
| `gdsfactory.components.filters.awg.free_propagation_region_input` | function | fully ported | A `free_propagation_region` with one input. |
| `gdsfactory.components.filters.awg.free_propagation_region_output` | function | fully ported | A `free_propagation_region` with ten inputs over a 10 um side. |
| `gdsfactory.components.filters.dbr.dbr` | function | fully ported | Distributed Bragg Reflector. |
| `gdsfactory.components.filters.dbr.dbr_cell` | function | fully ported | Distributed Bragg Reflector unit cell. |
| `gdsfactory.components.filters.dbr_tapered.dbr_tapered` | function | fully ported | Distributed Bragg Reflector Cell class. |
| `gdsfactory.components.filters.fiber.fiber` | function | fully ported | Returns a fiber. |
| `gdsfactory.components.filters.fiber_array.fiber_array` | function | fully ported | Returns a fiber array. |
| `gdsfactory.components.filters.loop_mirror.loop_mirror` | function | fully ported | Returns Sagnac loop_mirror. |
| `gdsfactory.components.filters.mode_converter.bend_s_mode_converter` | function | fully ported | A `bend_s` 25 um long, offset by 3 um. |
| `gdsfactory.components.filters.mode_converter.mode_converter` | function | fully ported | Returns Mode converter from TE0 to TE1. |
| `gdsfactory.components.filters.polarization_splitter_rotator.polarization_splitter_rotator` | function | fully ported | Returns polarization splitter rotator. |
| `gdsfactory.components.filters.terminator.terminator` | function | fully ported | Returns doped taper to terminate waveguides. |
| `gdsfactory.components.filters.terminator_spiral.terminator_spiral` | function | fully ported | Returns doped taper to terminate waveguides. |
| `gdsfactory.components.grating_couplers` | value | fully ported | Grating couplers component factories. |
| `gdsfactory.components.grating_couplers.functions` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``components/grating_couplers/functions.py`` |
| `gdsfactory.components.grating_couplers.grating_coupler_array.grating_coupler_array` | function | fully ported | Array of grating couplers. |
| `gdsfactory.components.grating_couplers.grating_coupler_dual_pol.grating_coupler_dual_pol` | function | fully ported | 2 dimensional, dual polarization grating coupler. |
| `gdsfactory.components.grating_couplers.grating_coupler_dual_pol.grating_coupler_dual_pol_unit_cell` | function | fully ported | One cell of a dual-polarization grating: a centred `rectangle` with no |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical.grating_coupler_elliptical` | function | fully ported | Grating coupler with parametrization based on Lumerical FDTD simulation. |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical.grating_coupler_elliptical_te` | function | fully ported | `grating_coupler_elliptical` for TE, its defaults (gdsfactory9's alias). |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical.grating_coupler_elliptical_tm` | function | fully ported | `grating_coupler_elliptical` for TM: wider teeth, a lower effective |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_arbitrary.grating_coupler_elliptical_arbitrary` | function | fully ported | Grating coupler with parametrization based on Lumerical FDTD simulation. |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_arbitrary.grating_coupler_elliptical_uniform` | function | fully ported | Grating coupler with parametrization based on Lumerical FDTD simulation. |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_lumerical.grating_coupler_elliptical_lumerical` | function | fully ported | Returns a grating coupler from lumerical inverse design 3D optimization. |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_lumerical.grating_coupler_elliptical_lumerical_etch70` | function | fully ported | `grating_coupler_elliptical_lumerical` for a 70 nm etch: the same |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_trenches.grating_coupler_elliptical_trenches` | function | fully ported | Returns Grating coupler with defined trenches. |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_trenches.grating_coupler_te` | function | fully ported | `grating_coupler_elliptical_trenches` for TE, fanning out at 35 |
| `gdsfactory.components.grating_couplers.grating_coupler_elliptical_trenches.grating_coupler_tm` | function | fully ported | `grating_coupler_elliptical_trenches` for TM: wider lines and a lower |
| `gdsfactory.components.grating_couplers.grating_coupler_loss.grating_coupler_loss` | function | fully ported | Grating coupler test structure for de-embeding fiber array. |
| `gdsfactory.components.grating_couplers.grating_coupler_rectangular.grating_coupler_rectangular` | function | fully ported | Grating coupler with rectangular shapes (not elliptical). |
| `gdsfactory.components.grating_couplers.grating_coupler_rectangular_arbitrary.grating_coupler_rectangular_arbitrary` | function | fully ported | Grating coupler uniform with rectangular shape (not elliptical). |
| `gdsfactory.components.grating_couplers.grating_coupler_tree.grating_coupler_tree` | function | fully ported | Array of straights connected with grating couplers. |
| `gdsfactory.components.mems` | value | fully ported | Mems component factories. |
| `gdsfactory.components.mems.anchored_flexure.anchored_flexure` | function | fully ported | Returns a flexure hinge between two pads. |
| `gdsfactory.components.mems.bent_beam.bent_beam` | function | fully ported | Returns a V-shaped bent beam thermal actuator. |
| `gdsfactory.components.mems.bolometer.bolometer` | function | fully ported | Returns a bolometer thermal detector. |
| `gdsfactory.components.mems.cantilever.cantilever` | function | fully ported | Returns a simple cantilever beam with an anchor. |
| `gdsfactory.components.mems.comb_drive.comb_drive` | function | fully ported | Returns a comb drive actuator with interdigitated fingers and folded springs. |
| `gdsfactory.components.mems.doubly_clamped_beam.doubly_clamped_beam` | function | fully ported | Returns a doubly clamped beam fixed at both ends. |
| `gdsfactory.components.mems.folded_spring.folded_spring` | function | fully ported | Returns a folded flexure spring (serpentine meander). |
| `gdsfactory.components.mems.gear.gear` | function | fully ported | Returns a gear with simplified trapezoidal teeth. |
| `gdsfactory.components.microfluidics` | value | fully ported | Microfluidics component factories. |
| `gdsfactory.components.microfluidics.arrow_junction.arrow_junction` | function | fully ported | Returns a microfluidic arrow (Y) junction. |
| `gdsfactory.components.microfluidics.h_junction.h_junction` | function | fully ported | Returns a microfluidic H-junction. |
| `gdsfactory.components.microfluidics.meander_channel.meander_channel` | function | fully ported | Returns a microfluidic meander (serpentine) channel. |
| `gdsfactory.components.microfluidics.t_junction.t_junction` | function | fully ported | Returns a microfluidic T-junction. |
| `gdsfactory.components.mmis` | value | fully ported | Mmis component factories. |
| `gdsfactory.components.mmis.mmi.mmi` | function | fully ported | Mxn MultiMode Interferometer (MMI). |
| `gdsfactory.components.mmis.mmi1x2.mmi1x2` | function | fully ported | 1x2 MultiMode Interferometer (MMI). |
| `gdsfactory.components.mmis.mmi1x2_with_sbend.mmi1x2_with_sbend` | function | fully ported | Returns 1x2 splitter for Cband. |
| `gdsfactory.components.mmis.mmi2x2.mmi2x2` | function | fully ported | Mmi 2x2. |
| `gdsfactory.components.mmis.mmi2x2_with_sbend.mmi2x2_with_sbend` | function | fully ported | Returns mmi2x2 for Cband. |
| `gdsfactory.components.mmis.mmi_90degree_hybrid.mmi_90degree_hybrid` | function | fully ported | 90 degree hybrid based on a 4x4 MMI. |
| `gdsfactory.components.mmis.mmi_tapered.mmi_tapered` | function | fully ported | Mxn MultiMode Interferometer (MMI). |
| `gdsfactory.components.mzis` | value | fully ported | Mzis component factories. |
| `gdsfactory.components.mzis.mzi.mzi` | function | fully ported | Mzi. |
| `gdsfactory.components.mzis.mzi.mzi1x2` | function | fully ported | A `mzi` with the 1x2 MMI as both splitter and combiner. |
| `gdsfactory.components.mzis.mzi.mzi1x2_2x2` | function | fully ported | A `mzi` with an `mmi1x2` splitter and an `mmi2x2` combiner |
| `gdsfactory.components.mzis.mzi.mzi2x2_2x2` | function | fully ported | A `mzi` with an `mmi2x2` splitter and combiner (gdsfactory9's alias). |
| `gdsfactory.components.mzis.mzi.mzi2x2_2x2_phase_shifter` | function | fully ported | A `mzi` with `mmi2x2` splitter and combiner and a |
| `gdsfactory.components.mzis.mzi.mzi_coupler` | function | fully ported | A `mzi` with a `coupler` as splitter and combiner (gdsfactory9's alias). |
| `gdsfactory.components.mzis.mzi.mzi_phase_shifter` | function | fully ported | A `mzi` with a `straight_heater_metal` top arm (gdsfactory9's alias). |
| `gdsfactory.components.mzis.mzi.mzi_phase_shifter_top_heater_metal` | function | fully ported | `mzi_phase_shifter` (gdsfactory9's alias). |
| `gdsfactory.components.mzis.mzi.mzi_pin` | function | fully ported | An mzi whose top long straight is a `straight_pin` on the `pin` profile |
| `gdsfactory.components.mzis.mzi.mzm` | function | fully ported | An mzi whose top and bottom long straights are `straight_pin`s |
| `gdsfactory.components.mzis.mzi_lattice.mzi_lattice` | function | fully ported | Mzi lattice filter. |
| `gdsfactory.components.mzis.mzi_lattice.mzi_lattice_mmi` | function | fully ported | Mzi lattice filter, with MMI couplers. |
| `gdsfactory.components.mzis.mzi_pads_center.mzi_pads_center` | function | fully ported | Return Mzi phase shifter with pads in the middle. |
| `gdsfactory.components.mzis.mzit.mzit` | function | fully ported | Mzi tolerant to fabrication variations. |
| `gdsfactory.components.mzis.mzit.mzit_lattice` | function | fully ported | Mzi fab tolerant lattice filter. |
| `gdsfactory.components.pads` | value | fully ported | Pads component factories. |
| `gdsfactory.components.pads.bump_pad.bump_pad` | function | fully ported | Returns rectangular pad with ports. |
| `gdsfactory.components.pads.bump_pad.bump_pad_grid` | function | fully ported | Returns 2D array of bump pads. |
| `gdsfactory.components.pads.pad.pad` | function | fully ported | Returns rectangular pad with ports. |
| `gdsfactory.components.pads.pad.pad_array` | function | fully ported | Returns 2D array of pads. |
| `gdsfactory.components.pads.pad.pad_array0` | function | fully ported | A one-column `pad_array` whose pads face east. |
| `gdsfactory.components.pads.pad.pad_array180` | function | fully ported | A `pad_array` whose pads face west. |
| `gdsfactory.components.pads.pad.pad_array270` | function | fully ported | A `pad_array` whose pads face south. |
| `gdsfactory.components.pads.pad.pad_array90` | function | fully ported | A `pad_array` whose pads face north. |
| `gdsfactory.components.pads.pad.pad_rectangular` | function | fully ported | An 80x80 `pad`: the generic PDK's `pad_size`, which gdsfactory9's |
| `gdsfactory.components.pads.pad.pad_small` | function | fully ported | An 80 um `pad`. |
| `gdsfactory.components.pads.pad_gsg.pad_gs` | function | fully ported | Returns a ground-signal pad. |
| `gdsfactory.components.pads.pad_gsg.pad_gsg` | function | fully ported | Returns a ground-signal-ground pad with electrical pins. |
| `gdsfactory.components.pads.pad_gsg.pad_gsg_open` | function | fully ported | `pad_gsg_short` with the ground connection open. |
| `gdsfactory.components.pads.pad_gsg.pad_gsg_short` | function | fully ported | Returns high speed GSG pads for calibrating the RF probes. |
| `gdsfactory.components.pads.pads_shorted.pads_shorted` | function | fully ported | Returns a 1D array of shorted_pads. |
| `gdsfactory.components.pads.rectangle_with_slits.rectangle_with_slits` | function | fully ported | Returns a rectangle with slits. |
| `gdsfactory.components.pcms` | value | fully ported | Pcms component factories. |
| `gdsfactory.components.pcms.alignment_mark_cross.alignment_mark_cross` | function | fully ported | Custom alignment cross mark for lithography alignment. |
| `gdsfactory.components.pcms.cavity.cavity` | function | fully ported | Returns  cavity from a coupler and a mirror. |
| `gdsfactory.components.pcms.cdsem_all.cdsem_all` | function | fully ported | Column with all optical PCMs. |
| `gdsfactory.components.pcms.cdsem_bend180.cdsem_bend180` | function | fully ported | Returns CDSEM structures. |
| `gdsfactory.components.pcms.cdsem_coupler.cdsem_coupler` | function | fully ported | Returns 2 coupled waveguides gap sweep. |
| `gdsfactory.components.pcms.cdsem_straight.cdsem_straight` | function | fully ported | Returns straight waveguide lines width sweep. |
| `gdsfactory.components.pcms.cdsem_straight_density.cdsem_straight_density` | function | fully ported | Returns sweep of dense straight lines. |
| `gdsfactory.components.pcms.cutback_2x2.bendu_double` | function | fully ported | Returns double bend. |
| `gdsfactory.components.pcms.cutback_2x2.cutback_2x2` | function | fully ported | Returns a daisy chain of splitters for measuring their loss. |
| `gdsfactory.components.pcms.cutback_2x2.straight_double` | function | fully ported | Returns double straight. |
| `gdsfactory.components.pcms.cutback_bend.cutback_bend` | function | fully ported | We recommend using cutback_bend90 instead for a smaller footprint. |
| `gdsfactory.components.pcms.cutback_bend.cutback_bend180` | function | fully ported | Returns cutback to measure u bend loss. |
| `gdsfactory.components.pcms.cutback_bend.cutback_bend180circular` | function | fully ported | `cutback_bend180` of circular 180-degree bends. |
| `gdsfactory.components.pcms.cutback_bend.cutback_bend90` | function | fully ported | Returns bend90 cutback. |
| `gdsfactory.components.pcms.cutback_bend.cutback_bend90circular` | function | fully ported | `cutback_bend90` of circular bends. |
| `gdsfactory.components.pcms.cutback_bend.staircase` | function | fully ported | Returns staircase. |
| `gdsfactory.components.pcms.cutback_component.cutback_component` | function | fully ported | Returns a daisy chain of components for measuring their loss. |
| `gdsfactory.components.pcms.cutback_component.cutback_component_mirror` | function | fully ported | `cutback_component` with `mirror=True` (gdsfactory9's alias). |
| `gdsfactory.components.pcms.cutback_loss.cutback_loss` | function | review | needs a porting decision |
| `gdsfactory.components.pcms.cutback_loss.cutback_loss_bend180` | value | review | needs a porting decision |
| `gdsfactory.components.pcms.cutback_loss.cutback_loss_bend90` | value | review | needs a porting decision |
| `gdsfactory.components.pcms.cutback_loss.cutback_loss_mmi1x2` | value | review | needs a porting decision |
| `gdsfactory.components.pcms.cutback_loss.cutback_loss_spirals` | function | fully ported | Returns a list of spirals. |
| `gdsfactory.components.pcms.cutback_splitter.cutback_splitter` | function | fully ported | Returns a daisy chain of splitters for measuring their loss. |
| `gdsfactory.components.pcms.greek_cross.greek_cross` | function | fully ported | Simple greek cross with via stacks at the endpoints. |
| `gdsfactory.components.pcms.greek_cross.greek_cross_with_pads` | function | fully ported | A `greek_cross` under four probe pads, each pad wired to the cross by a |
| `gdsfactory.components.pcms.litho_calipers.litho_calipers` | function | fully ported | Vernier caliper structure to test lithography alignment. |
| `gdsfactory.components.pcms.litho_ruler.litho_ruler` | function | fully ported | Ruler structure for lithographic measurement. |
| `gdsfactory.components.pcms.litho_steps.litho_steps` | function | fully ported | Positive + negative tone linewidth test. |
| `gdsfactory.components.pcms.resistance_meander.resistance_meander` | function | fully ported | Return meander to test resistance. |
| `gdsfactory.components.pcms.resistance_meander.resistance_meander_net` | function | fully ported | Returns the meander wire, without the pads. |
| `gdsfactory.components.pcms.resistance_meander.resistance_meander_row` | function | fully ported | Returns a meander row with the corner square that joins it to the next row. |
| `gdsfactory.components.pcms.resistance_sheet.resistance_sheet` | function | fully ported | Returns Sheet resistance. |
| `gdsfactory.components.pcms.resolution_test_pattern.resolution_test_pattern` | function | fully ported | Radial Siemens star resolution test pattern. |
| `gdsfactory.components.pcms.ruler.ruler` | function | fully ported | Ruler structure for lithographic measurement. |
| `gdsfactory.components.pcms.vernier_scale.vernier_scale` | function | fully ported | Vernier scale for overlay measurement. |
| `gdsfactory.components.pcms.verniers.verniers` | function | fully ported | Returns a component with verniers. |
| `gdsfactory.components.pcms.version_stamp.pixel` | function | fully ported | Returns a square pixel, the building block of the QR code. |
| `gdsfactory.components.pcms.version_stamp.qrcode` | function | fully ported | Returns QRCode. |
| `gdsfactory.components.pcms.version_stamp.version_stamp` | function | fully ported | Component with module version and date. |
| `gdsfactory.components.quantum.coupler_capacitive.coupler_capacitive` | function | fully ported | Creates a capacitive coupler for quantum circuits. |
| `gdsfactory.components.quantum.coupler_capacitive.coupler_interdigital` | function | fully ported | Creates an interdigital capacitive coupler. |
| `gdsfactory.components.quantum.coupler_capacitive.coupler_tunable` | function | fully ported | Creates a tunable capacitive coupler with voltage control. |
| `gdsfactory.components.quantum.flux_qubit.flux_qubit` | function | fully ported | Creates a flux qubit (persistent current qubit). |
| `gdsfactory.components.quantum.flux_qubit.flux_qubit_asymmetric` | function | fully ported | Creates an asymmetric flux qubit for reduced flux noise sensitivity. |
| `gdsfactory.components.quantum.resonator.resonator_cpw` | function | fully ported | Creates a half-wave coplanar waveguide (CPW) resonator. |
| `gdsfactory.components.quantum.resonator.resonator_lumped` | function | fully ported | Creates a lumped element resonator: an interdigital capacitor in series with a meander inductor. |
| `gdsfactory.components.quantum.resonator.resonator_quarter_wave` | function | fully ported | Creates a quarter-wave coplanar waveguide resonator. |
| `gdsfactory.components.quantum.transmon.transmon` | function | fully ported | Creates a transmon qubit with Josephson junction. |
| `gdsfactory.components.quantum.transmon.transmon_circular` | function | fully ported | Creates a circular transmon qubit with Josephson junction. |
| `gdsfactory.components.rings` | value | fully ported | Rings component factories. |
| `gdsfactory.components.rings.disk.disk` | function | fully ported | Disk Resonator. |
| `gdsfactory.components.rings.disk.disk_heater` | function | fully ported | Disk Resonator with top metal heater. |
| `gdsfactory.components.rings.ring.ring` | function | fully ported | Returns a ring. |
| `gdsfactory.components.rings.ring_crow.ring_asymmetric` | function | fully ported | An asymmetric ring with straight waveguides between the bends. |
| `gdsfactory.components.rings.ring_crow.ring_crow` | function | fully ported | Coupled ring resonators. |
| `gdsfactory.components.rings.ring_crow_couplers.ring_crow_couplers` | function | fully ported | Coupled ring resonators with coupler components between gaps. |
| `gdsfactory.components.rings.ring_double.ring_double` | function | fully ported | Returns a double bus ring. |
| `gdsfactory.components.rings.ring_double_bend_coupler.ring_double_bend_coupler` | function | fully ported | Returns ring with double curved couplers. |
| `gdsfactory.components.rings.ring_heater.ring_double_heater` | function | fully ported | Returns a double bus ring with heater on top. |
| `gdsfactory.components.rings.ring_heater.ring_single_heater` | function | fully ported | `ring_double_heater` without the drop: the top coupler is replaced by two |
| `gdsfactory.components.rings.ring_pn.ring_double_pn` | function | fully ported | Returns add-drop pn ring with optional doped heater. |
| `gdsfactory.components.rings.ring_pn.ring_single_pn` | function | fully ported | Returns single pn ring with optional doped heater. |
| `gdsfactory.components.rings.ring_pn.via_stack_heater_ring_pn` | function | fully ported | A small M1-M2-M3 stack with 0.1 vias for a PN ring heater. |
| `gdsfactory.components.rings.ring_single.ring_single` | function | fully ported | Returns a single ring resonator with a directional coupler. |
| `gdsfactory.components.rings.ring_single_array.ring_single_array` | function | fully ported | Ring of single bus connected with straights. |
| `gdsfactory.components.rings.ring_single_bend_coupler.coupler_bend` | function | fully ported | Compact curved coupler with bezier escape. |
| `gdsfactory.components.rings.ring_single_bend_coupler.coupler_ring_bend` | function | fully ported | Two back-to-back coupler_bend. |
| `gdsfactory.components.rings.ring_single_bend_coupler.ring_single_bend_coupler` | function | fully ported | Returns ring with curved coupler. |
| `gdsfactory.components.rings.ring_single_dut.ring_single_dut` | function | fully ported | Single bus ring made of two couplers (ct: top, cb: bottom) connected. |
| `gdsfactory.components.shapes` | value | fully ported | Shapes component factories. |
| `gdsfactory.components.shapes.C.C` | function | fully ported | C geometry with ports on both ends. |
| `gdsfactory.components.shapes.L.L` | function | fully ported | Generates an 'L' geometry with ports on both ends. |
| `gdsfactory.components.shapes.bbox.bbox` | function | fully ported | Returns bounding box rectangle from coordinates. |
| `gdsfactory.components.shapes.circle.circle` | function | fully ported | Generate a circle geometry. |
| `gdsfactory.components.shapes.circle_wave.circle_wave` | function | fully ported | Returns a circle with a sinusoidal boundary variation. |
| `gdsfactory.components.shapes.compass.compass` | function | fully ported | Rectangle with ports on each edge (north, south, east, and west). |
| `gdsfactory.components.shapes.cross.cross` | function | fully ported | Returns a cross from two rectangles of length and width. |
| `gdsfactory.components.shapes.dash.dash` | function | fully ported | Returns a dash shape with Bezier-curved tapered tips. |
| `gdsfactory.components.shapes.ellipse.ellipse` | function | fully ported | Returns ellipse component. |
| `gdsfactory.components.shapes.fiducial_squares.fiducial_squares` | function | fully ported | Returns fiducials with two squares. |
| `gdsfactory.components.shapes.fractal.fractal` | function | fully ported | Returns a fractal pattern. |
| `gdsfactory.components.shapes.nxn.nxn` | function | fully ported | Returns a nxn component with nxn ports (west, east, north, south). |
| `gdsfactory.components.shapes.pie_arc.pie_arc` | function | fully ported | Returns a pie-shaped arc (sector/wedge), centered at origin. |
| `gdsfactory.components.shapes.rect_su_shape.rect_su_shape` | function | fully ported | Returns a rectangular S- or U-shaped routing structure. |
| `gdsfactory.components.shapes.rect_taper.rect_taper` | function | fully ported | Returns a rectangle connected to a linear taper. |
| `gdsfactory.components.shapes.rectangle.fiber_size` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.components.shapes.rectangle.marker_te` | function | fully ported | A centred square on the `TE` layer, marking a TE grating coupler. |
| `gdsfactory.components.shapes.rectangle.marker_tm` | function | fully ported | A centred square on the `TM` layer, marking a TM grating coupler. |
| `gdsfactory.components.shapes.rectangle.rectangle` | function | fully ported | Returns a rectangle. |
| `gdsfactory.components.shapes.rectangle.rectangles` | function | fully ported | Returns overimposed rectangles. |
| `gdsfactory.components.shapes.regular_polygon.hexagon` | function | fully ported | A `regular_polygon` of six sides. |
| `gdsfactory.components.shapes.regular_polygon.octagon` | function | fully ported | A `regular_polygon` of eight sides. |
| `gdsfactory.components.shapes.regular_polygon.regular_polygon` | function | fully ported | Returns a regular N-sided polygon, with ports on each edge. |
| `gdsfactory.components.shapes.rounded_rectangle.rounded_rectangle` | function | fully ported | Returns a rectangle with rounded corners, centered at origin. |
| `gdsfactory.components.shapes.star.star` | function | fully ported | Returns a star shape with alternating inner and outer radii. |
| `gdsfactory.components.shapes.torus.torus` | function | fully ported | Returns a torus (annular sector / ring sector) centered at origin. |
| `gdsfactory.components.shapes.torus_wave.torus_wave` | function | fully ported | Returns a torus (full ring) with sinusoidal boundary modulation. |
| `gdsfactory.components.shapes.triangles.triangle` | function | fully ported | Return triangle. |
| `gdsfactory.components.shapes.triangles.triangle2` | function | fully ported | Return 2 triangles (bot, top). |
| `gdsfactory.components.shapes.triangles.triangle2_thin` | function | fully ported | `triangle2` of thin triangles. |
| `gdsfactory.components.shapes.triangles.triangle4` | function | fully ported | Return 4 triangles. |
| `gdsfactory.components.shapes.triangles.triangle4_thin` | function | fully ported | `triangle4` of thin triangles. |
| `gdsfactory.components.shapes.triangles.triangle_thin` | function | fully ported | A thin `triangle`: 2 um wide, 0.2 um at the top, 5 um high. |
| `gdsfactory.components.spirals` | value | fully ported | Spirals component factories. |
| `gdsfactory.components.spirals.delay_snake.delay_snake` | function | fully ported | Returns Snake with a starting bend and 180 bends. |
| `gdsfactory.components.spirals.delay_snake2.delay_snake2` | function | fully ported | Returns Snake with a starting straight and 180 bends. |
| `gdsfactory.components.spirals.delay_snake_sbend.delay_snake_sbend` | function | fully ported | Returns compact Snake with sbend in the middle. |
| `gdsfactory.components.spirals.spiral.spiral` | function | fully ported | Returns a spiral double (spiral in, and then out). |
| `gdsfactory.components.spirals.spiral_archimedes.spiral_archimedes` | function | fully ported | Returns an Archimedes spiral: r = (separation + width) / (2 * pi) * theta. |
| `gdsfactory.components.spirals.spiral_double.spiral_double` | function | fully ported | Returns a spiral double (spiral in, and then out). |
| `gdsfactory.components.spirals.spiral_fermat.spiral_fermat` | function | fully ported | Returns a Fermat spiral: r = a * sqrt(theta). |
| `gdsfactory.components.spirals.spiral_heater.spiral_racetrack` | function | fully ported | Returns Racetrack-Spiral. |
| `gdsfactory.components.spirals.spiral_heater.spiral_racetrack_fixed_length` | function | fully ported | Returns Racetrack-Spiral with a specified total length. |
| `gdsfactory.components.spirals.spiral_heater.spiral_racetrack_heater_doped` | function | fully ported | Returns spiral racetrack with a heater between the loops. |
| `gdsfactory.components.spirals.spiral_heater.spiral_racetrack_heater_metal` | function | fully ported | Returns spiral racetrack with a heater above. |
| `gdsfactory.components.spirals.spiral_inductor.spiral_inductor` | function | fully ported | Polygonal spiral inductor. |
| `gdsfactory.components.spirals.spiral_logarithmic.spiral_logarithmic` | function | fully ported | Returns a logarithmic spiral: r = a * exp(b * theta). |
| `gdsfactory.components.spirals.spiral_rectangular.spiral_rectangular` | function | fully ported | Returns a rectangular/Manhattan spiral as a polygon. |
| `gdsfactory.components.superconductors` | value | fully ported | Superconductors component factories. |
| `gdsfactory.components.superconductors.hline.hline` | function | fully ported | Creates a horizontal straight line component with ports on east and west sides. |
| `gdsfactory.components.superconductors.optimal_90deg.optimal_90deg` | function | fully ported | Returns optimally-rounded 90 degree bend that is sharp on the outer corner. |
| `gdsfactory.components.superconductors.optimal_hairpin.optimal_hairpin` | function | fully ported | Returns an optimally-rounded hairpin geometry, with a 180 degree turn. |
| `gdsfactory.components.superconductors.optimal_step.optimal_step` | function | fully ported | Returns an optimally-rounded step geometry. |
| `gdsfactory.components.superconductors.snspd.snspd` | function | fully ported | Creates an optimally-rounded SNSPD. |
| `gdsfactory.components.superconductors.ytron.ytron_round` | function | fully ported | Ytron structure for superconducting nanowires. |
| `gdsfactory.components.tapers` | value | fully ported | Tapers component factories. |
| `gdsfactory.components.tapers.ramp.ramp` | function | fully ported | Return a ramp component. |
| `gdsfactory.components.tapers.taper.taper` | function | fully ported | Linear taper, which tapers only the main cross section section. |
| `gdsfactory.components.tapers.taper.taper_electrical` | function | fully ported | A `taper` on the metal profile with `e1`/`e2` ports, as gdsfactory9's |
| `gdsfactory.components.tapers.taper.taper_nc_sc` | function | fully ported | Taper from nitride to strip. |
| `gdsfactory.components.tapers.taper.taper_sc_nc` | function | fully ported | Taper from strip to nitride. |
| `gdsfactory.components.tapers.taper.taper_strip_to_ridge` | function | fully ported | Linear taper from strip to rib. |
| `gdsfactory.components.tapers.taper.taper_strip_to_ridge_trenches` | function | fully ported | Defines taper using trenches to define the etch. |
| `gdsfactory.components.tapers.taper.taper_strip_to_slab150` | function | fully ported | A `taper_strip_to_ridge` on `SLAB150`, as gdsfactory9's alias. |
| `gdsfactory.components.tapers.taper_adiabatic.taper_adiabatic` | function | fully ported | Returns a straight adiabatic_taper from an effective index callable. |
| `gdsfactory.components.tapers.taper_cross_section.taper_cross_section` | function | fully ported | Returns taper transition between cross_section1 and cross_section2. |
| `gdsfactory.components.tapers.taper_cross_section.taper_cross_section_linear` | function | fully ported | A `taper_cross_section` that changes linearly, sampled at its ends. |
| `gdsfactory.components.tapers.taper_cross_section.taper_cross_section_parabolic` | function | fully ported | A `taper_cross_section` that changes as a square root. |
| `gdsfactory.components.tapers.taper_cross_section.taper_cross_section_sine` | function | fully ported | A `taper_cross_section` that changes as a half cosine. |
| `gdsfactory.components.tapers.taper_from_csv.taper_0p5_to_3_l36` | function | fully ported | `taper_from_csv` on gdsfactory9's `taper_strip_0p5_3_36`. |
| `gdsfactory.components.tapers.taper_from_csv.taper_from_csv` | function | fully ported | Returns taper from CSV file. |
| `gdsfactory.components.tapers.taper_from_csv.taper_w10_l100` | function | fully ported | `taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_100`. |
| `gdsfactory.components.tapers.taper_from_csv.taper_w10_l150` | function | fully ported | `taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_150`. |
| `gdsfactory.components.tapers.taper_from_csv.taper_w10_l200` | function | fully ported | `taper_from_csv` on gdsfactory9's `taper_strip_0p5_10_200`. |
| `gdsfactory.components.tapers.taper_from_csv.taper_w11_l200` | function | fully ported | `taper_from_csv` on gdsfactory9's `taper_strip_0p5_11_200`. |
| `gdsfactory.components.tapers.taper_from_csv.taper_w12_l200` | function | fully ported | `taper_from_csv` on gdsfactory9's `taper_strip_0p5_12_200`. |
| `gdsfactory.components.tapers.taper_hecken.taper_hecken` | function | fully ported | Creates a Hecken-tapered microstrip. |
| `gdsfactory.components.tapers.taper_meander.taper_meander` | function | fully ported | Create a meander from arrays of x-positions and widths. |
| `gdsfactory.components.tapers.taper_parabolic.taper_parabolic` | function | fully ported | Returns a parabolic_taper. |
| `gdsfactory.components.texts` | value | fully ported | Texts component factories. |
| `gdsfactory.components.texts.text.text` | function | fully ported | Text shapes. |
| `gdsfactory.components.texts.text.text_klayout` | function | review | needs a porting decision |
| `gdsfactory.components.texts.text.text_lines` | function | fully ported | Returns a Component from a text lines. |
| `gdsfactory.components.texts.text_freetype.text_freetype` | function | fully ported | Returns text Component. |
| `gdsfactory.components.texts.text_rectangular.text_rectangular` | function | fully ported | Pixel based font, guaranteed to be manhattan, without acute angles. |
| `gdsfactory.components.texts.text_rectangular.text_rectangular_multi_layer` | function | fully ported | Returns rectangular text in different layers. |
| `gdsfactory.components.texts.text_rectangular_font.pixel_array` | function | fully ported | Returns a pixel component from a string representing the pixels. |
| `gdsfactory.components.vias` | value | fully ported | Vias component factories. |
| `gdsfactory.components.vias.via.via` | function | fully ported | Rectangular via. |
| `gdsfactory.components.vias.via.via1` | function | fully ported | A `via` on `VIA1` (M1 to M2). |
| `gdsfactory.components.vias.via.via2` | function | fully ported | A `via` on `VIA2` (M2 to MTOP). |
| `gdsfactory.components.vias.via.via_circular` | function | fully ported | Circular via. |
| `gdsfactory.components.vias.via.viac` | function | fully ported | A `via` on `VIAC` (contact to M1). |
| `gdsfactory.components.vias.via_chain.via_chain` | function | fully ported | Via chain to extract via resistance. |
| `gdsfactory.components.vias.via_corner.via_corner` | function | fully ported | Returns Corner via. |
| `gdsfactory.components.vias.via_stack.via_stack` | function | fully ported | Rectangular via array stack. |
| `gdsfactory.components.vias.via_stack.via_stack_corner45` | function | fully ported | Rectangular via array stack at a 45 degree angle. |
| `gdsfactory.components.vias.via_stack.via_stack_corner45_extended` | function | fully ported | Rectangular via array stack at a 45 degree angle. |
| `gdsfactory.components.vias.via_stack.via_stack_heater_m2` | function | fully ported | A HEATER-M2 stack, a VIA1 grid between. |
| `gdsfactory.components.vias.via_stack.via_stack_heater_m3` | function | fully ported | `via_stack_heater_mtop` (gdsfactory9's alias). |
| `gdsfactory.components.vias.via_stack.via_stack_heater_mtop` | function | fully ported | A HEATER-M2-MTOP stack, VIA1 then VIA2 grids between. |
| `gdsfactory.components.vias.via_stack.via_stack_heater_mtop_mini` | function | fully ported | A 4x4 `via_stack_heater_mtop`. |
| `gdsfactory.components.vias.via_stack.via_stack_m1_m3` | function | fully ported | `via_stack_m1_mtop` (gdsfactory9's alias). |
| `gdsfactory.components.vias.via_stack.via_stack_m1_mtop` | function | fully ported | `via_stack` (M1, M2, MTOP). |
| `gdsfactory.components.vias.via_stack.via_stack_m2_m3` | function | fully ported | An M2-MTOP stack. |
| `gdsfactory.components.vias.via_stack.via_stack_npp_m1` | function | fully ported | A WG-NPP-M1 stack, a VIAC grid up to M1. |
| `gdsfactory.components.vias.via_stack.via_stack_slab_m1` | function | fully ported | A SLAB90-M1 stack, a VIAC then a VIA1 grid between. |
| `gdsfactory.components.vias.via_stack.via_stack_slab_m1_horizontal` | function | fully ported | A SLAB90-M1 stack whose vias are horizontal slots. gdsfactory9's |
| `gdsfactory.components.vias.via_stack.via_stack_slab_m2` | function | fully ported | A SLAB90-M1-M2 stack, VIAC then VIA1 grids between. |
| `gdsfactory.components.vias.via_stack.via_stack_slab_m3` | function | fully ported | A SLAB90-M1-M2-MTOP stack, VIAC, VIA1 then VIA2 grids between. |
| `gdsfactory.components.vias.via_stack.via_stack_slab_npp_m3` | function | fully ported | A SLAB90-NPP-M1 stack, a VIAC grid up to M1. |
| `gdsfactory.components.vias.via_stack_with_offset.via_stack_with_offset` | function | fully ported | Rectangular layer transition with offset between layers. |
| `gdsfactory.components.vias.via_stack_with_offset.via_stack_with_offset_m1_m3` | function | fully ported | `via_stack_with_offset` from M1 through M2 to MTOP. |
| `gdsfactory.components.vias.via_stack_with_offset.via_stack_with_offset_ppp_m1` | function | fully ported | `via_stack_with_offset` (PPP to M1). |
| `gdsfactory.components.waveguides` | value | fully ported | Waveguides component factories. |
| `gdsfactory.components.waveguides.crossing_waveguide.crossing` | function | fully ported | Waveguide crossing. |
| `gdsfactory.components.waveguides.crossing_waveguide.crossing45` | function | fully ported | Returns 45deg crossing with bends. |
| `gdsfactory.components.waveguides.crossing_waveguide.crossing_arm` | function | fully ported | Returns crossing arm. |
| `gdsfactory.components.waveguides.crossing_waveguide.crossing_etched` | function | fully ported | Waveguide crossing. |
| `gdsfactory.components.waveguides.crossing_waveguide.crossing_linear_taper` | function | fully ported | Returns Crossing based on a taper. |
| `gdsfactory.components.waveguides.straight.straight` | function | fully ported | Returns a Straight waveguide. |
| `gdsfactory.components.waveguides.straight.straight_all_angle` | function | fully ported | Returns a Straight waveguide with offgrid ports. |
| `gdsfactory.components.waveguides.straight.straight_array` | function | fully ported | Array of straights connected with grating couplers. |
| `gdsfactory.components.waveguides.straight.wire_straight` | function | fully ported | Returns a Straight waveguide. |
| `gdsfactory.components.waveguides.straight_heater_doped.straight_heater_doped_rib` | function | fully ported | Returns a doped thermal phase shifter. |
| `gdsfactory.components.waveguides.straight_heater_doped.straight_heater_doped_strip` | function | fully ported | Top view. |
| `gdsfactory.components.waveguides.straight_heater_meander.straight_heater_meander` | function | fully ported | Returns a meander based heater. |
| `gdsfactory.components.waveguides.straight_heater_meander_doped.straight_heater_meander_doped` | function | fully ported | Returns a meander based heater. |
| `gdsfactory.components.waveguides.straight_heater_meander_doped.via_stack_heater_meander_doped` | function | fully ported | A small M1-M2 stack with 0.1 vias for a doped meander heater. |
| `gdsfactory.components.waveguides.straight_heater_metal.straight_heater_metal` | function | fully ported | `straight_heater_metal_undercut` without undercut (gdsfactory9's alias). |
| `gdsfactory.components.waveguides.straight_heater_metal.straight_heater_metal_90_90` | function | fully ported | `straight_heater_metal` with north-facing heater ports (gdsfactory9's alias). |
| `gdsfactory.components.waveguides.straight_heater_metal.straight_heater_metal_simple` | function | fully ported | Returns a thermal phase shifter that has properly fixed electrical connectivity to extract a suitable electrical netlist and models. |
| `gdsfactory.components.waveguides.straight_heater_metal.straight_heater_metal_undercut` | function | fully ported | Returns a thermal phase shifter. |
| `gdsfactory.components.waveguides.straight_heater_metal.straight_heater_metal_undercut_90_90` | function | fully ported | `straight_heater_metal_undercut` with north-facing heater ports |
| `gdsfactory.components.waveguides.straight_piecewise.straight_piecewise` | function | fully ported | Create a component with a piecewise-defined straight waveguide. |
| `gdsfactory.components.waveguides.straight_pin.straight_pin` | function | fully ported | Returns rib waveguide with doping and via_stacks used for PN and PIN modulators. |
| `gdsfactory.components.waveguides.straight_pin.straight_pn` | function | fully ported | `straight_pin` on the `pn` profile (gdsfactory9's alias). |
| `gdsfactory.components.waveguides.straight_pin_slot.straight_pin_slot` | function | fully ported | Returns a PIN straight waveguide with slotted via. |
| `gdsfactory.components.waveguides.straight_pin_slot.straight_pn_slot` | function | fully ported | `straight_pin_slot` on the `pn` profile (gdsfactory9's alias). |
| `gdsfactory.components.waveguides.wire.wire_corner` | function | fully ported | Returns 45 degrees electrical corner wire. |
| `gdsfactory.components.waveguides.wire.wire_corner45` | function | fully ported | Returns 90 degrees electrical corner wire. |
| `gdsfactory.components.waveguides.wire.wire_corner45_straight` | function | fully ported | Returns 45 degrees wire straight ends. |
| `gdsfactory.components.waveguides.wire.wire_corner_sections` | function | fully ported | Returns 90 degrees electrical corner wire, where all cross_section sections properly represented. |
| `gdsfactory.config` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``config.py``. |
| `gdsfactory.config.CONF` | value | fully ported | gdsfactory9's global ``CONF`` as a permissive namespace gdsfactory10 never reads. |
| `gdsfactory.config.Config` | - | removed | gdsfactory10 has no global config; open a store with gdsfactory.open_store / gdsfactory.build and keep settings with the project |
| `gdsfactory.config.ErrorType` | class | fully ported | Whether a bend-radius violation raises, warns or is ignored (gdsfactory9's). |
| `gdsfactory.config.GDSDIR_TEMP` | - | removed | gdsfactory10 has no fixed temp directory; the store chooses its own |
| `gdsfactory.config.PATH` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.config.PathType` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.config.Paths` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.config.cwd` | - | removed | gdsfactory10 does not expose the process working directory; paths are project-relative |
| `gdsfactory.config.diff_path` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.config.get_number_of_cores` | function | fully ported | The number of cores/threads available, as gdsfactory9's. |
| `gdsfactory.config.home` | - | removed | gdsfactory10 does not expose the process home directory |
| `gdsfactory.config.home_path` | - | removed | gdsfactory10 does not expose the process home directory |
| `gdsfactory.config.logpath` | - | removed | gdsfactory10 has no global log file; it logs through the host application |
| `gdsfactory.config.module_path` | - | removed | gdsfactory10 does not expose its install path |
| `gdsfactory.config.plugins` | - | removed | gdsfactory10 has no plugin registry; import a package to read its version |
| `gdsfactory.config.print_version_plugins` | - | removed | gdsfactory10 has no plugin registry; import a package to read its version |
| `gdsfactory.config.print_version_plugins_raw` | - | removed | gdsfactory10 has no plugin registry; import a package to read its version |
| `gdsfactory.config.repo_path` | - | removed | gdsfactory10 does not expose its source path |
| `gdsfactory.config.rich_output` | - | removed | gdsfactory10 does not configure rich output; it does not depend on rich |
| `gdsfactory.config.sparameters_path` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.config.valid_port_orientations` | - | removed | gdsfactory10's ports are read-only and carry their own orientation |
| `gdsfactory.container` | function | fully ported | A new component holding a reference to `component`, as gdsfactory9's. |
| `gdsfactory.cross_section` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``cross_section/__init__.py``. |
| `gdsfactory.cross_section.AsymmetricCrossSection` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.cross_section.CrossSection` | class | fully ported | A cross-section: an ordered list of `((layer, datatype), min, max)` bands |
| `gdsfactory.cross_section.CrossSectionCallable` | class | fully ported | A callable that builds a `CrossSection`, as gdsfactory9's protocol. |
| `gdsfactory.cross_section.CrossSectionFactory` | function | fully ported |  |
| `gdsfactory.cross_section.CrossSectionSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.cross_section.P` | value | fully ported | Parameter specification variable. |
| `gdsfactory.cross_section.SectionSpec` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.cross_section.Sections` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.cross_section.SymmetricCrossSection` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.cross_section.Transition` | class | fully ported | Waveguide information to extrude a path between two cross-sections. |
| `gdsfactory.cross_section.TransitionAsymmetric` | class | fully ported | A transition with independent lower/upper edge width and offset types. |
| `gdsfactory.cross_section.base.CrossSection` | class | fully ported | A cross-section: an ordered list of `((layer, datatype), min, max)` bands |
| `gdsfactory.cross_section.base.CrossSectionFactory` | function | fully ported |  |
| `gdsfactory.cross_section.base.CrossSectionSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.cross_section.base.SectionSpec` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.cross_section.base.Sections` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.cross_section.base.Transition` | class | fully ported | Waveguide information to extrude a path between two cross-sections. |
| `gdsfactory.cross_section.base.TransitionAsymmetric` | class | fully ported | A transition with independent lower/upper edge width and offset types. |
| `gdsfactory.cross_section.base.cladding_layers_optical` | value | fully ported | The type of the None singleton. |
| `gdsfactory.cross_section.base.cladding_offsets_optical` | value | fully ported | The type of the None singleton. |
| `gdsfactory.cross_section.base.nm` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.cross_section.cladding_layers_optical` | value | fully ported | The type of the None singleton. |
| `gdsfactory.cross_section.cladding_offsets_optical` | value | fully ported | The type of the None singleton. |
| `gdsfactory.cross_section.cross_section` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: radius (radius is a materializer property: pass it to the bend or the route instead), main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by) |
| `gdsfactory.cross_section.cross_sections` | value | fully ported | The profile factories `@xsection` registered, as gdsfactory9's `cross_sections`. |
| `gdsfactory.cross_section.get_cross_sections` | function | fully ported | Collect profile factories from modules, as gdsfactory9's. |
| `gdsfactory.cross_section.gs` | function | fully ported | Return Ground-Signal-Ground cross_section. |
| `gdsfactory.cross_section.gsg` | function | fully ported | Return Ground-Signal-Ground cross_section. |
| `gdsfactory.cross_section.heater.rib_heater_doped` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.heater.rib_heater_doped_via_stack` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.heater.strip_heater_doped` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.heater.strip_heater_metal` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=), insets->gdsfactory.path.extrude(insets=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.heater.strip_heater_metal_undercut` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.heater_metal` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.is_cross_section` | function | fully ported | Whether an object is a cross-section factory, as gdsfactory9's. |
| `gdsfactory.cross_section.l_wg_doped_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.l_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.metal1` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.metal2` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.metal3` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.metal_routing` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.nitride` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.nm` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.cross_section.npp` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pin` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=), slab_inset->gdsfactory.path.extrude(insets=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_ge_detector_si_contacts` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=); removed: radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_junction.l_wg_doped_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_junction.pin` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_junction.pn` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=), slab_inset->gdsfactory.path.extrude(insets=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_junction.pn_ge_detector_si_contacts` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=); removed: radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_junction.pn_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_junction.pn_with_trenches_asymmetric` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.pn_with_trenches_asymmetric` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.gs` | function | semi-ported | removed: radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.gsg` | function | semi-ported | removed: radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.heater_metal` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.l_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.metal1` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.metal2` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.metal3` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.metal_routing` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.nitride` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.npp` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.radius_nitride` | value | fully ported | int([x]) -> integer |
| `gdsfactory.cross_section.presets.radius_rib` | value | fully ported | int([x]) -> integer |
| `gdsfactory.cross_section.presets.rib` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.rib2` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.rib_bbox` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.rib_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.slot` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.strip` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.strip_nitride_tip` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.presets.strip_rib_tip` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.radius_nitride` | value | fully ported | int([x]) -> integer |
| `gdsfactory.cross_section.radius_rib` | value | fully ported | int([x]) -> integer |
| `gdsfactory.cross_section.rib` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.rib2` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.rib_bbox` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.rib_heater_doped` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.rib_heater_doped_via_stack` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.rib_with_trenches` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.section_cross_section` | function | fully ported | A strip's own profile and transverse origin, as gdsfactory9's. |
| `gdsfactory.cross_section.slot` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.strip` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.strip_heater_doped` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.strip_heater_metal` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=), insets->gdsfactory.path.extrude(insets=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.strip_heater_metal_undercut` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.strip_nitride_tip` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.strip_rib_tip` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by), radius (radius is a materializer property: pass it to the bend or the route instead) |
| `gdsfactory.cross_section.utils.CrossSectionCallable` | class | fully ported | A callable that builds a `CrossSection`, as gdsfactory9's protocol. |
| `gdsfactory.cross_section.utils.P` | value | fully ported | Parameter specification variable. |
| `gdsfactory.cross_section.utils.cross_section` | function | semi-ported | alternative: port_names->gdsfactory.path.extrude(ports=), bbox_layers->gdsfactory.add_padding(layers=), bbox_offsets->gdsfactory.add_padding(default=); removed: radius (radius is a materializer property: pass it to the bend or the route instead), main_section_name (a gdsfactory10 profile is a band stack whose band 0 is the core: no section has a name to look it up by) |
| `gdsfactory.cross_section.utils.cross_sections` | value | fully ported | The profile factories `@xsection` registered, as gdsfactory9's `cross_sections`. |
| `gdsfactory.cross_section.utils.get_cross_sections` | function | fully ported | Collect profile factories from modules, as gdsfactory9's. |
| `gdsfactory.cross_section.utils.get_port_cross_section` | function | fully ported | A port profile of `width` on `layer`, as gdsfactory9's. |
| `gdsfactory.cross_section.utils.is_cross_section` | function | fully ported | Whether an object is a cross-section factory, as gdsfactory9's. |
| `gdsfactory.cross_section.utils.section_cross_section` | function | fully ported | A strip's own profile and transverse origin, as gdsfactory9's. |
| `gdsfactory.cross_section.utils.validate_radius` | function | fully ported | Check a bend against the profile's design radius, as gdsfactory9's. |
| `gdsfactory.cross_section.utils.with_width` | function | fully ported | Replace the main width, keeping auxiliary strips, as gdsfactory9's. |
| `gdsfactory.cross_section.utils.xsection` | function | semi-ported | removed: xs_container (the store is the registry, not an in-process dict), xs_default_mapping (the store is the registry, not an in-process dict) |
| `gdsfactory.cross_section.validate_radius` | function | fully ported | Check a bend against the profile's design radius, as gdsfactory9's. |
| `gdsfactory.cross_section.with_width` | function | fully ported | Replace the main width, keeping auxiliary strips, as gdsfactory9's. |
| `gdsfactory.cross_section.xsection` | function | semi-ported | removed: xs_container (the store is the registry, not an in-process dict), xs_default_mapping (the store is the registry, not an in-process dict) |
| `gdsfactory.diff` | function | fully ported | Compare two GDS files, as gdsfactory9's `diff`. |
| `gdsfactory.difftest` | function | fully ported | GDS regression test for a component, as gdsfactory9's. |
| `gdsfactory.difftest.DiffResult` | class | fully ported | A geometry comparison result (gdsfactory9's ``DiffResult``). |
| `gdsfactory.difftest.GeometryDifference` | class | fully ported | Raised when two geometries differ (gdsfactory9's). |
| `gdsfactory.difftest.LayerDiff` | class | fully ported | One layer's difference (gdsfactory9's ``LayerDiff``). |
| `gdsfactory.difftest.PathType` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.difftest.diff` | function | fully ported | Compare two GDS files, as gdsfactory9's `diff`. |
| `gdsfactory.difftest.difftest` | function | fully ported | GDS regression test for a component, as gdsfactory9's. |
| `gdsfactory.difftest.overwrite` | function | fully ported | Ask to overwrite a reference GDS, raising `GeometryDifference`, as gdsfactory9's. |
| `gdsfactory.difftest.read_top_cell` | function | semi-ported | alternative: arg0->path |
| `gdsfactory.difftest.xor` | function | semi-ported |  |
| `gdsfactory.difftest_git.gdsdiff_git` | - | removed | gdsfactory10's diff tooling owns GDS comparison; gdsfactory9's git diff driver is not mirrored |
| `gdsfactory.export` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``export/__init__.py``. |
| `gdsfactory.export.BoardOptions` | class | fully ported | Ucamco job-file extras; Size is millimetres. |
| `gdsfactory.export.GerberLayer` | class | fully ported | A Gerber layer's name, function and polarity, as gdsfactory9's. |
| `gdsfactory.export.GerberOptions` | class | fully ported | Gerber image options, as gdsfactory9's. |
| `gdsfactory.export.to_3d` | function | fully ported | A `trimesh.Scene` of the layer stack, as gdsfactory9's `to_3d`. |
| `gdsfactory.export.to_3d.to_3d` | function | fully ported | A `trimesh.Scene` of the layer stack, as gdsfactory9's `to_3d`. |
| `gdsfactory.export.to_gerber` | function | fully ported | Write each layer to a Gerber file and an optional Ucamco `.gbrjob`. |
| `gdsfactory.export.to_gerber.BoardOptions` | class | fully ported | Ucamco job-file extras; Size is millimetres. |
| `gdsfactory.export.to_gerber.GerberLayer` | class | fully ported | A Gerber layer's name, function and polarity, as gdsfactory9's. |
| `gdsfactory.export.to_gerber.GerberOptions` | class | fully ported | Gerber image options, as gdsfactory9's. |
| `gdsfactory.export.to_gerber.LayoutUnit` | function | fully ported |  |
| `gdsfactory.export.to_gerber.PolygonPoints` | function | fully ported |  |
| `gdsfactory.export.to_gerber.decimal_digits` | function | fully ported | The Gerber decimal digits for a linear resolution, as gdsfactory9's. |
| `gdsfactory.export.to_gerber.file_unit_scale` | function | fully ported | The scale from component units into Gerber `%MO` units, as gdsfactory9's. |
| `gdsfactory.export.to_gerber.format_specification` | function | fully ported | A spec-compliant Gerber `%FS` command, as gdsfactory9's. |
| `gdsfactory.export.to_gerber.linestring` | function | fully ported | Format a polyline as Gerber draw commands. |
| `gdsfactory.export.to_gerber.number` | function | fully ported | Format a coordinate for Gerber, as gdsfactory9's. |
| `gdsfactory.export.to_gerber.points` | function | fully ported | Format a point sequence as Gerber move/draw commands. |
| `gdsfactory.export.to_gerber.polygon` | function | fully ported | Format a filled polygon region as Gerber commands. |
| `gdsfactory.export.to_gerber.rect` | function | fully ported | Format a rectangle outline as Gerber draw commands. |
| `gdsfactory.export.to_gerber.resolutions` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.export.to_gerber.to_gerber` | function | fully ported | Write each layer to a Gerber file and an optional Ucamco `.gbrjob`. |
| `gdsfactory.export.to_np` | function | fully ported | A pixelated numpy array from a component's polygons, as gdsfactory9's. |
| `gdsfactory.export.to_np.to_np` | function | fully ported | A pixelated numpy array from a component's polygons, as gdsfactory9's. |
| `gdsfactory.export.to_stl` | function | fully ported | Write each layer's geometry as an ASCII STL, as gdsfactory9's. |
| `gdsfactory.export.to_stl.to_stl` | function | fully ported | Write each layer's geometry as an ASCII STL, as gdsfactory9's. |
| `gdsfactory.export.to_svg.to_svg` | function | fully ported | Write a 2D SVG file from a component, as gdsfactory9's. |
| `gdsfactory.functions` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``functions.py``. |
| `gdsfactory.functions.DEG2RAD` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.functions.GetPolygonsResult` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.functions.RAD2DEG` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.functions.angles_deg` | function | fully ported | The angles (degrees) between each point and the next, as gdsfactory9's. |
| `gdsfactory.functions.angles_rad` | function | fully ported | The angles (radians) between each point and the next, as gdsfactory9's. |
| `gdsfactory.functions.area` | function | fully ported | The area of a polygon from its points, as `gf.functions.area`. |
| `gdsfactory.functions.centered_diff` | function | fully ported | A centered first difference over axis 0, as gdsfactory9's. |
| `gdsfactory.functions.centered_diff2` | function | fully ported | A centered second difference over axis 0, as gdsfactory9's. |
| `gdsfactory.functions.curvature` | function | fully ported | The curvature at each interior point, as `gf.functions.curvature`. |
| `gdsfactory.functions.extract` | function | fully ported | Extract a list of layers into a new component, as gdsfactory9's. |
| `gdsfactory.functions.extrude_path` | function | fully ported | Extrude a path of `width` along `points`, as gdsfactory9's. |
| `gdsfactory.functions.get_layers` | function | fully ported | The `(layer, datatype)` pairs a component's own geometry sits on. |
| `gdsfactory.functions.get_point_inside` | function | semi-ported |  |
| `gdsfactory.functions.get_polygons` | function | semi-ported | removed: smooth (gdsfactory10 has no polygon-smoothing primitive (gdsfactory9 calls KLayout Region.smooth); get_polygons returns the raw boundaries) |
| `gdsfactory.functions.get_polygons_points` | function | semi-ported |  |
| `gdsfactory.functions.kdb` | - | removed | gdsfactory10 does not depend on klayout; there is no kdb namespace |
| `gdsfactory.functions.mirror` | function | fully ported | A mirrored copy of a component, as gdsfactory9's. |
| `gdsfactory.functions.move_port` | function | fully ported | A container with `component` referenced so `port_name` sits at (dx, dy). |
| `gdsfactory.functions.move_port_to_zero` | function | fully ported | A container with `component` referenced so `port_name` sits at (0, 0), |
| `gdsfactory.functions.move_to_center` | function | fully ported | A container with `component` referenced so its center sits at (dx, dy). |
| `gdsfactory.functions.path_length` | function | fully ported | The length of a point path, as `gf.functions.path_length`. |
| `gdsfactory.functions.radius_of_curvature` | function | fully ported | The radius of curvature at each interior point, as gdsfactory9's. |
| `gdsfactory.functions.remove_shapes_near_exclusion` | function | fully ported | A copy of `c` without target-layer shapes near the exclusion layer, as gdsfactory9's. |
| `gdsfactory.functions.rotate` | function | fully ported | A rotated copy of a component, as gdsfactory9's. |
| `gdsfactory.functions.rotate180` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.functions.rotate270` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.functions.rotate90` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.functions.sign_shape` | function | fully ported | The orientation sign of a polygon, as `gf.functions.sign_shape`. |
| `gdsfactory.functions.snap_angle` | function | fully ported | Snap an angle in degrees to 0/90/180/270, as `gf.functions.snap_angle`. |
| `gdsfactory.functions.trim` | function | fully ported | A copy of `component` clipped to `domain`, as gdsfactory9's `trim`. |
| `gdsfactory.generic_tech.klayout.drc.errors.errors` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.drc.errors.layer` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.drc.errors.nm` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.build_switches_string` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.check_drc_results` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.check_klayout_version` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.check_layout_path` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.generate_klayout_switches` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.get_rules_with_violations` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.get_run_top_cell_name` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.get_top_cell_names` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.main` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.run_check` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc.run_single_processor` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.build_switches_string` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.check_klayout_version` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.check_layout_type` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.check_lvs_results` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.generate_klayout_switches` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.get_run_top_cell_name` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.get_top_cell_names` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.main` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.lvs.run_lvs.run_check` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.generic_tech.klayout.python.kgdsfactory.shortcuts.set_shortcuts` | - | removed | gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself |
| `gdsfactory.get_active_pdk` | function | removed with an alternative | Use gf.get_technology() inside the build. |
| `gdsfactory.get_cell` | function | fully ported | Resolve a cell spec in the current build's context, as gdsfactory9's. |
| `gdsfactory.get_cells` | function | semi-ported |  |
| `gdsfactory.get_component` | function | fully ported | Resolve a cell factory and call it, returning its `Component`. |
| `gdsfactory.get_constant` | function | fully ported | A PDK constant by name, or the value itself, as gdsfactory9's. |
| `gdsfactory.get_cross_section` | function | fully ported | Resolve a cross-section spec in the current build's context. |
| `gdsfactory.get_cross_sections` | function | fully ported | Collect profile factories from modules, as gdsfactory9's. |
| `gdsfactory.get_factories.get_cells` | function | semi-ported |  |
| `gdsfactory.get_factories.get_cells_from_dict` | function | fully ported | The valid cell functions in a dict, as gdsfactory9's. |
| `gdsfactory.get_factories.is_cell` | function | fully ported | Whether a function is a gdsfactory10 cell, as gdsfactory9's ``is_cell``. |
| `gdsfactory.get_layer` | function | fully ported | A layer spec as the current build's context resolves it. |
| `gdsfactory.get_layer_info` | function | fully ported | A layer spec as a `LayerInfo`, as gdsfactory9's. |
| `gdsfactory.get_layer_name` | function | fully ported | The name bound to a layer spec, as gdsfactory9's. |
| `gdsfactory.get_layer_tuple` | function | fully ported | A layer spec as a `(layer, datatype)` pair, as gdsfactory9's. |
| `gdsfactory.get_netlist.ComponentNamer` | class | fully ported | Protocol for naming components in netlists. |
| `gdsfactory.get_netlist.CountedNamer` | class | fully ported | Names instances using their component name with numeric suffixes. |
| `gdsfactory.get_netlist.CountedNetlistNamer` | class | fully ported | Names cells with counting for uniqueness in recursive netlists. |
| `gdsfactory.get_netlist.ErrorBehavior` | function | fully ported |  |
| `gdsfactory.get_netlist.FlexiblePortMatcher` | class | fully ported | Matches ports by position and orientation, recording width mismatches. |
| `gdsfactory.get_netlist.Instance` | class | fully ported | Special type indicating an unconstrained type. |
| `gdsfactory.get_netlist.InstanceNamer` | class | fully ported | Protocol for naming instances in netlists. |
| `gdsfactory.get_netlist.MatchResult` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.get_netlist.NetlistNamer` | class | fully ported | Protocol for naming cells in recursive netlists. |
| `gdsfactory.get_netlist.OriginalNamer` | class | fully ported | Names instances using their original instance name. |
| `gdsfactory.get_netlist.PortCenterMatcher` | class | fully ported | Matches ports by cross-section and center position. |
| `gdsfactory.get_netlist.PortMatcher` | class | fully ported | Protocol for determining if two ports are connected. |
| `gdsfactory.get_netlist.SmartNamer` | class | fully ported | Names instances by component name if auto-generated, else the instance name. |
| `gdsfactory.get_netlist.SmartPortMatcher` | class | fully ported | Matches ports by cross-section, position, width and orientation. |
| `gdsfactory.get_netlist.cell_namer` | function | semi-ported |  |
| `gdsfactory.get_netlist.factory_namer` | function | semi-ported |  |
| `gdsfactory.get_netlist.function_namer` | function | semi-ported |  |
| `gdsfactory.get_netlist.get_netlist` | function | semi-ported | removed: on_multi_connect (a port joined to several others is a legitimate shared net (electrical nets join many ports); shorts and opens are LVS's to catch), port_matcher (connectivity is recorded at connect time and never inferred from coincident geometry, so there is no port matching to customize) |
| `gdsfactory.get_netlist.get_netlist_recursive` | function | semi-ported | removed: on_multi_connect (a port joined to several others is a legitimate shared net (electrical nets join many ports); shorts and opens are LVS's to catch), port_matcher (connectivity is recorded at connect time and never inferred from coincident geometry, so there is no port matching to customize) |
| `gdsfactory.get_padding_points` | function | semi-ported |  |
| `gdsfactory.gpdk` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``gpdk/__init__.py``. |
| `gdsfactory.gpdk.LAYER` | value | fully ported | A foundry's named layers, `name -> (layer, datatype)`: the Rust |
| `gdsfactory.gpdk.LAYER_CONNECTIVITY` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.gpdk.LAYER_STACK` | value | fully ported | A stack of levels, with a **live** `layers` mapping. |
| `gdsfactory.gpdk.PATH` | - | removed | gdsfactory10 has no global path set; the project and store own their paths |
| `gdsfactory.gpdk.PORT_LAYER_TO_TYPE` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.gpdk.PORT_MARKER_LAYER_TO_TYPE` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.gpdk.PORT_TYPE_TO_MARKER_LAYER` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.gpdk.RoutingStrategy` | function | fully ported |  |
| `gdsfactory.gpdk.get_generic_pdk` | function | removed with an alternative | Use gf.gpdk.TECH. |
| `gdsfactory.gpdk.get_klayout_pyxs.get_klayout_pyxs` | function | fully ported | The KLayout ``pyxs`` plugin script for the generic cross-section. |
| `gdsfactory.gpdk.get_klayout_pyxs.layer_to_string` | function | fully ported | A layer as KLayout's `layer/datatype` string. |
| `gdsfactory.gpdk.get_klayout_pyxs.nm` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.gpdk.layer_map.LAYER` | value | fully ported | A foundry's named layers, `name -> (layer, datatype)`: the Rust |
| `gdsfactory.gpdk.layer_map.Layer` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.gpdk.layer_stack.LAYER_STACK` | value | fully ported | A stack of levels, with a **live** `layers` mapping. |
| `gdsfactory.gpdk.layer_stack.LayerStackParameters` | class | fully ported | Values used by `get_layer_stack` and `get_process`. |
| `gdsfactory.gpdk.layer_stack.WAFER_STACK` | value | fully ported | A stack of levels, with a **live** `layers` mapping. |
| `gdsfactory.gpdk.layer_stack.get_layer_stack` | function | fully ported | The generic `LayerStack`, after the paper in the source. |
| `gdsfactory.gpdk.layer_stack.get_process` | function | fully ported | The generic process that generates `LAYER_STACK` from `WAFER_STACK`. |
| `gdsfactory.gpdk.layer_stack.nm` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.gpdk.simulation_settings.SIMULATION_SETTINGS_LUMERICAL_FDTD` | value | fully ported | Lumerical FDTD simulation settings, as gdsfactory9's. |
| `gdsfactory.gpdk.simulation_settings.SimulationSettingsLumericalFdtd` | class | fully ported | Lumerical FDTD simulation settings, as gdsfactory9's. |
| `gdsfactory.gpdk.simulation_settings.material_name_to_lumerical_default` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.gpdk.simulation_settings.materials_index` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.gpdk.simulation_settings.refractive_indices_nitride` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.gpdk.simulation_settings.refractive_indices_oxide` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.gpdk.simulation_settings.refractive_indices_silicon` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.gpdk.simulation_settings.si` | function | fully ported | Silicon's refractive index at `wav` (um), interpolated. |
| `gdsfactory.gpdk.simulation_settings.sin` | function | fully ported | Nitride's refractive index at `wav` (um), interpolated. |
| `gdsfactory.gpdk.simulation_settings.sio2` | function | fully ported | Oxide's refractive index at `wav` (um), interpolated. |
| `gdsfactory.gpdk.simulation_settings.wavelengths` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.grid` | function | fully ported | A component holding a 1D or 2D grid of components, as gdsfactory9's. |
| `gdsfactory.grid.grid` | function | fully ported | A component holding a 1D or 2D grid of components, as gdsfactory9's. |
| `gdsfactory.grid.grid_with_text` | function | fully ported | A grid of components with text labels, as gdsfactory9's. |
| `gdsfactory.grid_with_text` | function | fully ported | A grid of components with text labels, as gdsfactory9's. |
| `gdsfactory.import_gds` | function | semi-ported | removed: rename_duplicated_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with), skip_new_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with) |
| `gdsfactory.install.clone_or_update_repository` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.convert_py_to_ipynb` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.copy` | function | fully ported | Copy `src` to `dest`, overwriting, as gdsfactory9's. |
| `gdsfactory.install.get_klayout_path` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.home` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.install_gdsdiff` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.install_klayout_package` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.install_klayout_technology` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.make_link` | function | fully ported | Symlink `dest` to `src`, as gdsfactory9's. |
| `gdsfactory.install.py_files` | - | removed | gdsfactory10 does not install KLayout or its plugins; install them yourself and point the project at them |
| `gdsfactory.install.remove_path_or_dir` | function | fully ported | Remove a file, directory or symlink, as gdsfactory9's. |
| `gdsfactory.kcl` | value | fully ported | The global ``kcl`` (kfactory's ``KCLayout``): the store's grid. |
| `gdsfactory.kdb` | value | fully ported | gdsfactory9's ``kdb`` namespace: the simple klayout value types, and stubs. |
| `gdsfactory.kf` | value | fully ported | gdsfactory9's ``kf`` namespace, as stubs. |
| `gdsfactory.labels` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``labels/__init__.py``. |
| `gdsfactory.labels.add_label_ehva` | function | fully ported | Add an EHVA measurement label, as gdsfactory9's. |
| `gdsfactory.labels.add_label_json` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.labels.add_label_yaml` | function | fully ported | Add a measurement label to a component, as gdsfactory9's. |
| `gdsfactory.labels.add_label_yaml.add_label_json` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.labels.add_label_yaml.add_label_yaml` | function | fully ported | Add a measurement label to a component, as gdsfactory9's. |
| `gdsfactory.labels.add_labels.add_port_labels` | function | fully ported | Add a text label at each port's center, as gdsfactory9's. |
| `gdsfactory.labels.add_port_labels` | function | fully ported | Add a text label at each port's center, as gdsfactory9's. |
| `gdsfactory.labels.ehva.add_label_ehva` | function | fully ported | Add an EHVA measurement label, as gdsfactory9's. |
| `gdsfactory.labels.ehva.ignore` | value | fully ported | Built-in immutable sequence. |
| `gdsfactory.labels.ehva.prefix_to_type_default` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.labels.find_labels` | function | fully ported | An iterator of `(text, x, y, angle)` labels, as gdsfactory9's. |
| `gdsfactory.labels.ignore` | value | fully ported | Built-in immutable sequence. |
| `gdsfactory.labels.prefix_to_type_default` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.labels.write_labels` | function | fully ported | Write a GDS's labels to a CSV, as gdsfactory9's. |
| `gdsfactory.labels.write_labels.find_labels` | function | fully ported | An iterator of `(text, x, y, angle)` labels, as gdsfactory9's. |
| `gdsfactory.labels.write_labels.write_labels` | function | fully ported | Write a GDS's labels to a CSV, as gdsfactory9's. |
| `gdsfactory.labels.write_test_manifest` | function | fully ported | Write a CSV test manifest for a component, as gdsfactory9's. |
| `gdsfactory.labels.write_test_manifest.write_test_manifest` | function | fully ported | Write a CSV test manifest for a component, as gdsfactory9's. |
| `gdsfactory.logger` | value | fully ported | Instances of the Logger class represent a single logging channel. A |
| `gdsfactory.name.assert_first_letters_are_different` | function | fully ported | Raise if two kwargs share a first-letters shortening, as gdsfactory9's. |
| `gdsfactory.name.clean_name` | function | fully ported | Return a cell-name-safe string, as `gf.name.clean_name`. |
| `gdsfactory.name.clean_value` | function | fully ported | A value's cleaned, string form, as gdsfactory9's. |
| `gdsfactory.name.component_type_to_name` | value | fully ported | dict() -> new empty dictionary |
| `gdsfactory.name.dict2hash` | function | fully ported | A hash of the kwargs' names and cleaned values, as gdsfactory9's. |
| `gdsfactory.name.dict2name` | function | fully ported | A name from a dict, as gdsfactory9's. |
| `gdsfactory.name.get_component_name` | function | fully ported | A concatenated `Key_Value` name, as gdsfactory9's. |
| `gdsfactory.name.get_instance_name_from_alias` | function | semi-ported |  |
| `gdsfactory.name.get_instance_name_from_label` | function | semi-ported |  |
| `gdsfactory.name.get_name_short` | function | fully ported | Shorten a name over `max_cellname_length` with a hash suffix, as gdsfactory9's. |
| `gdsfactory.name.join_first_letters` | function | fully ported | Join the first letter of each underscore-separated word, as gdsfactory9's. |
| `gdsfactory.name.print_first_letters_warning` | function | fully ported | Print kwargs that share a first-letters shortening, as gdsfactory9's. |
| `gdsfactory.name.test_clean_name` | function | fully ported | Assert `clean_name` strips unsafe characters, as gdsfactory9's. |
| `gdsfactory.pack` | function | fully ported | Pack components into as few components as possible, as gdsfactory9's `pack`. |
| `gdsfactory.pack.TextFunction` | class | fully ported | Protocol for a text-component factory, as gdsfactory9's. |
| `gdsfactory.pack.pack` | function | fully ported | Pack components into as few components as possible, as gdsfactory9's `pack`. |
| `gdsfactory.path` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``path.py``. |
| `gdsfactory.path.Path` | class | fully ported | A polyline, gdsfactory10's stand-in for gdsfactory9's ``Path``. |
| `gdsfactory.path.PathFactory` | function | fully ported |  |
| `gdsfactory.path.T` | value | fully ported | Type variable. |
| `gdsfactory.path.adiabatic_polyfit_TE1550SOI_220nm` | value | fully ported | ndarray(shape, dtype=None, buffer=None, offset=0, strides=None, order=None) |
| `gdsfactory.path.along_path` | function | fully ported | A component with copies of `component` along the path `p`, as gdsfactory9's. |
| `gdsfactory.path.arc` | function | fully ported | A radial arc, as gdsfactory9's ``arc``. |
| `gdsfactory.path.euler` | function | fully ported | An Euler bend that transitions from straight to curved, as gdsfactory9's. |
| `gdsfactory.path.extrude` | function | semi-ported | alternative: layer->cross_section, width->cross_section; removed: all_angle (gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return), register_cross_section (a no-op in gdsfactory 9.51 too (its extrude never reads it); gdsfactory10 ports carry their own profile, so there is nothing to register) |
| `gdsfactory.path.extrude_transition` | function | semi-ported | removed: all_angle (gdsfactory10 has one Component type that holds all-angle geometry; there is no ComponentAllAngle to return) |
| `gdsfactory.path.reflect_points` | function | fully ported | Reflect points across the line `p1`-`p2`, as gdsfactory9's. |
| `gdsfactory.path.smooth` | function | fully ported | A smooth `Path` from a series of waypoints, as gdsfactory9's. |
| `gdsfactory.path.spiral_archimedean` | function | fully ported | An Archimedean spiral path, as gdsfactory9's. |
| `gdsfactory.path.straight` | function | fully ported | A straight path, as gdsfactory9's ``straight``. |
| `gdsfactory.path.topic` | function | fully ported | A Third Order Polynomial Interconnected Circular bend, as gdsfactory9's. |
| `gdsfactory.path.transition` | function | fully ported | A smoothly-transitioning `Transition` between two cross-sections. |
| `gdsfactory.path.transition_adiabatic` | function | fully ported | The points of an optimal adiabatic transition, as gdsfactory9's. |
| `gdsfactory.path.transition_asymmetric` | function | fully ported | A `TransitionAsymmetric` between two cross-sections, as gdsfactory9's. |
| `gdsfactory.path.transition_exponential` | function | fully ported | The function for an exponential width transition, as gdsfactory9's. |
| `gdsfactory.pdk.GenericConstants` | class | fully ported | The generic PDK's constants, as gdsfactory9's ``GenericConstants``. |
| `gdsfactory.pdk.Pdk` | class | removed with an alternative | Use gf.Technology with a module-level TECH binding. |
| `gdsfactory.pdk.component_settings` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.pdk.cross_section_settings` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.pdk.evanescent_coupler_sample` | function | fully ported | Evanescent coupler example. |
| `gdsfactory.pdk.extract_args_from_docstring` | function | fully ported | Settings from a uPDK-style function docstring, as gdsfactory9's. |
| `gdsfactory.pdk.get_active_pdk` | function | removed with an alternative | Use gf.get_technology() inside the build. |
| `gdsfactory.pdk.get_cell` | function | fully ported | Resolve a cell spec in the current build's context, as gdsfactory9's. |
| `gdsfactory.pdk.get_component` | function | fully ported | Resolve a cell factory and call it, returning its `Component`. |
| `gdsfactory.pdk.get_constant` | function | fully ported | A PDK constant by name, or the value itself, as gdsfactory9's. |
| `gdsfactory.pdk.get_cross_section` | function | fully ported | Resolve a cross-section spec in the current build's context. |
| `gdsfactory.pdk.get_layer` | function | fully ported | A layer spec as the current build's context resolves it. |
| `gdsfactory.pdk.get_layer_info` | function | fully ported | A layer spec as a `LayerInfo`, as gdsfactory9's. |
| `gdsfactory.pdk.get_layer_name` | function | fully ported | The name bound to a layer spec, as gdsfactory9's. |
| `gdsfactory.pdk.get_layer_stack` | function | fully ported | The current context's layer stack. |
| `gdsfactory.pdk.get_layer_tuple` | function | fully ported | A layer spec as a `(layer, datatype)` pair, as gdsfactory9's. |
| `gdsfactory.pdk.get_layer_views` | function | fully ported | The current context's layer views. |
| `gdsfactory.pdk.get_material_index` | function | fully ported | A material's index through the current build's context. |
| `gdsfactory.pdk.get_routing_strategies` | function | fully ported | The current context's routing strategies, as gdsfactory9's. |
| `gdsfactory.pdk.nm` | value | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.port` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``port.py``. |
| `gdsfactory.port.Port` | class | fully ported | A port, read-only: a component's or a placed reference's, in microns. |
| `gdsfactory.port.PortKwargs` | class | fully ported | Kwargs accepted when adding a port (gdsfactory9's ``PortKwargs``). |
| `gdsfactory.port.PortNotOnGridError` | class | fully ported | Raised when a port is off the grid (gdsfactory9's). |
| `gdsfactory.port.PortOrientationError` | class | fully ported | Raised for a bad port orientation (gdsfactory9's). |
| `gdsfactory.port.PortTypeError` | class | fully ported | Raised for a bad port type (gdsfactory9's). |
| `gdsfactory.port.auto_rename_ports` | function | fully ported | A copy of `component` with ports renumbered, as gdsfactory9's. |
| `gdsfactory.port.auto_rename_ports_counter_clockwise` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.auto_rename_ports_electrical` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.auto_rename_ports_layer_orientation` | function | fully ported | A copy of `component` with ports named by layer and orientation (`1_0_W0`). |
| `gdsfactory.port.auto_rename_ports_orientation` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.core_port` | function | fully ported | A port on the core alone, as gdsfactory9's. |
| `gdsfactory.port.csv2port` | function | fully ported | Ports read from a CSV file, as gdsfactory9's. |
| `gdsfactory.port.deco_rename_ports` | function | fully ported | A decorator that renames a factory's ports, as gdsfactory9's. |
| `gdsfactory.port.flipped` | function | fully ported | The same port facing the other way, as `gf.port.flipped`. |
| `gdsfactory.port.get_port_definitions` | function | fully ported | Port definitions as `add_port` calls, as gdsfactory9's. |
| `gdsfactory.port.get_ports_facing` | function | fully ported | The ports facing a direction (E/N/W/S), as `gf.port.get_ports_facing`. |
| `gdsfactory.port.get_ports_list` | function | semi-ported |  |
| `gdsfactory.port.map_ports_layer_to_orientation` | function | fully ported | A `{renamed: original}` mapping by layer and orientation (`1_0_W0`), as gdsfactory9's. |
| `gdsfactory.port.map_ports_to_orientation_ccw` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.map_ports_to_orientation_cw` | function | fully ported | A `{renamed: original}` port mapping clockwise, as gdsfactory9's. |
| `gdsfactory.port.move_copy` | function | fully ported | The port at a centre shifted by `(x, y)`, as `gf.port.move_copy`. |
| `gdsfactory.port.port_array` | function | fully ported | A list of ports placed in an array, as gdsfactory9's. |
| `gdsfactory.port.pprint_ports` | function | fully ported | Print the ports as a plain text table. |
| `gdsfactory.port.read_port_markers` | function | fully ported | A component of the port marker polygons, as gdsfactory9's. |
| `gdsfactory.port.rename_ports_by_orientation` | function | fully ported | A copy of `component` with ports named by orientation (E/N/W/S), as gdsfactory9's. |
| `gdsfactory.port.select_ports` | function | semi-ported |  |
| `gdsfactory.port.select_ports_electrical` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.select_ports_list` | function | semi-ported |  |
| `gdsfactory.port.select_ports_optical` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.select_ports_placement` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.port.sort_ports_clockwise` | function | fully ported | Ports in clockwise order around the component, as gdsfactory9's. |
| `gdsfactory.port.sort_ports_counter_clockwise` | function | fully ported | Ports in counter-clockwise order, as gdsfactory9's. |
| `gdsfactory.port.to_dict` | function | semi-ported |  |
| `gdsfactory.port.valid_error_types` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``read/__init__.py``. |
| `gdsfactory.read.cell_from_yaml_template` | - | removed | YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust `.pic.yml` importer |
| `gdsfactory.read.from_gdsdir` | function | fully ported | Merge a directory's GDS files into one component, as gdsfactory9's. |
| `gdsfactory.read.from_gdspaths` | function | fully ported | Merge components or GDS files into one component, as gdsfactory9's. |
| `gdsfactory.read.from_gdspaths.from_gdsdir` | function | fully ported | Merge a directory's GDS files into one component, as gdsfactory9's. |
| `gdsfactory.read.from_gdspaths.from_gdspaths` | function | fully ported | Merge components or GDS files into one component, as gdsfactory9's. |
| `gdsfactory.read.from_image` | function | fully ported | A component from an image file, as gdsfactory9's `from_image`. |
| `gdsfactory.read.from_np` | function | fully ported | A component from a 2D ndarray, as gdsfactory9's `from_np`. |
| `gdsfactory.read.from_np.compute_area_signed` | function | fully ported | The signed area of a ring (>= 0 is counter-clockwise), as gdsfactory9's. |
| `gdsfactory.read.from_np.from_image` | function | fully ported | A component from an image file, as gdsfactory9's `from_image`. |
| `gdsfactory.read.from_np.from_np` | function | fully ported | A component from a 2D ndarray, as gdsfactory9's `from_np`. |
| `gdsfactory.read.from_updk` | - | removed | gdsfactory10's importer is the Rust `.pic.yml` path (gdsfactory.read.from_yaml); the uPDK (OpenEPDA) importer is not carried |
| `gdsfactory.read.from_updk.from_updk` | - | removed | gdsfactory10's importer is the Rust `.pic.yml` path (gdsfactory.read.from_yaml); the uPDK (OpenEPDA) importer is not carried |
| `gdsfactory.read.from_yaml` | function | fully ported | A component from a `.pic.yml` netlist, as gdsfactory9's `from_yaml`. |
| `gdsfactory.read.from_yaml.ConnectionsByTransformedInst` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.read.from_yaml.LabelInstanceFunction` | class | fully ported | Protocol for labelling an instance, as gdsfactory9's. |
| `gdsfactory.read.from_yaml.PlacementConf` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.read.from_yaml.cell_from_yaml` | function | fully ported | A component factory from a `.pic.yml` netlist, as gdsfactory9's `cell_from_yaml`. |
| `gdsfactory.read.from_yaml.from_yaml` | function | fully ported | A component from a `.pic.yml` netlist, as gdsfactory9's `from_yaml`. |
| `gdsfactory.read.from_yaml.make_connection` | function | fully ported | Connect one instance's port to another's, as gdsfactory9's `make_connection`. |
| `gdsfactory.read.from_yaml.mirror` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.mirror_demo` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.pad_array` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.place` | - | removed | the `.pic.yml` importer is Rust (gdsfactory.read.from_yaml); the Python placement helper is obsolete |
| `gdsfactory.read.from_yaml.port_array_electrical` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.port_array_electrical2` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.port_array_optical` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.same_placement` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample2` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_2x2_connections` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_add_gratings` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_add_gratings_doe` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_all_angle` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_array` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_array_connect_error` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_connections` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_docstring` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_doe` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_doe_function` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_mirror` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_mirror_simple` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_mmis` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_pdk` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_pdk_mzi` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_pdk_mzi_lattice` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_pdk_mzi_settings` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_rotation` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_rotation_hacky` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_route_bundle_electrical` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_width_missmatch` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.sample_yaml_xmin` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml.transform_connections_dict` | function | fully ported | A `{source instance: connection}` dict, as gdsfactory9's. |
| `gdsfactory.read.from_yaml.valid_anchor_keywords` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read.from_yaml.valid_anchor_point_keywords` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read.from_yaml.valid_anchor_value_keywords` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read.from_yaml.valid_placement_keys` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read.from_yaml.valid_route_keys` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read.from_yaml.valid_top_level_keys` | value | fully ported | Built-in mutable sequence. |
| `gdsfactory.read.from_yaml.yaml_anchor` | value | fully ported | str(object='') -> str |
| `gdsfactory.read.from_yaml_gen.from_yaml_to_code` | - | removed | YAML-to-code generation needs PyYAML, which gdsfactory10 does not carry |
| `gdsfactory.read.from_yaml_template.cell_from_yaml_template` | - | removed | YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust `.pic.yml` importer |
| `gdsfactory.read.from_yaml_template.get_default_settings_dict` | function | fully ported | The `value` of each default setting, as gdsfactory9's. |
| `gdsfactory.read.from_yaml_template.split_default_settings_from_yaml` | function | fully ported | Split the `default_settings` block from the file body, as gdsfactory9's. |
| `gdsfactory.read.from_yaml_template.yaml_cell` | - | removed | YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust `.pic.yml` importer |
| `gdsfactory.read.import_gds` | function | semi-ported | removed: rename_duplicated_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with), skip_new_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with) |
| `gdsfactory.read.import_gds.import_gds` | function | semi-ported | removed: rename_duplicated_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with), skip_new_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with) |
| `gdsfactory.read.import_gds.import_gds_multiple_top_cells` | function | semi-ported | removed: rename_duplicated_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with), skip_new_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with) |
| `gdsfactory.read.import_gds.import_gds_with_conflicts` | function | fully ported | Read a layout file, as gdsfactory9's ``import_gds_with_conflicts``. |
| `gdsfactory.read.import_gds.kcell_to_component` | - | removed | gdsfactory10 has no kfactory cell; imported GDS comes back as gdsfactory10 components |
| `gdsfactory.read.import_gds_multiple_top_cells` | function | semi-ported | removed: rename_duplicated_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with), skip_new_cells (KLayout's conflict resolution applies to cells already in the target layout, and gdsfactory9 reads into a fresh temporary layout, so the option has no observable effect in 9.51 either; gdsfactory10 reads each file on its own, with no shared layout to conflict with) |
| `gdsfactory.routing` | value | fully ported | `gdsfactory.routing`: the gdsfactory9 routers as a spine plus a materializer. |
| `gdsfactory.routing.LoopPosition` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.routing.LoopSide` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.routing.PathLengthConfig` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.routing.add_electrical_pads_shortest` | function | fully ported | A component with a pad by each electrical port, as gdsfactory9's. |
| `gdsfactory.routing.add_electrical_pads_shortest.add_electrical_pads_shortest` | function | fully ported | A component with a pad by each electrical port, as gdsfactory9's. |
| `gdsfactory.routing.add_electrical_pads_top` | function | fully ported | A component with its electrical ports routed to a pad array, as gdsfactory9's. |
| `gdsfactory.routing.add_electrical_pads_top.add_electrical_pads_top` | function | fully ported | A component with its electrical ports routed to a pad array, as gdsfactory9's. |
| `gdsfactory.routing.add_electrical_pads_top_dc` | function | semi-ported | alternative: auto_taper_taper->taper, layer->cross_section; pending: path_length_matching_config; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), bend (gdsfactory10's electrical route is a mitered polygon — it places no bend cells), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), min_straight_taper (gdsfactory10's electrical route is one polygon: it has no long straights to taper), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), radius (gdsfactory10's electrical route is a straight mitered wire with no bend radius), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (route_bundle_electrical is already the electrical model), sbend (a wire with zero bend radius never needs an S-bend fallback), straight (gdsfactory10's electrical route is a mitered polygon — it places no straight cells) |
| `gdsfactory.routing.add_electrical_pads_top_dc.add_electrical_pads_top_dc` | function | semi-ported | alternative: auto_taper_taper->taper, layer->cross_section; pending: path_length_matching_config; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), bend (gdsfactory10's electrical route is a mitered polygon — it places no bend cells), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), min_straight_taper (gdsfactory10's electrical route is one polygon: it has no long straights to taper), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), radius (gdsfactory10's electrical route is a straight mitered wire with no bend radius), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (route_bundle_electrical is already the electrical model), sbend (a wire with zero bend radius never needs an S-bend fallback), straight (gdsfactory10's electrical route is a mitered polygon — it places no straight cells) |
| `gdsfactory.routing.add_fiber_array` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_fiber_array.add_fiber_array` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_fiber_single` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_fiber_single.add_fiber_single` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_pads.add_pads_bot` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_pads.add_pads_top` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_pads_bot` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.add_pads_top` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching; kept in the signature for gdsfactory9's positional order, and not forwarded), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the pads; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the pads; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.auto_taper.add_auto_tapers` | function | fully ported | Add tapers to the ports of a component, as gdsfactory9's. |
| `gdsfactory.routing.auto_taper.auto_taper_to_cross_section` | function | fully ported | Taper a port to a cross-section, as gdsfactory9's. |
| `gdsfactory.routing.factories.routing_strategies` | value | fully ported | The routing strategies, built on first use to avoid an import cycle. |
| `gdsfactory.routing.factories.support_nets` | function | fully ported | Adapt a `ports1`/`ports2` bundle router to also accept schematic nets. |
| `gdsfactory.routing.fanout2x2` | function | fully ported | Fan a 2x2 component's ports out with four S-bends, as `gf.routing.fanout2x2`. |
| `gdsfactory.routing.fanout2x2.fanout2x2` | function | fully ported | Fan a 2x2 component's ports out with four S-bends, as `gf.routing.fanout2x2`. |
| `gdsfactory.routing.resolve_pin_pair` | function | fully ported | The closest `(port_from_a, port_from_b)` pair, as gdsfactory9's. |
| `gdsfactory.routing.resolve_pins` | function | fully ported | Resolve pin lists to port lists, as gdsfactory9's. |
| `gdsfactory.routing.resolve_pins.resolve_pin_pair` | function | fully ported | The closest `(port_from_a, port_from_b)` pair, as gdsfactory9's. |
| `gdsfactory.routing.resolve_pins.resolve_pins` | function | fully ported | Resolve pin lists to port lists, as gdsfactory9's. |
| `gdsfactory.routing.route_astar` | function | semi-ported |  |
| `gdsfactory.routing.route_astar.Node` | class | fully ported | A point on the A* grid (gdsfactory9's ``Node``). |
| `gdsfactory.routing.route_astar.ROUTE_BUNDLE_KWARGS` | value | fully ported | Build an unordered collection of unique elements. |
| `gdsfactory.routing.route_astar.astar_grid` | function | fully ported | A shortest Manhattan grid path, as gdsfactory9's ``astar_grid``. |
| `gdsfactory.routing.route_astar.count_bends` | function | semi-ported |  |
| `gdsfactory.routing.route_astar.get_route_bend_count` | function | fully ported | The number of 90° bends in a route, as gdsfactory9's. |
| `gdsfactory.routing.route_astar.nearest_open_node` | function | fully ported | The closest unblocked grid node (local BFS), as gdsfactory9's. |
| `gdsfactory.routing.route_astar.path_from_nodes` | function | semi-ported | removed: G (gdsfactory10 does not depend on networkx — it takes the blocked grid alone) |
| `gdsfactory.routing.route_astar.route_astar` | function | semi-ported |  |
| `gdsfactory.routing.route_astar.route_astar_single` | function | semi-ported |  |
| `gdsfactory.routing.route_astar.route_astar_waypoints` | function | semi-ported | removed: G (gdsfactory10 does not depend on networkx — it builds the graph itself) |
| `gdsfactory.routing.route_astar.simplify_path` | function | fully ported | Douglas-Peucker-simplified waypoints, as gdsfactory9's. |
| `gdsfactory.routing.route_bundle` | function | semi-ported | alternative: layer->cross_section, port1->ports1, port2->ports2, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), collision_check_layers (gdsfactory10 routes do not collision-check), layer_transitions (gdsfactory10 has no layer-transition model), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), name (only names kfactory constraints, which gdsfactory10 does not have) |
| `gdsfactory.routing.route_bundle.OpticalManhattanRoute` | class | fully ported | Special type indicating an unconstrained type. |
| `gdsfactory.routing.route_bundle.TOLERANCE` | value | fully ported | int([x]) -> integer |
| `gdsfactory.routing.route_bundle.get_min_spacing` | function | fully ported | The vertical room a fanout needs, as gdsfactory9's `get_min_spacing`. |
| `gdsfactory.routing.route_bundle.route_bundle` | function | semi-ported | alternative: layer->cross_section, port1->ports1, port2->ports2, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), collision_check_layers (gdsfactory10 routes do not collision-check), layer_transitions (gdsfactory10 has no layer-transition model), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), name (only names kfactory constraints, which gdsfactory10 does not have) |
| `gdsfactory.routing.route_bundle.route_bundle_electrical` | function | semi-ported | alternative: auto_taper_taper->taper, layer->cross_section, port1->ports1, port2->ports2; pending: path_length_matching_config; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), bend (gdsfactory10's electrical route is a mitered polygon — it places no bend cells), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), min_straight_taper (gdsfactory10's electrical route is one polygon: it has no long straights to taper), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port_type (a route's port type is its cross-section's domain), radius (gdsfactory10's electrical route is a straight mitered wire with no bend radius), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (route_bundle_electrical is already the electrical model), sbend (a wire with zero bend radius never needs an S-bend fallback), straight (gdsfactory10's electrical route is a mitered polygon — it places no straight cells) |
| `gdsfactory.routing.route_bundle_all_angle` | function | semi-ported |  |
| `gdsfactory.routing.route_bundle_all_angle.route_bundle_all_angle` | function | semi-ported |  |
| `gdsfactory.routing.route_bundle_electrical` | function | semi-ported | alternative: auto_taper_taper->taper, layer->cross_section, port1->ports1, port2->ports2; pending: path_length_matching_config; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), bend (gdsfactory10's electrical route is a mitered polygon — it places no bend cells), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), min_straight_taper (gdsfactory10's electrical route is one polygon: it has no long straights to taper), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port_type (a route's port type is its cross-section's domain), radius (gdsfactory10's electrical route is a straight mitered wire with no bend radius), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (route_bundle_electrical is already the electrical model), sbend (a wire with zero bend radius never needs an S-bend fallback), straight (gdsfactory10's electrical route is a mitered polygon — it places no straight cells) |
| `gdsfactory.routing.route_bundle_sbend` | function | fully ported | Sbend routes between two bundles, as gdsfactory9's. |
| `gdsfactory.routing.route_bundle_sbend.route_bundle_sbend` | function | fully ported | Sbend routes between two bundles, as gdsfactory9's. |
| `gdsfactory.routing.route_dubins` | function | semi-ported |  |
| `gdsfactory.routing.route_dubins.arrow_orientation` | function | fully ported | The `(x, y)` offsets orienting an arrow at `angle`, as gdsfactory9's. |
| `gdsfactory.routing.route_dubins.dubins_path` | function | fully ported | The Dubins path between two points, as gdsfactory9's. |
| `gdsfactory.routing.route_dubins.dubins_path_length` | function | fully ported | The length of a Dubins path, as gdsfactory9's. |
| `gdsfactory.routing.route_dubins.general_planner` | function | fully ported | The optimal path between two points for one Dubins planner. |
| `gdsfactory.routing.route_dubins.linear` | function | fully ported | Points on the line between `start` and `end`, as gdsfactory9's. |
| `gdsfactory.routing.route_dubins.mod_to_pi` | function | fully ported | Normalize an angle to the range `[0, 2*pi)`. |
| `gdsfactory.routing.route_dubins.pi_to_pi` | function | fully ported | Constrain an angle to the range `[-pi, pi]`. |
| `gdsfactory.routing.route_dubins.place_dubins_path` | function | semi-ported |  |
| `gdsfactory.routing.route_dubins.route_dubins` | function | semi-ported |  |
| `gdsfactory.routing.route_fiber_array.route_fiber_array` | function | semi-ported | alternative: layer->cross_section; pending: min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port1 is passed as well), port2 (the routes run from the selected ports to the gratings; gdsfactory9 raises when port2 is passed as well), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_ports_to_side` | function | semi-ported | alternative: layer->cross_section, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well), port2 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_ports_to_side.route_ports_to_side` | function | semi-ported | alternative: layer->cross_section, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well), port2 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_ports_to_side.route_ports_to_x` | function | semi-ported | alternative: layer->cross_section, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well), port2 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_ports_to_side.route_ports_to_y` | function | semi-ported | alternative: layer->cross_section, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well), port2 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_ports_to_side.sort_key_east_to_west` | function | fully ported |  |
| `gdsfactory.routing.route_ports_to_side.sort_key_north_to_south` | function | fully ported |  |
| `gdsfactory.routing.route_ports_to_side.sort_key_south_to_north` | function | fully ported |  |
| `gdsfactory.routing.route_ports_to_side.sort_key_west_to_east` | function | fully ported |  |
| `gdsfactory.routing.route_ports_to_x` | function | semi-ported | alternative: layer->cross_section, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well), port2 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_ports_to_y` | function | semi-ported | alternative: layer->cross_section, route_width->cross_section; pending: auto_taper, min_straight_taper, path_length_matching_config, sbend, taper; removed: allow_layer_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce layer matching), allow_type_mismatch (a route's port type is its cross-section's domain), allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), auto_taper_taper (deprecated in gdsfactory9 in favour of layer_transitions, which gdsfactory10 does not model), collision_check_layers (gdsfactory10 routes do not collision-check), constraints (kfactory solver constraint objects; gdsfactory10 has no constraint solver to hand them to), layer_transitions (gdsfactory10 has no layer-transition model), name (only names kfactory constraints, which gdsfactory10 does not have), on_collision (gdsfactory10 routes do not collision-check), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port1 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port1 is passed as well), port2 (each route runs from one of `ports` to its side anchor; gdsfactory9 raises when port2 is passed as well), port_type (a route's port type is its cross-section's domain), raise_on_error (gdsfactory10 routes place or raise — there is no error policy), router (use route_bundle_electrical for the electrical model) |
| `gdsfactory.routing.route_quad` | function | semi-ported | review: manhattan_target_step |
| `gdsfactory.routing.route_quad.route_quad` | function | semi-ported | removed: manhattan_target_step (gdsfactory9's has no effect: both of its branches add the same four-vertex polygon) |
| `gdsfactory.routing.route_sharp` | function | fully ported | Returns Component route between ports. |
| `gdsfactory.routing.route_sharp.path_C` | function | fully ported | Return waypoint path between port1 and port2 in a C shape. Useful when ports are parallel and face away from each other. |
| `gdsfactory.routing.route_sharp.path_J` | function | fully ported | Return waypoint path between port1 and port2 in a J shape. |
| `gdsfactory.routing.route_sharp.path_L` | function | fully ported | Return waypoint path between port1 and port2 in an L shape. |
| `gdsfactory.routing.route_sharp.path_U` | function | fully ported | Return waypoint path between port1 and port2 in a U shape. |
| `gdsfactory.routing.route_sharp.path_V` | function | fully ported | Return waypoint path between port1 and port2 in a V shape. |
| `gdsfactory.routing.route_sharp.path_Z` | function | fully ported | Return waypoint path between port1 and port2 in a Z shape. |
| `gdsfactory.routing.route_sharp.path_manhattan` | function | fully ported | Return waypoint path between port1 and port2 using manhattan routing. |
| `gdsfactory.routing.route_sharp.path_straight` | function | fully ported | Return waypoint path between port1 and port2 in a straight line. |
| `gdsfactory.routing.route_sharp.route_sharp` | function | fully ported | Returns Component route between ports. |
| `gdsfactory.routing.route_single` | function | semi-ported | alternative: layer->cross_section; removed: allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), layer_transitions (gdsfactory10 has no layer-transition model), on_collision (gdsfactory10 routes do not collision-check), on_error (gdsfactory10 routes place or raise — there is no error policy), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port_type (a route's port type is its cross-section's domain), route_width (the route width comes from the cross-section); review: auto_taper, steps |
| `gdsfactory.routing.route_single.route_single` | function | semi-ported | alternative: layer->cross_section; removed: allow_width_mismatch (gdsfactory10 pairs ports by geometry — it does not enforce width matching), layer_transitions (gdsfactory10 has no layer-transition model), on_collision (gdsfactory10 routes do not collision-check), on_error (gdsfactory10 routes place or raise — there is no error policy), on_placer_error (gdsfactory10 routes place or raise — there is no placer callback), port_type (a route's port type is its cross-section's domain), route_width (the route width comes from the cross-section) |
| `gdsfactory.routing.route_single.route_single_electrical` | function | fully ported | Place one metal route between two ports, as `gf.routing.route_single_electrical`. |
| `gdsfactory.routing.route_single_electrical` | function | fully ported | Place one metal route between two ports, as `gf.routing.route_single_electrical`. |
| `gdsfactory.routing.route_single_sbend` | function | semi-ported |  |
| `gdsfactory.routing.route_single_sbend.add_straight` | function | fully ported | Add a straight of `length` to a port and return its far port, as gdsfactory9's. |
| `gdsfactory.routing.route_single_sbend.route_bundle_sbend` | function | semi-ported |  |
| `gdsfactory.routing.route_single_sbend.route_single_sbend` | function | semi-ported |  |
| `gdsfactory.routing.route_south` | function | semi-ported | review: auto_taper |
| `gdsfactory.routing.route_south.route_south` | function | semi-ported |  |
| `gdsfactory.routing.sort_ports` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``routing/sort_ports.py``. |
| `gdsfactory.routing.sort_ports.get_port_x` | function | fully ported | A port's center x, as gdsfactory9's. |
| `gdsfactory.routing.sort_ports.get_port_y` | function | fully ported | A port's center y, as gdsfactory9's. |
| `gdsfactory.routing.sort_ports.sort_ports` | function | fully ported | Two sorted port lists, as `gf.routing.sort_ports.sort_ports`. |
| `gdsfactory.routing.sort_ports.sort_ports_x` | function | fully ported | Ports sorted west-to-east by center x, as gdsfactory9's. |
| `gdsfactory.routing.sort_ports.sort_ports_y` | function | fully ported | Ports sorted south-to-north by center y, as gdsfactory9's. |
| `gdsfactory.routing.utils` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``routing/utils.py``. |
| `gdsfactory.routing.utils.BendPortTypeError` | class | fully ported | Raised when a bend cannot be placed on a route (gdsfactory9's). |
| `gdsfactory.routing.utils.RouteWarning` | class | fully ported | A routing warning (gdsfactory9's ``RouteWarning``). |
| `gdsfactory.routing.utils.check_ports_have_equal_spacing` | function | fully ported | The port separation, raising unless it is constant, as gdsfactory9's. |
| `gdsfactory.routing.utils.direction_ports_from_list_ports` | function | fully ported | Ports grouped E/N/W/S, each sorted like gdsfactory9's. |
| `gdsfactory.routing.utils.get_default_bend` | function | fully ported | The default bend for a Manhattan route, as gdsfactory9's. |
| `gdsfactory.routing.utils.get_list_ports_angle` | function | fully ported | The shared orientation of a list of ports, as gdsfactory9's. |
| `gdsfactory.routing.utils.validate_bend90` | function | fully ported | Raise unless a bend can be placed on a route, as gdsfactory9's. |
| `gdsfactory.routing.validation.is_invalid_bundle_topology` | function | fully ported | Whether a bundle is topologically unroutable without crossings, as gdsfactory9's. |
| `gdsfactory.routing.validation.make_error_traces` | function | fully ported | Warn and draw error traces between port pairs, as gdsfactory9's. |
| `gdsfactory.schematic.Array` | function | fully ported |  |
| `gdsfactory.schematic.Bundle` | class | fully ported | A routing bundle, as gdsfactory9's. |
| `gdsfactory.schematic.GridArray` | class | fully ported | A non-orthogonal grid array config, as gdsfactory9's. |
| `gdsfactory.schematic.Instance` | class | fully ported | An instance of a component, as gdsfactory9's. |
| `gdsfactory.schematic.Link` | class | fully ported | A link between two instances, as gdsfactory9's. |
| `gdsfactory.schematic.Net` | class | fully ported | A net between two ports, as gdsfactory9's. |
| `gdsfactory.schematic.Netlist` | class | fully ported | A netlist-defined component, as gdsfactory9's. |
| `gdsfactory.schematic.OrthogonalGridArray` | class | fully ported | An orthogonal grid array config, as gdsfactory9's. |
| `gdsfactory.schematic.Placement` | class | fully ported | A placement of an instance, as gdsfactory9's. |
| `gdsfactory.schematic.Schematic` | class | fully ported | A schematic, as gdsfactory9's, filled from the Rust circuit. |
| `gdsfactory.schematic.plot_graphviz` | function | semi-ported |  |
| `gdsfactory.schematic.to_graphviz` | function | semi-ported |  |
| `gdsfactory.schematic.to_yaml_graph_networkx` | function | semi-ported |  |
| `gdsfactory.schematic.write_schema` | function | semi-ported |  |
| `gdsfactory.schematic_cell` | function | fully ported | gdsfactory9's `schematic_cell`; gdsfactory10 cannot realize a Python `Schematic` |
| `gdsfactory.serialization.DEFAULT_SERIALIZATION_MAX_DIGITS` | value | fully ported | int([x]) -> integer |
| `gdsfactory.serialization.clean_dict` | function | semi-ported |  |
| `gdsfactory.serialization.clean_value_json` | function | semi-ported |  |
| `gdsfactory.serialization.clean_value_name` | function | fully ported | A valid Python variable name for a value, as gdsfactory9's. |
| `gdsfactory.serialization.clean_value_partial` | function | semi-ported |  |
| `gdsfactory.serialization.complex_encoder` | function | semi-ported |  |
| `gdsfactory.serialization.get_hash` | function | fully ported | A short hash of a value's cleaned name, as gdsfactory9's. |
| `gdsfactory.serialization.get_string` | function | fully ported | A JSON string of a value, as gdsfactory9's. |
| `gdsfactory.show` | function | semi-ported | alternative: layout->component; removed: library_save_options (a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options), markers (KLayout marker shapes and lay.Marker configs; gdsfactory10 has no kdb shapes or KLayout session to draw them in), save_options (a kdb.SaveLayoutOptions; gdsfactory10 writes the layout with its own writer, which takes no KLayout options), use_libraries (saves other KCLayouts as KLayout libraries; gdsfactory10 has no KCLayout registry, so every placed cell is written into the one file) |
| `gdsfactory.snap` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``snap.py``. |
| `gdsfactory.snap.Value` | function | fully ported |  |
| `gdsfactory.snap.assert_on_1nm_grid` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.snap.assert_on_2nm_grid` | function | fully ported | Create a new function with partial application of the given arguments |
| `gdsfactory.snap.assert_on_2x_grid` | function | fully ported | Raise unless a length is on the 2x grid, as gdsfactory9's. |
| `gdsfactory.snap.assert_on_grid` | function | fully ported | Raise unless a length is on the grid, as `gf.snap.assert_on_grid`. |
| `gdsfactory.snap.is_on_grid` | function | fully ported | Whether a length is on the grid, as `gf.snap.is_on_grid`. |
| `gdsfactory.snap.snap_to_grid` | function | fully ported | Snap `x` to the grid, as `gf.snap.snap_to_grid`. |
| `gdsfactory.snap.snap_to_grid2x` | function | fully ported | Snap a length to the 2x grid, as gdsfactory9's. |
| `gdsfactory.snap.warn_if_not_on_grid` | function | fully ported | Warn if a length is off the grid, as gdsfactory9's. |
| `gdsfactory.symbols.ToSymbol` | class | fully ported | Protocol for a component-to-symbol function, as gdsfactory9's. |
| `gdsfactory.symbols.floorplan_with_block_letters` | function | fully ported | A symbol keeping the component floorplan, as gdsfactory9's. |
| `gdsfactory.symbols.symbol` | - | removed | it was `gdsfactory.cell` under another name; decorate with `@gf.cell` |
| `gdsfactory.symbols.symbol_from_cell` | function | fully ported | A symbol function for a component function, as gdsfactory9's. |
| `gdsfactory.technology` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``technology/__init__.py``. |
| `gdsfactory.technology.AbstractLayer` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.technology.AsymmetricVariation` | class | fully ported | Two-sided spread with explicit best, nominal, and worst values. |
| `gdsfactory.technology.DerivedLayer` | class | fully ported | A boolean operation between two layers. |
| `gdsfactory.technology.LayerLevel` | class | fully ported | One fabricated layer. |
| `gdsfactory.technology.LayerMap` | class | fully ported | A foundry's named layers, `name -> (layer, datatype)`. |
| `gdsfactory.technology.LayerStack` | class | fully ported | A stack of levels, with a **live** `layers` mapping. |
| `gdsfactory.technology.LayerView` | class | fully ported | One layer's look, as gdsfactory9's `LayerView`. |
| `gdsfactory.technology.LayerViews` | class | fully ported | A set of layer views, as gdsfactory9's `LayerViews`. |
| `gdsfactory.technology.LogicalLayer` | class | fully ported | A physical layer, by name, pair or number. |
| `gdsfactory.technology.NormalVariation` | class | fully ported | Gaussian spread around an attached nominal value. |
| `gdsfactory.technology.UniformVariation` | class | fully ported | Bounded uniform spread around an attached nominal value. |
| `gdsfactory.technology.Variation` | function | fully ported |  |
| `gdsfactory.technology.color_utils.ensure_six_digit_hex_color` | function | fully ported | A `#rrggbb` color string, as gdsfactory9's. |
| `gdsfactory.technology.klayout_tech.KLayoutTechnology` | - | removed | gdsfactory10 does not depend on klayout; there is no KLayoutTechnology |
| `gdsfactory.technology.klayout_tech.prefix_d25` | value | fully ported | str(object='') -> str |
| `gdsfactory.technology.klayout_tech.suffix_d25` | value | fully ported | str(object='') -> str |
| `gdsfactory.technology.layer_map.LayerMap` | class | fully ported | A foundry's named layers, `name -> (layer, datatype)`. |
| `gdsfactory.technology.layer_map.lyp_to_dataclass` | function | fully ported | A Python `LayerMap` script from a KLayout `.lyp` file, as gdsfactory9's. |
| `gdsfactory.technology.layer_stack.AbstractLayer` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.technology.layer_stack.BroadLayer` | value | fully ported | str(object='') -> str |
| `gdsfactory.technology.layer_stack.DerivedLayer` | class | fully ported | A boolean operation between two layers. |
| `gdsfactory.technology.layer_stack.LayerLevel` | class | fully ported | One fabricated layer. |
| `gdsfactory.technology.layer_stack.LayerStack` | class | fully ported | A stack of levels, with a **live** `layers` mapping. |
| `gdsfactory.technology.layer_stack.LogicalLayer` | class | fully ported | A physical layer, by name, pair or number. |
| `gdsfactory.technology.layer_stack.T` | value | fully ported | Type variable. |
| `gdsfactory.technology.layer_stack.get_component_with_derived_layers` | function | fully ported | A component with its derived layers, as gdsfactory9's. |
| `gdsfactory.technology.layer_views.HatchPattern` | class | fully ported | A KLayout hatch pattern, as gdsfactory9's `HatchPattern`. |
| `gdsfactory.technology.layer_views.IncEx` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.technology.layer_views.Layer` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.technology.layer_views.LayerView` | class | fully ported | One layer's look, as gdsfactory9's `LayerView`. |
| `gdsfactory.technology.layer_views.LayerViews` | class | fully ported | A set of layer views, as gdsfactory9's `LayerViews`. |
| `gdsfactory.technology.layer_views.LineStyle` | class | fully ported | A KLayout line style, as gdsfactory9's `LineStyle`. |
| `gdsfactory.technology.layer_views.PathLike` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.technology.layer_views.test_load_lyp` | function | fully ported | Load a minimal `.lyp` and assert it has layer views, as gdsfactory9's. |
| `gdsfactory.technology.lyp_to_dataclass` | function | fully ported | A Python `LayerMap` script from a KLayout `.lyp` file, as gdsfactory9's. |
| `gdsfactory.technology.processes.Anneal` | class | fully ported | Thermal diffusion of impurities and healing of defects. |
| `gdsfactory.technology.processes.ArbitraryStep` | class | fully ported | An arbitrary process step. |
| `gdsfactory.technology.processes.DopingConstant` | class | fully ported | Constant doping for simplified processes. |
| `gdsfactory.technology.processes.Etch` | class | fully ported | Masking plus removal of material plus strip. |
| `gdsfactory.technology.processes.Grow` | class | fully ported | Masking plus addition of material plus liftoff. |
| `gdsfactory.technology.processes.ImplantGaussian` | class | fully ported | Masking plus Gaussian ion implantation plus strip. |
| `gdsfactory.technology.processes.ImplantPhysical` | class | fully ported | Masking plus physical ion implantation plus strip. |
| `gdsfactory.technology.processes.Lithography` | class | fully ported | A lithography step: a logical mask from one or many layers. |
| `gdsfactory.technology.processes.Planarize` | class | fully ported | Chip planarization, clipping the structure above some height. |
| `gdsfactory.technology.processes.ProcessStep` | class | fully ported | Generic process step. |
| `gdsfactory.technology.variation.AsymmetricVariation` | class | fully ported | Two-sided spread with explicit best, nominal, and worst values. |
| `gdsfactory.technology.variation.NormalVariation` | class | fully ported | Gaussian spread around an attached nominal value. |
| `gdsfactory.technology.variation.UniformVariation` | class | fully ported | Bounded uniform spread around an attached nominal value. |
| `gdsfactory.technology.variation.Variation` | function | fully ported |  |
| `gdsfactory.technology.xml_utils.make_pretty_xml` | function | fully ported | Pretty-print an ElementTree element as bytes, as gdsfactory9's. |
| `gdsfactory.technology.xml_utils.strip_xml` | function | fully ported | Strip excess whitespace text nodes from an XML DOM, as gdsfactory9's. |
| `gdsfactory.technology.yaml_utils.TechnologyDumper` | - | removed | gdsfactory10 does not carry Python YAML; the Rust layer-stack crate owns the YAML |
| `gdsfactory.technology.yaml_utils.add_color_yaml_representer` | - | removed | gdsfactory10 does not carry Python YAML; the Rust layer-stack crate owns the YAML |
| `gdsfactory.technology.yaml_utils.add_multiline_str_yaml_representer` | - | removed | gdsfactory10 does not carry Python YAML; the Rust layer-stack crate owns the YAML |
| `gdsfactory.technology.yaml_utils.add_tuple_yaml_representer` | - | removed | gdsfactory10 does not carry Python YAML; the Rust layer-stack crate owns the YAML |
| `gdsfactory.typings` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``typings.py``. |
| `gdsfactory.typings.Anchor` | function | fully ported |  |
| `gdsfactory.typings.AngleInDegrees` | class | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.typings.AnyComponent` | class | fully ported | [`gdsf_sdk::Component`], which holds the geometry, ports and references |
| `gdsfactory.typings.AnyComponentFactory` | function | fully ported |  |
| `gdsfactory.typings.AnyComponentPostProcess` | function | fully ported |  |
| `gdsfactory.typings.AnyComponentT` | value | fully ported | Type variable. |
| `gdsfactory.typings.Array` | class | fully ported | An ndarray whose element type is set by its subscript. |
| `gdsfactory.typings.ArrayMeta` | class | fully ported | Metaclass giving `Array[t]` (gdsfactory9's pydantic `Array`). |
| `gdsfactory.typings.Axis` | function | fully ported |  |
| `gdsfactory.typings.BoundingBox` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.BoundingBoxes` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.CellAllAngleSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.CellSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentAllAngleFactory` | function | fully ported |  |
| `gdsfactory.typings.ComponentAllAngleSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentBaseFactory` | function | fully ported |  |
| `gdsfactory.typings.ComponentFactories` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.ComponentFactory` | function | fully ported |  |
| `gdsfactory.typings.ComponentFactoryDict` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.ComponentOrPath` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentOrReference` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentParams` | value | fully ported | Parameter specification variable. |
| `gdsfactory.typings.ComponentSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentSpecDict` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.ComponentSpecOrComponent` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentSpecOrList` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ComponentSpecs` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.ComponentSpecsOrComponents` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.ConductorConductorName` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.ConductorViaConductorName` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.ConnectivitySpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.Coordinate` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Coordinates` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.CornerMode` | class | fully ported | Corner mode for a path's bends (gdsfactory9's). |
| `gdsfactory.typings.CrossSectionFactory` | function | fully ported |  |
| `gdsfactory.typings.CrossSectionSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.Delta` | class | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.typings.ExtrusionPorts` | class | fully ported | Optional main-port type override for straight and circular-bend cells. |
| `gdsfactory.typings.Float2` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Float3` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Floats` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.IOPorts` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Instance` | class | fully ported | A reference placed in a component, returned by `add_ref` and `<<`: read |
| `gdsfactory.typings.InstanceOrVInstance` | class | fully ported | A reference placed in a component, returned by `add_ref` and `<<`: read |
| `gdsfactory.typings.Int2` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Int3` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Ints` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.Layer` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.LayerEnum` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.typings.LayerSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.LayerSpecs` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.LayerTransitions` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.Layers` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.MaterialSpec` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.Metadata` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.MultiCrossSectionAngleSpec` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.NSEW` | function | fully ported |  |
| `gdsfactory.typings.NameToFunctionDict` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.Number` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.OffsetFunction` | function | fully ported |  |
| `gdsfactory.typings.PathType` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.PathTypes` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.Pin` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.typings.Pins` | class | removed with an alternative | gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead |
| `gdsfactory.typings.PixelBufferOptions` | class | fully ported | Options for KLayout's `get_pixels_with_options` (gdsfactory9's). |
| `gdsfactory.typings.Port` | class | fully ported | A port, read-only: a component's or a placed reference's, in microns. |
| `gdsfactory.typings.PortDict` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.PortFactory` | function | fully ported |  |
| `gdsfactory.typings.PortName` | class | fully ported | str(object='') -> str |
| `gdsfactory.typings.PortNames` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.PortSymmetries` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.PortType` | class | fully ported | str(object='') -> str |
| `gdsfactory.typings.PortTypes` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.Ports` | class | fully ported | Ports by name, in order: `ports["o1"]`, `ports[0]`, `for port in ports`, |
| `gdsfactory.typings.PortsDict` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.PortsDictGeneric` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.PortsFactory` | function | fully ported |  |
| `gdsfactory.typings.Position` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.PostProcess` | value | fully ported | Represent a PEP 604 union type |
| `gdsfactory.typings.PostProcesses` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.Radius` | class | fully ported | Convert a string or number to a floating-point number, if possible. |
| `gdsfactory.typings.Route` | class | fully ported | Special type indicating an unconstrained type. |
| `gdsfactory.typings.RoutingStrategies` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.RoutingStrategy` | function | fully ported |  |
| `gdsfactory.typings.STEP_DIRECTIVES` | value | fully ported | Build an unordered collection of unique elements. |
| `gdsfactory.typings.STEP_DIRECTIVES_ALL_ANGLE` | value | fully ported | Build an unordered collection of unique elements. |
| `gdsfactory.typings.SelectPorts` | function | fully ported |  |
| `gdsfactory.typings.Size` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Spacing` | function | fully ported | Built-in immutable sequence. |
| `gdsfactory.typings.Sparameters` | function | fully ported | dict() -> new empty dictionary |
| `gdsfactory.typings.Step` | class | fully ported | A manhattan routing step (gdsfactory9's). |
| `gdsfactory.typings.Strs` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.TPort` | value | fully ported | Type variable. |
| `gdsfactory.typings.TypedArray` | class | fully ported | An ndarray carrying its `inner_type` (gdsfactory9's pydantic base). |
| `gdsfactory.typings.WayPoints` | function | fully ported | All the operations on a read-only sequence. |
| `gdsfactory.typings.WidthFunction` | function | fully ported |  |
| `gdsfactory.typings.WidthTypes` | function | fully ported |  |
| `gdsfactory.typings.component` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``component.py``. |
| `gdsfactory.typings.kdb` | value | fully ported | gdsfactory9's ``kdb`` namespace: the simple klayout value types, and stubs. |
| `gdsfactory.typings.kf` | value | fully ported | gdsfactory9's ``kf`` namespace, as stubs. |
| `gdsfactory.utils.is_component_spec` | function | fully ported | Whether `obj` names, builds or is a component, as gdsfactory9's. |
| `gdsfactory.utils.to_kdb_dpoints` | function | semi-ported |  |
| `gdsfactory.vcell` | function | fully ported | gdsfactory9's `vcell`; gdsfactory10 has no virtual references, so it is `cell` |
| `gdsfactory.watch.FileWatcher` | - | removed | a host application watches the project; gdsfactory9's script watcher is not mirrored |
| `gdsfactory.watch.show` | - | removed | a host application watches the project; gdsfactory9's script watcher is not mirrored |
| `gdsfactory.watch.watch` | - | removed | a host application watches the project; gdsfactory9's script watcher is not mirrored |
| `gdsfactory.write_cells` | value | fully ported | gdsfactory10's mirror of gdsfactory9's ``write_cells.py``. |
| `gdsfactory.write_cells.get_import_gds_script` | function | fully ported | The import script for every GDS in a directory, as gdsfactory9's. |
| `gdsfactory.write_cells.get_script` | function | fully ported | The import script for one fixed cell, as gdsfactory9's. |
| `gdsfactory.write_cells.script_prefix` | value | fully ported | str(object='') -> str |
| `gdsfactory.write_cells.write_cells` | function | fully ported | Write the top cells of a GDS into separate files, as gdsfactory9's. |
| `gdsfactory.write_cells.write_cells_recursively` | function | fully ported | Write every cell of a GDS into separate files, as gdsfactory9's. |
| `gdsfactory.xsection` | function | semi-ported | removed: xs_container (the store is the registry, not an in-process dict), xs_default_mapping (the store is the registry, not an in-process dict) |

<!-- gen:name-index:end -->
