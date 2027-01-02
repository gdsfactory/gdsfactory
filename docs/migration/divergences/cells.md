# Per-cell divergences

*Generated from [`divergences.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/divergences.toml) by `just divergences`; do not edit by hand.*

The cells whose output may differ from gdsfactory9, and which check
accepts it. Everything not listed here is held to an exact match. The
behaviour that differs for *every* cell is on the [divergences](index.md) pages.

| Kind | Meaning |
|---|---|
| Rounding | an XOR sliver at database-unit scale: gdsfactory10 snaps and rounds independently of gdsfactory9 |
| Labels | only GDS text labels differ; geometry is identical |
| Model | the cell is drawn differently on purpose |
| Netlist | same components, different recorded ports or nets |
| Uncomparable | two builds of the cell cannot be compared at all |

| Cell | Kind | Accepted in | Why |
|---|---|---|---|
| `coupler_bend` | Rounding | gds | rounding-scale XOR sliver |
| `coupler_ring_bend` | Rounding | gds | rounding-scale XOR sliver |
| `grating_coupler_rectangular` | Rounding | gds | rounding-scale XOR sliver |
| `polarization_splitter_rotator_bend` | Rounding | gds | rounding-scale XOR sliver |
| `ring_double_bend_coupler` | Rounding | gds | rounding-scale XOR sliver |
| `ring_double_heater` | Rounding | gds | rounding-scale XOR sliver |
| `ring_single_bend_coupler` | Rounding | gds | rounding-scale XOR sliver |
| `ring_single_heater` | Rounding | gds | rounding-scale XOR sliver |
| `spiral_inductor` | Rounding | gds | rounding-scale XOR sliver |
| `taper_meander_arc` | Rounding | gds | rounding-scale XOR sliver |
| `taper_meander_section` | Rounding | gds | rounding-scale XOR sliver |
| `component_sequence` | Labels | gds | Named instances in gdsfactory10 generate instance labels ([more](instance-labels.md)) |
| `awg` | Model | parity | gdsfactory9's arm routing collides and marks error paths on layer 1000; gdsfactory10's router routes |
| `bend_modified_hermite` | Model | parity | gdsfactory10 scales the default wall tangents with the radius and angle to keep routed bends usable. gdsfactory9 fixes them at the 15 um quarter-turn values. |
| `bend_modified_hermite_all_angle` | Model | parity | The all-angle modified Hermite bend uses the same size-dependent tangents as its Manhattan counterpart. |
| `coupler_adiabatic` | Model | parity | The tapers span length2 and the gaps are edge-to-edge (gdsfactory #4889); v9.51 adds a fixed 10 µm taper and uses a fixed coupling gap. |
| `cutback_2x2` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_bend` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_bend180` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_bend180circular` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_bend90` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_bend90circular` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_component` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_component_mirror` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `cutback_splitter` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `dash` | Model | gds, parity | gdsfactory9's tip Bezier control points cross the tip axis and self-intersect; gdsfactory10 caps the handles so the tip arch stays simple |
| `delay_snake` | Model | gds, netlist, parity | gdsfactory9 get_netlist errors; gdsfactory10 also labels its explicitly named references on LABEL_INSTANCE, which gdsfactory9 does not ([more](instance-labels.md)) |
| `delay_snake2` | Model | gds, netlist, parity | gdsfactory9 get_netlist errors; gdsfactory10 also labels its explicitly named references on LABEL_INSTANCE, which gdsfactory9 does not ([more](instance-labels.md)) |
| `delay_snake_sbend` | Model | gds, parity | gdsfactory9 draws the snake two S-bend lengths longer than `length`; gdsfactory10 draws `length`, and its default is 300 um because the default S-bend and turns alone take 143 um |
| `mzi_pads_center` | Model | parity | gdsfactory10's route_bundle_electrical draws different M3 routes than gdsfactory9's router |
| `ring_double_pn` | Model | gds, parity | gdsfactory10 adds four mid-arc junction via stacks and pinned electrical ports (#4940), raising ValueError when tight geometries short or overlap contacts (pass pn_vias=None for bare tracks). The ring and slab also round differently from gdsfactory9's off-grid assembly. |
| `ring_single_pn` | Model | gds, parity | gdsfactory9 simplifies the undoped slab with shapely; gdsfactory10 draws it exact ([more](ring-single-pn.md)) |
| `spiral_double` | Model | gds, parity | gdsfactory10 offsets parallel half-turns around the centre bends to keep the requested core spacing while preserving the default port pitch. The radial pitch in gdsfactory9 leaves as little as 1.477 um of the requested 1.5 um gap even for circular bends. |
| `spiral_racetrack_fixed_length` | Model | gds, parity | gdsfactory10 accounts for the extra 90-degree bend and output route in the target length and caps straight_length so the output route never collides; gdsfactory9 omits the extra 90-degree bend (+47 um) and can collide |
| `splitter_tree` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `staircase` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `straight_heater_doped_strip` | Model | gds, parity | gdsfactory9 pairs transition sections by name, gdsfactory10's cross-sections keep bands only and pair by layer, so gdsfactory10 draws the doped heater bands across the taper where gdsfactory9 drops them |
| `straight_heater_meander_doped` | Model | gds, parity | The heater spans the rows, tapers included; gdsfactory9 draws it `taper_length` too far east. The contact via stacks hold the 7 x 7 vias that fit; float error in gdsfactory9's fill drops the last row and column (6 x 6) |
| `switch_tree` | Model | gds, parity | gdsfactory10 labels every explicitly named reference on LABEL_INSTANCE; gdsfactory9 labels none here ([more](instance-labels.md)) |
| `taper_adiabatic` | Model | gds, parity | The taper reaches both requested widths and scales the entire curve to an explicit length (#4899). The gdsfactory9 reference ends at 4.994 µm with a 5 µm port. |
| `text_freetype` | Model | gds, parity | licensing: the default font is a public-domain OCR-A, not gdsfactory9's proprietary Monotype OCR-A, so the glyphs differ |
| `via_stack_heater_meander_doped` | Model | gds, parity | The contact via stacks hold the 7 x 7 vias that fit; float error in gdsfactory9's fill drops the last row and column (6 x 6) |
| `wire_corner45` | Model | gds, parity | The acute tips are squared off and e1/e2 sit at the metal ends (gdsfactory #4954); v9.51 draws a parallelogram whose tips reach sqrt(2)*width past its ports |
| `add_fiber_array_optical_south_electrical_north` | Netlist | netlist, parity | gdsfactory9 get_netlist errors; its route_bundle also collides and marks error paths, which gdsfactory10's router does not |
| `array_polar` | Netlist | gds, netlist, parity | gdsfactory9 ports seem wrong; gdsfactory9 also snaps each all-angle item's origin, gdsfactory10 bakes the items once from their exact placement (under 1 nm, issue #29) |
| `inductor` | Netlist | netlist | gdsfactory9 invents 2 nets from stacked rectangles whose ports share a centre; nothing connects them, so gdsfactory10's empty netlist is correct ([more](recorded-nets.md)) |
| `pad_gsg_open` | Netlist | netlist | The two ground pads are routed to the GSG ground with route_quad; gdsfactory10 records those routed connections as nets, gdsfactory9 drops them, so gdsfactory10 is correct ([more](recorded-nets.md)) |
| `pad_gsg_short` | Netlist | netlist | The two ground pads are routed to the GSG ground with route_quad; gdsfactory10 records those routed connections as nets, gdsfactory9 drops them, so gdsfactory10 is correct ([more](recorded-nets.md)) |
| `rectangles` | Netlist | netlist | gdsfactory9 invents 4 nets from concentric rectangles whose ports share a centre; nothing connects them, so gdsfactory10's empty netlist is correct ([more](recorded-nets.md)) |
| `resonator_lumped` | Netlist | netlist | The capacitor is explicitly connected to the inductor lead (allow_width_mismatch); gdsfactory9's port matcher drops that net because the widths differ, gdsfactory10 keeps it, so gdsfactory10 is correct ([more](recorded-nets.md)) |
| `straight_heater_metal_simple` | Netlist | netlist | gdsfactory9 get_netlist errors |
| `via_corner` | Netlist | netlist | gdsfactory9 get_netlist errors |
| `grating_coupler_loss` | Uncomparable | parity | gdsfactory9's build of the cell is state-dependent across a worker's builds (it rejects or draws a different cell) |
| `polarization_splitter_rotator` | Uncomparable | parity | gdsfactory9 caches its bezier cell without the width_function closure, so o2 keeps the first width_out; gdsfactory10's dedicated bend cell is correct |
| `torus_wave` | Uncomparable | parity | a zero-thickness torus (inner_radius == outer_radius) is a self-overlapping zero-area polygon; gdsfactory9's GDS writer normalizes its vertex order and gdsfactory10's does not, so the XOR cannot compare two identical point sets |
| `version_stamp` | Uncomparable | gds, parity | its geometry is the live clock (datetime.now() to the second), so two builds differ whenever they straddle a second |

56 cells: 11 rounding, 1 labels, 31 model, 9 netlist, 4 uncomparable.
