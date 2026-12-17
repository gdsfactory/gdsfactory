# Post-gdsfactory9 additions

*Generated from [`additions.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/additions.toml) by `just additions`; do not edit by hand.*

Work added **after** gdsfactory9, which the [name index](name-index.md)
and the [divergences](index.md) pages cannot record: those compare the SDK
with gdsfactory9, so a feature that only existed in the replaced
implementation tree leaves no trace there. Each entry is either carried by
the SDK or visibly not, and the behaviour bullets are the acceptance
criteria for bringing a missing one back.

| Feature | Since | Origin | Status |
| --- | --- | --- | --- |
| Offset circular bends (radial offset) | 10.0.0rc | #4981 | **missing** |
| Per-cross-section bend offsets in the PDK | 10.0.0rc | #4981 | **missing** |

## Offset circular bends (radial offset)

- status: **missing**
- added in: #4981 (10.0.0rc)
- tests: `tests/components/bends/test_bend_circular_radial_offset.py`
- note: Lost when the legacy tree was replaced by the gdsfactory-next snapshot (a1ff45528). To be re-implemented on the new geometry engine, not ported.

Expected behaviour:

- bend_circular, bend_circular180 and bend_circular_all_angle take radial_offset (um, outward) and radial_offset_layers
- only the selected sections shift; by default the main section, so cladding, slab, heater and doping keep their geometry
- ports stay on the arc, so the bend has a step at each end, and the step faces match the waveguides they join
- shifted strips keep their end faces unshifted for one database unit, so off-grid and all-angle joints do not crack
- info['length'] is the length of the shifted core, which is what routers measure
- bends over 180 degrees keep the shift across the whole arc, with no unshifted sliver where the arc crosses its end-face lines
- an unnamed cross-section warns when the PDK sets a default, because no default can apply to it

## Per-cross-section bend offsets in the PDK

- status: **missing**
- added in: #4981 (10.0.0rc)
- note: Same loss as the cell parameter; nothing in the current Pdk declares it.

Expected behaviour:

- Pdk.bend_radial_offsets maps a cross-section name to an offset, to a function of the radius, or to (offset, layers)
- child PDKs inherit the defaults
- a bend built with an unnamed cross-section warns when defaults are set
- route_bundle adds the offset to separation and spiral adds it to spacing, so drawn spacing does not change
- spiral_racetrack_fixed_length measures from the waveguides without the offset, so its ports and length do not change
- coupling bends in coupler90, coupler_bend, coupler_ring_bend, ring_single_bend_coupler and ring_crow keep a zero offset
