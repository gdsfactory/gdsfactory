# Symbol provenance

A symbol gallery uses engineering categories and neutral component names declared
on each symbol's own root (`data-label`, `data-category`). This file records
provenance for maintainers; it does not supply product labels or categories.

The original unprefixed gdsfactory10 symbols predate the component symbol editor.
Repeated representations now share a canonical drawing (for example the old
`mzi1x2` drawing was identical to `splitter`). An identifier a project still
references keeps a copy of the canonical SVG under that name (for example
`mzi1x2.svg` is a copy of `splitter.svg`); there is no alias table.

The first library expansion was converted from a reference symbol set supplied
by the project owner. Those reference assets are no longer copied into the
gallery: retained device types have new, native SVG line art with consistent
margins, leads, electrodes and motifs, and repeated model/PDK variants resolve to
a single canonical preset. The reference set had no license declaration; this
record asserts no additional license grant.

The following symbols are native line art, drawn from scratch for this library
with no imported or traced geometry:

| Canonical asset | Anchors |
| --- | --- |
| polarization-controller | `p1` west, `p2` east |
| fiber | `p1` west, `p2` east |
| fiber-array | bundle-side lead `p1` and five fiber leads `p2`-`p6` |
| optical-switch | inputs `p1`, `p2`; outputs `p3`, `p4` |
| waveguide-loop-array | twelve anchors, two per loop (`p1`-`p12`) |
| bent-taper | `p1` north, `p2` east |
| serpentine-delay | `p1` west, `p2` east |
| electrode-pair | the two upper electrical contacts `p1`, `p2` |
| tunable-coupler | inputs `p1`, `p2`; outputs `p3`, `p4` |
| circular-spiral | `p1` west, `p2` east |

Electrode pair exposes the two upper electrical contacts rather than the
horizontal waveguide underneath them. The two spiral presets and `spiral.svg`
are continuous double spirals; serpentine delay is one continuous open path.

The original Quantum and MEMS presets, new RF primitives and redrawn device
glyphs are code-native SVG drawings authored for this library. Category membership and
curated display labels live on each symbol's root. Runtime use requires none of
the reference files or repositories.

The Quantum category also includes the eight **Quantum RF** drawings from
the symbol catalog (`frontend/mosaic/public/symbols/catalog.json`) of the
earlier v2 schematic editor:
Josephson junction, SQUID, transmon, fluxonium, quarter-wave resonator,
half-wave resonator, capacitive coupler and inductive coupler. These replace
the previous Josephson junction and SQUID artwork and add the other six presets.
The source catalog credits its contributors, 2026, in its starter set. The vector geometry is retained; theme styling is
normalized to gdsfactory10's monochrome convention, and gdsfactory10 port anchors are added on
the drawing. Two short leads put the inductive coupler's lower anchors on the
five-unit snap grid. The catalog supplies artwork, not physical pin mappings.

The layout/symbol audit adds native, gdsf-authored SVG variants
based on this repository's default layout ports, without external artwork:

| Glyph | Built-in cells |
| --- | --- |
| `bend180` | `bend_circular180`, `bend_euler180`, `bend_topic180` |
| `bend-south-west` | `bend_modified_hermite`, `bend_modified_hermite_all_angle` |
| `bend180-south`, `sbend-vertical` | `bend_modified_hermite180`, `bend_modified_hermite_s` respectively |
| `ring-arc` | `_ring_arc` (including contact anchors) |
| `coupler90` | `coupler90`, `coupler90circular` |
| `coupler90-bend` | `coupler90bend` |
| `coupler-bend` | `coupler_bend` |
| `coupler-bent` | `coupler_bent`, `coupler_bent_half` |
| `coupler-broadband` | `coupler_broadband` |
| `coupler-ring-bend` | `coupler_ring_bend` |
| `crossing45`, `crossing-arm` | `crossing45`, `crossing_arm` respectively |
| `grating-coupler-array`, `grating-coupler-tree` | `grating_coupler_array`, `grating_coupler_tree` respectively |
| `greek-cross` | `greek_cross_with_pads` |
| `mzi-folded` | `mzit`, `mzit_lattice` |
| `ring-double-bent`, `ring-double-pn` | `ring_double_bend_coupler`, `ring_double_pn` respectively |
| `straight-array`, `taper-arc` | `straight_array`, `taper_meander_arc` respectively |
| `text` | `text`, `text_freetype` (no anchors) |
| `wire_corner` | `wire_corner45_straight` |

`coupler-ring` is redrawn with a through bus and two north-facing taps.
`mmi1x2_with_sbend` reuses `mmi1x2`; `coupler_pulley` reuses `ring-single`
because it is a resonator with a west/east bus, not a four-terminal coupler.
Array counts are the default realization's counts. The check compares edges
and order, not dimensions or detailed curvature. The strict name-set audit adds the complete heater/contact interfaces: the PN
add-drop ring exposes all four optical and all four heater anchors. Contacted
MZI, ring and straight-waveguide variants draw every named side of their
contact pads, including coincident-coordinate ports on different contacts.
Electrical wires, probe pads, inductors and nanowire detectors use electrical
names rather than optical placeholders. Closed ring cores and grating
loopbacks expose no anchors, matching their actual default layouts. The
grating glyph now has both `o1` and `o2`; two-port MZIs use `mzi1x1`. These
additional drawings are also native SVGs authored from this repository's
interfaces, with no external artwork.

Every drawable primitive explicitly declares `fill="none"`, `stroke="black"`
and `stroke-width="1"`. This preserves the monochrome line art in standalone
SVG viewers and editors that import root children into an existing document.

The `*-p1-p2`, `ground-p1-east`, `pmos-gds`, and `op-amp-differential`
variants provide the full declared interfaces of the demo's native models.
Two-terminal variants retain the existing gdsfactory10 artwork with renamed anchors; the
ground, PMOS and differential amplifier are native gdsfactory10 line drawings. These
interface-specific variants are embedded without adding duplicate gallery presets.

The remaining demo-model variants follow the same convention: `isource-p1-p2`,
`transmission-line-p1-p2` and `zener-diode-p1-p2` reuse gdsfactory10's own bodies with
the model's exact terminal names (the Zener adds a hooked cathode), and
`nmos-gds` uses the native three-terminal MOS geometry with an NMOS arrow.
`vsource-ac-p1-p2`, `vsource-step-p1-p2`, `vsource-pulse-p1-p2`,
`optical-source-p1-p2` and `optical-pulse-source-p1-p2` are original, native
line drawings of their source waveforms. Optical sources retain both real
`p1`/`p2` terminals and mark their domain optical. No external artwork is used.
