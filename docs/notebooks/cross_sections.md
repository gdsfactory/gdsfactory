# Cross-sections

*Generated from [`notebooks/cross_sections.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/cross_sections.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

A cross-section is a **transverse profile**: an ordered list of `(layer, min, max)`
**bands** that a `Path` is swept along (*extruded*) to make geometry. Every
length is in **microns**, and every bound is **signed about the path** —
`-w/2 .. +w/2` is a `w`-wide band centred on the path.

This notebook starts from the traditional "a width on a layer" profile, then
writes the same type out of explicit bands, and finally draws a profile the way
a cross-section viewer does: lateral extent across, layer-stack height up.

## Setup

The store (`.gdsf/`) is the project's derived cache; open it **before** importing
the project library.

```gdsf
import tempfile
from pathlib import Path

import gdsfactory as gf

root = next(
    (p for p in (Path.cwd(), *Path.cwd().parents) if (p / "pyproject.toml").exists()),
    None,
)
store = (
    (root / ".gdsf")
    if root is not None
    else (Path(tempfile.mkdtemp(prefix="gdsf-")) / ".gdsf")
)
gf.open_store(str(store))
```

## A profile is a list of bands

`gf.CrossSection(name, bands, core_bands=(0,), radius_min=0)`. `bands()`
returns `((layer, datatype), min, max)` tuples with signed bounds in microns.
Use `xs.core` rather than `xs.bands()[0]`: the first designated core supplies
`width` and `layer`, but need not be first in the list. `xs.cores` gives all
core bands in profile order; `xs.core_bands` gives their indices.

`xs.auxiliary_bands` lists every other band in profile order. These are often
called **cladding bands**, but can also be heaters, gaps or side rails.

```gdsf
strip = gf.cross_section.strip()
print("name:       ", strip.name)
print("bands:      ", strip.bands())
print("core band:  ", strip.core)
print("width/layer:", strip.width, strip.layer)
```

## The traditional profile: a width on a layer

`gf.cross_section.cross_section(width=..., layer=...)` is the familiar form:
one band `[offset - w/2, offset + w/2]` on a layer. `cladding_layers` /
`cladding_offsets` add auxiliary bands around it, and the presets (`strip`,
`rib`, `slot`, `metal*`, `heater_metal`, ...) are thin wrappers over it.

```gdsf
core = gf.cross_section.cross_section(width=0.5, layer="WG")
rib = gf.cross_section.cross_section(
    width=0.5,
    layer="WG",
    cladding_layers=("SLAB90",),
    cladding_offsets=(3.0,),
)
print("core:", core.bands())
print("rib: ", rib.bands())
print(
    "the `rib` preset is the same shape:", gf.cross_section.rib().bands() == rib.bands()
)
```

```gdsf
path = gf.path.arc(radius=10, angle=90)
wg = path.extrude(rib)
print("ports:", wg.ports.names())
print("o1 is the core band:", wg.ports["o1"].width, "on", wg.ports["o1"].layer)

gf.plot(wg, width=520, height=320)
```

## Band-based profiles: list the bands yourself

Anything the "width on a layer" form expresses, an explicit band list can too —
and the band list is what the interesting profiles use. A coplanar waveguide is
a centre conductor with a gap band on each side, **all at the same height**:
three bands, two of them off-centre. Because bounds are absolute and signed, an
**asymmetric** profile is just a band that is not centred on zero.

```gdsf
cpw = gf.CrossSection(
    "cpw",
    [
        ((1, 0), -5.0, 5.0),  # centre conductor
        ((2, 0), 5.0, 11.0),  # gap, north side
        ((2, 0), -11.0, -5.0),  # gap, south side
    ],
)
print("cpw bands:     ", cpw.bands())
print("conductors:    ", cpw.cores)
print("gaps:          ", cpw.auxiliary_bands)

gsg = gf.cross_section.gsg()
print("gsg bands:     ", gsg.bands())
print("gsg asymmetric:", gsg.is_asymmetric())
print("pn asymmetric: ", gf.cross_section.pn().is_asymmetric())
```

```gdsf
cpw_wg = gf.path.straight(length=20, npoints=2).extrude(cpw)
print("ports:", cpw_wg.ports.names(), "bbox:", cpw_wg.bbox())

gf.plot(cpw_wg, width=520, height=200)
```

## Reading a profile as a cross-section

A band is a horizontal strip of a layer, and its **height** comes from the
project's layer stack: a band's `(layer, datatype)` resolves to a level with a
`zmin` and a `thickness`. So a profile can be drawn with its lateral extent
across and its stack height up. The helper below does that lookup and drops a
layer with no level (the doping layers, here) into a lane below the stack.

```gdsf
import gdsfactory as gf
import matplotlib.pyplot as plt
from gdsfactory.pdk import get_layer_tuple

levels = {}
for level in gf.pdk.get_layer_stack().layers.values():
    out = (level.derived_layer or level.layer).layer
    levels[tuple(get_layer_tuple(out))] = level


def draw_profile(xs: "gf.CrossSection", ax: "plt.Axes") -> None:
    """Draw a profile at its layer-stack heights: lateral across, z up."""
    bands = [(tuple(layer), lo, hi) for layer, lo, hi in xs.bands()]
    lanes = {}
    spans = []
    for layer, lo, hi in bands:
        level = levels.get(layer)
        if level is not None:
            y0, height, colour, alpha, style = (
                level.zmin,
                level.thickness,
                None,
                0.85,
                "-",
            )
        else:
            lane = lanes.setdefault(layer, len(lanes))
            y0, height, colour, alpha, style = (
                -0.1 * (lane + 1),
                0.05,
                "0.55",
                0.6,
                "--",
            )
        ax.add_patch(
            plt.Rectangle(
                (lo, y0),
                hi - lo,
                max(height, 1e-3),
                color=colour,
                alpha=alpha,
                ec="k",
                lw=0.5,
                ls=style,
            )
        )
        ax.text(
            (lo + hi) / 2,
            y0 + max(height, 1e-3) / 2,
            f"L{layer[0]}/{layer[1]}",
            ha="center",
            va="center",
            fontsize=6,
        )
        spans.append((y0, y0 + max(height, 1e-3)))
    ax.axhline(0, color="k", lw=0.6)
    lo = min(b[1] for b in bands)
    hi = max(b[2] for b in bands)
    pad = 0.06 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    y0min = min(s[0] for s in spans)
    y0max = max(s[1] for s in spans)
    ax.set_ylim(y0min - 0.15 * (y0max - y0min), y0max + 0.15 * (y0max - y0min))
    ax.set_xlabel("lateral (um)")
    ax.set_ylabel("z (um)")
```

The CPW's two gaps sit **beside** its centre conductor, at the metal's height —
which is exactly what a band list means. The `pn` junction is the involved case:
a ridge over a slab, with p/n doping bands that step outward as the doping rises.

```gdsf
fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
for ax, name, profile in zip(
    axes,
    ["strip", "rib", "cpw", "pn"],
    [strip, gf.cross_section.rib(), cpw, gf.cross_section.pn()],
):
    draw_profile(profile, ax)
    ax.set_title(name)
fig.tight_layout()
plt.show()
```

## What the profile does at extrusion

Extrusion adds **one polygon per band**; the end ports sit on the **core band**.
`ports={band: (start, end)}` puts ports on auxiliary bands too,
`width_function` / `offset_function` let the profile vary along the path, and
`path.transition(...)` + `extrude_transition(...)` sweep one profile into another.

```gdsf
profile = gf.cross_section.pn()
path = gf.path.straight(length=20, npoints=2)

portful = path.extrude(
    profile, ports={0: ("o1", "o2"), 2: ("n1", "n2"), 3: ("p1", "p2")}
)
print("ports on the core and on doping bands:", portful.ports.names())

varied = gf.path.straight(length=20, npoints=101).extrude(
    profile,
    width_function={0: lambda t: 0.5 + t},
    offset_function=lambda t: 0.5 * t,
)
print("core width at each end:", varied.ports["o1"].width, varied.ports["o2"].width)
print(
    "core band at the two ends:",
    varied.ports["o1"].cross_section.get_sections()[:1],
    varied.ports["o2"].cross_section.get_sections()[:1],
)

trans = gf.path.transition(
    cross_section1=gf.cross_section.strip(width=0.5),
    cross_section2=gf.cross_section.strip(width=2.0),
    width_type="linear",
)
wide = gf.path.straight(length=10, npoints=2).extrude_transition(trans)
print("transition o1/o2 widths:", wide.ports["o1"].width, wide.ports["o2"].width)
```

## Wrapping up

- A cross-section is data: `(layer, min, max)` bands, a core band set, a
  `radius_min`.
- `cross_section(...)` and the presets build the common case; a raw band list
  expresses the rest.
- `Path.extrude` sweeps it; the core band's ports are the waveguide's ports, and
  `gf.cross_section.with_width(xs, w)` replaces just the core width.
- Declared with `@gf.xsection`, a profile is a **cached factory** a host lists
  and draws, and the mode surface beside a cross-section turns its bands into a
  permittivity grid to solve for a mode.
