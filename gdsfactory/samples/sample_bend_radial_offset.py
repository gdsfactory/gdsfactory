"""Offset circular bends: shift the bend core outward to match the bend mode.

In a circular bend the mode moves to the outside of the bend. Shifting the
bend core outward by a small radial offset aligns it with the mode of the
straight waveguide and lowers the junction loss. The ports stay on the arc, so
the bend has a step at each end.

Set a default per cross section in the PDK, when you create it, so that every
bend_circular (also in routes) gets it. Cells that are already built are cached
and keep their geometry. Coupling bends in rings and couplers keep a zero offset
so that the drawn gaps don't change.

The value is an offset in um, a function of the bend radius, or a tuple
(offset, layers) with the layers that shift. Without layers only the main
section (the core) shifts. Choose layers when the core is defined by other
layers, for example by trenches, or when a drawn cladding is at its minimum
enclosure.
"""

from __future__ import annotations

import gdsfactory as gf
from gdsfactory.gpdk import PDK

pdk = PDK.model_copy(
    update={
        "name": "generic_with_bend_offsets",
        "bend_radial_offsets": {
            "strip": lambda radius: 0.5 / radius,
            "rib_with_trenches": (0.03, ["DEEP_ETCH", "WG_ABSTRACT"]),
        },
    }
)
pdk.activate()


if __name__ == "__main__":
    c = gf.Component()
    s1 = c << gf.components.straight()
    s2 = c << gf.components.straight()
    s2.rotate(90)
    s2.move((100, 100))
    gf.routing.route_single(
        c, s1.ports["o2"], s2.ports["o1"], bend="bend_circular", cross_section="strip"
    )
    bend = gf.components.bend_circular(radius=10)
    print(f"radial_offset at radius 10 um: {bend.info['radial_offset']} um")
    c.show()
