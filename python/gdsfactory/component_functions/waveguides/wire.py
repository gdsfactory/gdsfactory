"""waveguides.wire: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions import _geometry as geometry
from gdsfactory.component_functions._profile import resolve_profile
from gdsfactory.component_functions.tapers._helpers import core

__all__ = [
    "wire_corner",
    "wire_corner45",
    "wire_corner45_straight",
    "wire_corner_sections",
]


def wire_corner(
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    width: float | None = None,
    port_names: Sequence[str] = ("e1", "e2"),
    port_types: Sequence[str] = ("electrical", "electrical"),
    radius: float | None = None,
) -> gf.Component:
    """Return a square 90-degree electrical corner.

    Args:
        cross_section: spec.
        width: optional width. Defaults to cross_section width.
        port_names: port names.
        port_types: port types.
        radius: ignored.

    Notes:
        A square metal corner: in from the west (`e1`), out to the north (`e2`).
        For a multiband profile the square and both ports use only the first
        designated core. Use `wire_corner_sections` to turn all bands of a
        symmetric profile. Its footprint and port positions can differ.
        `radius` is accepted and ignored, as gdsfactory9's.
    """
    cross_section = resolve_profile(cross_section, width=width, default="metal_routing")
    layer, width = core(cross_section)
    a = width / 2
    c = gf.Component("wire_corner")
    c.add_rectangle(layer, -a, -a, a, a)
    if len(cross_section.bands()) > 1:
        # The square is centred on the origin regardless of the core's
        # original offset. Only that band's simplification rule still applies.
        primary = cross_section.core_bands[0]
        cross_section = gf.CrossSection(
            "rect",
            [(layer, -a, a)],
            domain=cross_section.domain,
            radius_min=cross_section.radius_min,
            simplify=[(0, tol) for i, tol in cross_section.simplify if i == primary],
        )
    c.add_port(port_names[0], -a, 0, 180, cross_section, port_type=port_types[0])
    c.add_port(port_names[1], 0, a, 90, cross_section, port_type=port_types[1])
    # gdsfactory records the corner's path length and its y extent, both the
    # core width: a route's `Route.length` sums its placed cells' lengths, so a
    # corner that records none makes every wire route 2*width short
    # (the internal deferred-decisions log entry 20).
    c.info["length"] = width
    c.info["dy"] = width
    c.add_pin(port_names[0], [port_names[0]])
    c.add_pin(port_names[1], [port_names[1]])
    return c


def wire_corner45(
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    layer: gt.LayerSpec | None = None,
    width: float | None = None,
    with_corner90_ports: bool = True,
) -> gf.Component:
    """Returns 90 degrees electrical corner wire.

    Args:
        radius: in um.
        cross_section: spec.
        layer: optional layer.
        width: optional width.
        with_corner90_ports: if True adds ports at 90 degrees.

    Notes:
        A 45-degree chamfered metal corner of `radius` with squared ends: in
        from the west at `(-d, 0)` (`e1`), out to the north at `(radius,
        radius + d)` (`e2`), where `d` is `sqrt(2) * width` rounded to the 1 nm
        grid. `with_corner90_ports=False` keeps the mitre, whose 45-degree tips
        are the ports.
    """
    cross_section = resolve_profile(
        cross_section, layer=layer, width=width, default="metal_routing"
    )
    layer, width = core(cross_section)
    a = width / 2
    d = math.sqrt(2) * width
    c = gf.Component("wire_corner45")
    if with_corner90_ports:
        d = round(d, 3)
        # The band is the old mitre plus width-wide stubs, so the outline is
        # never narrower than the wire (gdsfactory #4954).
        c.add_polygon(
            [
                (-d, -a),
                (0, -a),
                (radius + a, radius),
                (radius + a, radius + d),
                (radius - a, radius + d),
                (radius - a, radius - width + d),
                (width - d, a),
                (-d, a),
            ],
            layer,
        )
        c.add_port("e1", -d, 0, 180, cross_section, port_type="electrical")
        c.add_port("e2", radius, radius + d, 90, cross_section, port_type="electrical")
        # The centerline from `e1` to `e2`: two stubs and the 45-degree run.
        c.info["length"] = math.sqrt(2) * radius + (2 + math.sqrt(2) / 2) * width
    else:
        c.add_polygon(
            [(0, -a), (radius + a, radius), (radius + a, radius + d), (-d, -a)], layer
        )
        w = round(width * math.sqrt(2), 3)
        c.add_port("e1", -w / 2, -a, 270, gf.rect(layer, w), port_type="electrical")
        c.add_port(
            "e2",
            radius + a,
            radius + w / 2,
            0,
            gf.rect(layer, w),
            port_type="electrical",
        )
        # gdsfactory records the 45-degree corner's path length, radius*sqrt(2),
        # which its width does not move.
        c.info["length"] = radius * math.sqrt(2)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c


def wire_corner_sections(
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing",
    port_type: str | None = None,
) -> gf.Component:
    """Returns 90 degrees electrical corner wire, where all cross_section sections properly represented.

    Works well with symmetric cross_sections, not quite ready for asymmetric.

    Args:
        cross_section: spec.
        port_type: "electrical" or "optical".

    Notes:
        A square corner of every band of `cross_section`, each band turning
        at its own offset: in from the west (`e1`), out to the north (`e2`).
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("wire_corner_sections")
    bands = cross_section.bands()
    xmin = min(low for _, low, _ in bands)
    ymax = max(high for _, _, high in bands)
    for layer, low, high in bands:
        offset, b = (low + high) / 2, (high - low) / 2
        xs = [xmin, offset - b, offset - b, offset + b, offset + b, xmin]
        ys = [-offset + b, -offset + b, ymax, ymax, -offset - b, -offset - b]
        c.add_polygon(list(zip(xs, ys)), layer)
    # Without a `port_type` the ports carry the cross-section's domain.
    c.add_port("e1", xmin, -(xmin + ymax) / 2, 180, cross_section, port_type=port_type)
    c.add_port("e2", (xmin + ymax) / 2, ymax, 90, cross_section, port_type=port_type)
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c


def wire_corner45_straight(
    radius: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    width: float | None = None,
) -> gf.Component:
    """Returns 45 degrees wire straight ends.

    Args:
        radius: of the corner. Defaults to width.
        cross_section: metal_routing.
        width: of the wire.

    Notes:
        A wire that runs east half a radius, turns 45 degrees, then runs north:
        in from the west at the origin (`e1`), out to the north at `(radius,
        radius)` (`e2`). `radius` 0 uses the cross-section's (gdsfactory9's
        `wire_corner45_straight`).
    """
    cross_section = resolve_profile(cross_section, width=width, default="metal_routing")
    c = gf.Component("wire_corner45_straight")
    r = radius or 10.0
    geometry.sweep(
        c,
        [(0.0, 0.0), (r / 2.0, 0.0), (r, r / 2.0), (r, r)],
        cross_section,
        0,
        90,
        ports=("e1", "e2"),
    )
    c.add_pin("e1", ["e1"])
    c.add_pin("e2", ["e2"])
    return c
