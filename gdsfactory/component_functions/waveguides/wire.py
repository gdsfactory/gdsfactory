"""Wires for electrical manhattan routes."""

from __future__ import annotations

__all__ = [
    "wire_corner",
    "wire_corner45",
    "wire_corner45_straight",
    "wire_corner_sections",
]

from typing import Any

import numpy as np

import gdsfactory as gf
from gdsfactory.component import Component
from gdsfactory.typings import CrossSectionSpec, LayerSpec, PortNames, PortTypes


def wire_corner(
    cross_section: CrossSectionSpec = "metal_routing",
    port_names: PortNames = ("e1", "e2"),
    port_types: PortTypes = ("electrical", "electrical"),
    width: float | None = None,
    radius: float | None = None,
) -> Component:
    """Returns 45 degrees electrical corner wire.

    Args:
        cross_section: spec.
        port_names: port names.
        port_types: port types.
        width: optional width. Defaults to cross_section width.
        radius: ignored.
    """
    if width:
        x = gf.get_cross_section(cross_section, width=width)
    else:
        x = gf.get_cross_section(cross_section)

    layer = x.layer
    assert layer is not None
    width = x.width
    assert width is not None

    c = Component()
    a = width / 2
    xpts = [-a, a, a, -a]
    ypts = [-a, -a, a, a]
    c.add_polygon(list(zip(xpts, ypts, strict=False)), layer=layer)
    c.add_port(
        name=port_names[0],
        center=(-a, 0),
        width=width,
        orientation=180,
        layer=layer,
        cross_section=x,
        port_type=port_types[0],
    )
    c.add_port(
        name=port_names[1],
        center=(0, a),
        width=width,
        orientation=90,
        layer=layer,
        cross_section=x,
        port_type=port_types[1],
    )
    c.info["length"] = width
    c.info["dy"] = width
    x.add_bbox(c)
    for port in c.ports:
        if port.port_type == "electrical":
            c.create_pin(ports=[port], name=port.name)
    return c


def wire_corner45_straight(
    width: float | None = None,
    radius: float | None = None,
    cross_section: CrossSectionSpec = "metal_routing",
) -> gf.Component:
    """Returns 45 degrees wire straight ends.

    Args:
        width: of the wire.
        radius: of the corner. Defaults to width.
        cross_section: metal_routing.
    """
    c = gf.Component()
    xs = gf.get_cross_section(cross_section)
    radius = radius or xs.radius or width

    if radius is None:
        raise ValueError("Either radius or width must be specified")

    p = gf.Path(
        [
            (0.0, 0.0),
            (radius / 2.0, 0.0),
            (radius, radius / 2.0),
            (radius, radius),
        ]
    )

    if width:
        xs = gf.get_cross_section(cross_section, width=width)
    else:
        xs = gf.get_cross_section(cross_section)
    c = p.extrude(cross_section=xs)
    for port in c.ports:
        if port.port_type == "electrical":
            c.create_pin(ports=[port], name=port.name)
    return c


def wire_corner45(
    cross_section: CrossSectionSpec = "metal_routing",
    radius: float = 10,
    width: float | None = None,
    layer: LayerSpec | None = None,
    with_corner90_ports: bool = True,
) -> Component:
    """Returns 90 degrees electrical corner wire.

    Args:
        cross_section: spec.
        radius: in um.
        width: optional width.
        layer: optional layer.
        with_corner90_ports: if True adds ports at 90 degrees.
    """
    if width:
        x = gf.get_cross_section(cross_section, width=width)
    else:
        x = gf.get_cross_section(cross_section)
    layer = layer or x.layer
    assert layer is not None
    width = width or x.width
    radius = radius or width

    c = Component()
    a = width / 2
    d = np.sqrt(2) * width
    if with_corner90_ports:
        # 45 degree band of width `width` from (0, -a) to (radius + a, radius),
        # with its two acute tips squared off by `width`-wide stubs so the
        # outline never gets narrower than the wire (no min-width DRC errors).
        # The ports sit on the stub ends. `d` is snapped to the grid so the
        # metal ends exactly on the port faces (no gaps or slivers).
        d = float(gf.snap.snap_to_grid(d))
        xpts = [
            -d,
            0,
            radius + a,
            radius + a,
            radius - a,
            radius - a,
            width - d,
            -d,
        ]
        ypts = [
            -a,
            -a,
            radius,
            radius + d,
            radius + d,
            radius - width + d,
            a,
            a,
        ]
    else:
        # Mitre joint: the tips are the 45 degree ports (width `d`) and get
        # covered by the straights connected to them.
        xpts = [0, radius + a, radius + a, -d]
        ypts = [-a, radius, radius + d, -a]
    c.add_polygon(list(zip(xpts, ypts, strict=False)), layer=layer)

    if with_corner90_ports:
        c.add_port(
            name="e1",
            center=(-d, 0),
            width=width,
            orientation=180,
            layer=layer,
            cross_section=x,
            port_type="electrical",
        )
        c.add_port(
            name="e2",
            center=(radius, radius + d),
            width=width,
            orientation=90,
            layer=layer,
            cross_section=x,
            port_type="electrical",
        )

    else:
        w = float(np.round(width * np.sqrt(2), 3))

        c.add_port(
            name="e1",
            center=(-w / 2, -a),
            width=w,
            orientation=270,
            layer=layer,
            port_type="electrical",
        )
        c.add_port(
            name="e2",
            center=(radius + a, radius + w / 2),
            width=w,
            orientation=0,
            layer=layer,
            port_type="electrical",
        )
    if with_corner90_ports:
        # Centerline from e1 to e2: two stubs and the 45 degree section.
        c.info["length"] = float(2 * d + np.sqrt(2) * radius + a * (4 - 3 * np.sqrt(2)))
    else:
        c.info["length"] = float(np.sqrt(2) * radius)
    for port in c.ports:
        if port.port_type == "electrical":
            c.create_pin(ports=[port], name=port.name)
    return c


def wire_corner_sections(
    cross_section: CrossSectionSpec = "metal_routing",
    port_type: str = "electrical",
    **kwargs: Any,
) -> Component:
    """Returns 90 degrees electrical corner wire, where all cross_section sections properly represented.

    Works well with symmetric cross_sections, not quite ready for asymmetric.

    Args:
        cross_section: spec.
        port_type: "electrical" or "optical".
        kwargs: cross_section settings, ignored (such as radius, width, layer).
    """
    x = gf.get_cross_section(cross_section)

    xmin, ymax = x.get_xmin_xmax()

    c = Component()

    for section in x.get_sections():
        layer = section.layer
        width = section.width
        offset = (section.section_min + section.section_max) / 2
        b = width / 2

        xpts = [xmin, offset - b, offset - b, offset + b, offset + b, xmin]
        ypts = [
            -offset + b,
            -offset + b,
            ymax,
            ymax,
            -offset - b,
            -offset - b,
        ]

        assert layer is not None

        c.add_polygon(list(zip(xpts, ypts, strict=False)), layer=layer)

    c.add_port(
        name="e1",
        center=(xmin, -(xmin + ymax) / 2),
        orientation=180,
        cross_section=x,
        layer=x.layer,
        port_type=port_type,
    )
    c.add_port(
        name="e2",
        center=((xmin + ymax) / 2, ymax),
        orientation=90,
        cross_section=x,
        layer=x.layer,
        port_type=port_type,
    )
    c.info["length"] = ymax - xmin
    c.info["dy"] = ymax - xmin
    x.add_bbox(c)
    if port_type == "electrical":
        for port in c.ports:
            c.create_pin(ports=[port], name=port.name)
    return c
