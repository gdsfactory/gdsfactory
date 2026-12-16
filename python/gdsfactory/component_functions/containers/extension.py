"""containers.extension: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import math
from collections.abc import Sequence
from typing import TypedDict, Unpack

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["ExtendPortsOptions", "extend_ports", "line", "move_polar_rad_copy"]


class ExtendPortsOptions(TypedDict, total=False):
    """The port options gdsfactory9's `extend_ports` forwards through `**kwargs`.

    gdsfactory9 accepts them in a bare bag; gdsfactory10 declares the keys it takes, so
    the set is typed and discoverable. They are
    accepted and not honored yet — a pending argument, not an implementation.

    """

    layer: object
    prefix: str
    orientation: float
    width: float
    layers_excluded: object
    clockwise: bool


def line(
    p_start: gf.Port | tuple[float, float],
    p_end: gf.Port | tuple[float, float],
    width: float | None = None,
) -> tuple[np.ndarray, ...]:
    """The four corners of the `width`-wide rectangle spanning `p_start` to
    `p_end`, as numpy arrays about the direction of travel (gdsfactory9's
    `line`). Each end is a port or an `(x, y)` pair; a port supplies the width
    when `width` is None."""
    if hasattr(p_start, "width") and hasattr(p_start, "center"):
        width = p_start.width
        p_start = p_start.center
    if hasattr(p_end, "center"):
        p_end = p_end.center
    x0, y0 = p_start
    x1, y1 = p_end
    angle = math.atan2(y1 - y0, x1 - x0)
    half = width / 2
    cos, sin = math.cos(angle), math.sin(angle)
    return tuple(
        np.array(corner, dtype=float)
        for corner in (
            (x0 - half * sin, y0 + half * cos),
            (x0 + half * sin, y0 - half * cos),
            (x1 + half * sin, y1 - half * cos),
            (x1 - half * sin, y1 + half * cos),
        )
    )


def move_polar_rad_copy(
    pos: tuple[float, float], angle: float, length: float
) -> np.ndarray:
    """Returns the points of a position (pos) with angle, shifted by length.

    Args:
        pos: position.
        angle: in radians.
        length: extension length in um.

    Notes:
        `pos` stepped `length` along `angle` (radians), as a numpy array
        (gdsfactory9's `move_polar_rad_copy`).
    """
    return np.array(
        [pos[0] + length * math.cos(angle), pos[1] + length * math.sin(angle)],
        dtype=float,
    )


def extend_ports(
    component: gt.ComponentSpecOrComponent = "mmi1x2",
    length: float = 5.0,
    cross_section: gf.cross_section.CrossSectionSpec | None = None,
    extension: gt.ComponentSpecOrComponent | None = None,
    port_names: Sequence[str] | None = None,
    extension_port_names: list[str] | None = None,
    auto_taper: bool = True,
    centered: bool = False,
    allow_width_mismatch: bool = False,
    port1: str | None = None,
    port2: str | None = None,
    port_type: str = "optical",
    *,
    straight: gt.ComponentSpecOrComponent,
    **kwargs: Unpack[ExtendPortsOptions],
) -> gf.Component:
    """Returns a new component with some ports extended.

    You can define extension Spec
    defaults to port cross_section of each port to extend.

    Args:
        component: component to extend ports.
        length: extension length, added after any automatic taper, so the total extension is taper_length + length when a taper is inserted.
        cross_section: extension cross_section, defaults to port cross_section if port has no cross_section it creates one using width and layer.
        extension: function to extend ports (defaults to a straight).
        port_names: list of ports names to extend, if None it extends all ports.
        extension_port_names: additional ports to expose from the placed extension.
            Names must be unique across the resulting component.
        auto_taper: if True adds automatic tapers.
        centered: if True centers rectangle at (0, 0).
        allow_width_mismatch: allow width mismatches.
        port1: extension input port name.
        port2: extension output port name.
        port_type: type of the ports to extend.

    Keyword Args:
        layer: port GDS layer.
        prefix: port name prefix.
        orientation: in degrees.
        width: port width.
        layers_excluded: List of layers to exclude.
        port_type: optical, electrical, ....
        clockwise: if True, sort ports clockwise, False: counter-clockwise.

    Notes:
        A copy of `component` with a `length`-long `cross_section` straight (or
        `extension`) on the named ports, each keeping its name (the extension's far
        end is the new port). `auto_taper` plants a taper when the extension's
        width mismatches a port's; `centered` centres the copy on the origin.
    """

    component = gf.get_component(component)

    import warnings

    c = gf.Component("extend_ports")
    cref = c << component
    if centered:
        (xmin, ymin), (xmax, ymax) = cref.bbox
        cref.dmove((-(xmin + xmax) / 2, -(ymin + ymax) / 2))
    if port_names is None:
        if port_type is None:
            port_names = [port.name for port in component.ports]
        else:
            accepted = (
                {port_type, "unspecified"} if port_type == "optical" else {port_type}
            )
            port_names = [
                port.name for port in component.ports if port.port_type in accepted
            ]
    available = {port.name for port in component.ports}
    names = []
    for name in port_names or []:
        if name not in available:
            warnings.warn(f"Port Name '{name}' not in {sorted(available)!r}")
        else:
            names.append(name)

    # Original names remain occupied even when their endpoints move.
    # Each placement exposes the extra names literally; never silently
    # overwrite a contact from an earlier placement.
    extra_names = extension_port_names or []
    for extra in extra_names:
        if extra in available or len(names) > 1:
            raise ValueError(f"duplicate output port name {extra!r}")
        available.add(extra)

    shared_extension = None
    if extension is not None:
        shared_extension = gf.get_component(extension)
    elif cross_section is not None:
        xs = gf.get_cross_section(cross_section)
        shared_extension = gf.get_cell(straight)(length=length, cross_section=xs)

    straight_cell = gf.get_cell(straight) if shared_extension is None else None

    for name in names:
        port = cref[name]
        if shared_extension is not None:
            ext_component = shared_extension
        else:
            port_xs = port.cross_section
            if port_xs is None:
                port_xs = gf.cross_section.cross_section(
                    width=port.width,
                    layer=port.layer,
                    domain=port.domain,
                )
            else:
                port_xs = gf.get_cross_section(port_xs)
            ext_component = straight_cell(length=length, cross_section=port_xs)
        for extra in extra_names:
            if extra not in ext_component.ports:
                raise ValueError(f"extension has no port named {extra!r}")
        ext_ports = list(ext_component.ports)
        ext_port_name = port1 or ext_ports[0].name
        ext_far_name = port2 or ext_ports[-1].name
        ext_width = ext_component[ext_port_name].width
        target = port
        if auto_taper and not allow_width_mismatch and port.width != ext_width:
            taper = gf.components.taper(width1=port.width, width2=ext_width)
            tref = c << taper
            tref.connect("o1", port)
            target = tref["o2"]
        ext = c << ext_component
        ext.connect(ext_port_name, target, allow_width_mismatch=True)
        c.add_port(name, port=ext[ext_far_name])
        for extra in extra_names:
            c.add_port(extra, port=ext[extra], keep_mirror=True)
    for port in component.ports:
        if port.name not in names:
            c.add_port(port.name, port=cref[port.name])
    return c
