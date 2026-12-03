from __future__ import annotations

from gdsfactory.cross_section.utils import validate_radius

__all__ = ["bend_circular", "bend_circular_all_angle"]

import warnings
from collections.abc import Callable
from typing import Literal, Unpack, overload

import numpy as np
import numpy.typing as npt

import gdsfactory as gf
from gdsfactory.component import Component, ComponentAllAngle
from gdsfactory.path import arc
from gdsfactory.snap import snap_to_grid
from gdsfactory.typings import (
    CrossSectionSpec,
    ExtrusionPorts,
    LayerSpec,
    LayerSpecs,
)


@overload
def _bend_circular(
    radius: float | None = None,
    angle: float = 90.0,
    npoints: int | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    all_angle: Literal[False] = False,
    angular_step: float | None = None,
    radial_offset: float | None = None,
    radial_offset_layers: LayerSpecs | None = None,
    **kwargs: Unpack[ExtrusionPorts],
) -> Component: ...


@overload
def _bend_circular(
    radius: float | None = None,
    angle: float = 90.0,
    npoints: int | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    all_angle: Literal[True] = True,
    angular_step: float | None = None,
    radial_offset: float | None = None,
    radial_offset_layers: LayerSpecs | None = None,
    **kwargs: Unpack[ExtrusionPorts],
) -> ComponentAllAngle: ...


def _bend_circular(
    radius: float | None = None,
    angle: float = 90.0,
    npoints: int | None = None,
    layer: LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    all_angle: bool = False,
    angular_step: float | None = None,
    radial_offset: float | None = None,
    radial_offset_layers: LayerSpecs | None = None,
    **kwargs: Unpack[ExtrusionPorts],
) -> Component | ComponentAllAngle:
    """Returns a radial arc.

    Args:
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.
        all_angle: if True returns a ComponentAllAngle.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        radial_offset: outward shift (um) of the core along the arc, to match the
            mode of the bend to the mode of the straight waveguides. Ports stay
            on the arc, so the bend has a step at each end. None takes the
            default of the cross section from ``Pdk.bend_radial_offsets``.
        radial_offset_layers: layers that shift. None takes them from
            ``Pdk.bend_radial_offsets``, else the main section only.
        kwargs: optional ``port_type`` override for ports o1/o2.

    ```text
                  o2
                  |
                 /
                /
        o1_____/
    ```
    """
    x = gf.get_cross_section(cross_section)
    radius = radius or x.radius
    assert radius is not None
    if layer and width:
        x = gf.get_cross_section(
            cross_section, layer=layer or x.layer, width=width or x.width
        )
    elif layer:
        x = gf.get_cross_section(cross_section, layer=layer or x.layer)
    elif width:
        x = gf.get_cross_section(cross_section, width=width or x.width)

    pdk = gf.get_active_pdk()
    if radial_offset is None:
        radial_offset = pdk.get_bend_radial_offset(x, radius)
    if radial_offset_layers is None:
        radial_offset_layers = pdk.get_bend_radial_offset_layers(x)

    p = arc(radius=radius, angle=angle, npoints=npoints, angular_step=angular_step)
    ports = {0: ("o1", "o2", kwargs["port_type"])} if "port_type" in kwargs else None
    if radial_offset:
        shift = radial_offset if angle > 0 else -radial_offset
        indices = _section_indices(x, radial_offset_layers)
        c = _extrude_with_offset(p, x, shift, indices, all_angle, ports)
        c.info["radial_offset"] = float(radial_offset)
    else:
        c = p.extrude(x, all_angle=all_angle, ports=ports)

    c.info["length"] = float(snap_to_grid(p.length()))
    c.info["dy"] = float(abs(p.points[0][0] - p.points[-1][0]))
    c.info["radius"] = float(radius)
    c.info["width"] = width or x.width
    x.add_bbox(
        c,
        top=None if int(angle) in {180, -180, -90} else 0,
        bottom=0 if int(angle) == -90 else None,
    )
    if not allow_min_radius_violation:
        validate_radius(x, radius)
    c.add_route_info(
        cross_section=x,
        length=c.info["length"],
        n_bend_90=abs(angle / 90.0),
        min_bend_radius=radius,
    )
    for prt in c.ports:  # positive radius for outward left turning
        if all(prt.center == p.points[0]):
            prt.info["radius"] = -radius if angle > 0 else radius
        elif all(prt.center == p.points[-1]):
            prt.info["radius"] = radius if angle > 0 else -radius
    return c


def _extrude_with_offset(
    p: gf.Path,
    x: gf.CrossSection,
    offset: float,
    indices: set[int],
    all_angle: bool,
    ports: dict[int, tuple[str | None, str | None, str]] | None,
) -> Component | ComponentAllAngle:
    """Extrude a path with the strips at indices shifted by offset (um, + is right).

    The ports are the ones of the unshifted extrusion, on the path.

    All-angle bends keep their end faces unshifted for one database unit, so
    that the faces have the same vertices as the faces of the waveguides they
    connect to. Off-grid faces with other vertices round differently to the
    grid and leave a crack at the step.
    """
    sections = x.get_sections()
    centers = [(s.section_min + s.section_max) / 2 for s in sections]
    shifted_path, offset_function = (
        p,
        {i: _constant(centers[i] + offset) for i in indices},
    )
    if all_angle:
        shifted_path = _with_end_stubs(p, x.kcl.dbu)
        offset_function = {i: _shifted_inside(centers[i], offset) for i in indices}
    c = p.extrude(
        x,
        all_angle=all_angle,
        ports=ports,
        hidden=range(len(sections)),
        add_bbox=False,
    )
    shifted = shifted_path.extrude(
        x, all_angle=all_angle, ports={}, offset_function=offset_function
    )
    for layer_index in shifted.kcl.layer_indexes():
        if isinstance(shifted, ComponentAllAngle):
            for shape in shifted.shapes(layer_index).each():
                c.shapes(layer_index).insert(shape)
        else:
            c.shapes(layer_index).insert(shifted.shapes(layer_index))
    if isinstance(shifted, Component):
        shifted.delete()
    return c


def _section_indices(x: gf.CrossSection, layers: LayerSpecs | None) -> set[int]:
    """Indices in get_sections() of the strips on layers, or of the main strip."""
    if layers is None:
        return {0}
    wanted = {gf.get_layer_info(layer) for layer in layers}
    indices = {i for i, s in enumerate(x.get_sections()) if s.layer in wanted}
    if not indices:
        raise ValueError(
            f"radial_offset_layers {list(layers)} match no section of {x.name!r}."
        )
    return indices


def _constant(
    value: float,
) -> Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]]:
    def f(t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        return np.full_like(t, value)

    return f


def _shifted_inside(
    center: float, offset: float
) -> Callable[[npt.NDArray[np.floating]], npt.NDArray[np.floating]]:
    """Offset center + offset at every point except the first and the last."""

    def f(t: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        values = np.full_like(t, center + offset)
        values[0] = values[-1] = center
        return values

    return f


def _with_end_stubs(p: gf.Path, length: float) -> gf.Path:
    """Path with an extra point at length (um) from each end, along the end tangents."""
    points = p.points
    start = np.deg2rad(p.start_angle)
    end = np.deg2rad(p.end_angle)
    first = points[0] + length * np.array([np.cos(start), np.sin(start)])
    last = points[-1] - length * np.array([np.cos(end), np.sin(end)])
    return gf.Path(
        np.vstack([points[:1], first, points[1:-1], last, points[-1:]]),
        start_angle=p.start_angle,
        end_angle=p.end_angle,
    )


def bend_circular(
    radius: float | None = None,
    angle: float = 90.0,
    npoints: int | None = None,
    angular_step: float | None = None,
    layer: gf.typings.LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    radial_offset: float | None = None,
    radial_offset_layers: LayerSpecs | None = None,
    **kwargs: Unpack[ExtrusionPorts],
) -> Component:
    """Returns a radial arc.

    Args:
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.
        radial_offset: outward shift (um) of the core, to match the bend mode to
            the straight-waveguide mode. Ports stay on the arc, so the bend has
            a step at each end. None takes the cross section's default from
            ``Pdk.bend_radial_offsets``.
        radial_offset_layers: layers that shift. None takes them from
            ``Pdk.bend_radial_offsets``, else the main section only.
        kwargs: optional ``port_type`` override for ports o1/o2.
            Defaults to the PDK's port policy.
    """
    if abs(angle) not in {90, 180}:
        warnings.warn(
            f"bend_euler angle should be 90 or 180. Got {angle}. Use bend_euler_all_angle instead.",
            UserWarning,
            stacklevel=3,
        )
    return _bend_circular(
        radius=radius,
        angle=angle,
        npoints=npoints,
        layer=layer,
        width=width,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
        radial_offset=radial_offset,
        radial_offset_layers=radial_offset_layers,
        all_angle=False,
        angular_step=angular_step,
        **kwargs,
    )


def bend_circular_all_angle(
    radius: float | None = None,
    angle: float = 90.0,
    npoints: int | None = None,
    angular_step: float | None = None,
    layer: gf.typings.LayerSpec | None = None,
    width: float | None = None,
    cross_section: CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
    radial_offset: float | None = None,
    radial_offset_layers: LayerSpecs | None = None,
) -> ComponentAllAngle:
    """Returns a radial arc.

    Args:
        radius: in um. Defaults to cross_section_radius.
        angle: angle of arc (degrees).
        npoints: number of points.
        angular_step: If provided, determines the angular step (in degrees) between points. Mutually exclusive with npoints.
        layer: layer to use. Defaults to cross_section.layer.
        width: width to use. Defaults to cross_section.width.
        cross_section: spec (CrossSection, string or dict).
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.
        radial_offset: outward shift (um) of the core, to match the bend mode to
            the straight-waveguide mode. Ports stay on the arc, so the bend has
            a step at each end. None takes the cross section's default from
            ``Pdk.bend_radial_offsets``.
        radial_offset_layers: layers that shift. None takes them from
            ``Pdk.bend_radial_offsets``, else the main section only.
    """
    return _bend_circular(
        radius=radius,
        angle=angle,
        npoints=npoints,
        layer=layer,
        width=width,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
        radial_offset=radial_offset,
        radial_offset_layers=radial_offset_layers,
        all_angle=True,
        angular_step=angular_step,
    )
