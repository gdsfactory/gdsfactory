"""Legacy · gdsfactory9 sharp route placement and waypoint helper exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._migration import mirrors
from gdsfactory.path import Path, transition

from ._shapes import _get_rotated_basis as _get_rotated_basis
from ._shapes import (
    _intersection_path,
    path_C,
    path_J,
    path_L,
    path_manhattan,
    path_straight,
    path_U,
    path_Z,
)

if TYPE_CHECKING:
    import gdsfactory as gf
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import CrossSectionSpec, LayerSpec, Port


__all__ = [
    "path_C",
    "path_J",
    "path_L",
    "path_U",
    "path_V",
    "path_Z",
    "path_manhattan",
    "path_straight",
    "route_sharp",
]


def path_V(port1: gf.Port, port2: gf.Port) -> Path:
    """Return waypoint path between port1 and port2 in a V shape.

    Useful when ports point to a single connecting point.

    Args:
        port1: Start port.
        port2: End port.
    """
    # Preserve NumPy's singular-matrix error for this low-level helper.
    return _intersection_path(port1, port2)


@mirrors("gdsfactory.routing.route_sharp.route_sharp")
def route_sharp(
    component: Component,
    port1: Port,
    port2: Port,
    width: float | None = None,
    path_type: str = "manhattan",
    manual_path: Path | None = None,
    layer: LayerSpec | None = None,
    cross_section: CrossSectionSpec | None = None,
    port_names: tuple[str, str] = ("o1", "o2"),
    length1: float | None = None,
    left1: float | None = None,
    length2: float | None = None,
) -> None:
    """Legacy · gdsfactory9. Add a sharp route between two ports.

    Args:
        component: Component to add the route to.
        port1: start port.
        port2: end port.
        width: None, int, float, array-like[2], or CrossSection. If None, the route linearly tapers between the widths the ports If set to a single number (e.g. `width=1.7`): makes a fixed-width route If set to a 2-element array (e.g. `width=[1.8,2.5]`): makes a route whose width varies linearly from width[0] to width[1] If set to a CrossSection: uses the CrossSection parameters for the route. path_type : {'manhattan', 'L', 'U', 'J', 'C', 'V', 'Z', 'straight', 'manual'}.
        path_type: Path type.
        manual_path: array-like[N][2] or Path Waypoint for manual route.
        layer: Layer to put route on.
        cross_section: CrossSection to use for the route.
        port_names: Tuple of port names for the start and end of the route.
        length1: first segment length of a C, J, U or Z path (that path's default if None).
        left1: second segment length of a C path (its default if None).
        length2: last segment length of a C, J or Z path (that path's default if None). Method of waypoint path creation. Should be one of: - manhattan: automatic manhattan routing (see path_manhattan() ). - L: L-shaped path for orthogonal ports that can be directly connected. - U: U-shaped path for parallel or facing ports. - J: J-shaped path for orthogonal ports that cannot be directly connected. - C: C-shaped path for ports that face away from each other. - Z: Z-shaped path with three segments for ports at any angles. - V: V-shaped path with two segments for ports at any angles. - straight: straight path for ports that face each other. - manual: use an explicit waypoint path provided in manual_path.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf

        c = gf.Component()
        c1 = c << gf.components.pad()
        c2 = c << gf.components.pad()

        c2.movex(400)
        c2.movey(-200)

        gf.routing.route_sharp(c, c1.ports["e4"], c2.ports["e1"], path_type="L")
        c.plot()
        ```
    """
    lengths = {
        key: value
        for key, value in (("length1", length1), ("left1", left1), ("length2", length2))
        if value is not None
    }
    if path_type == "C":
        p = path_C(port1, port2, **lengths)
    elif path_type == "J":
        p = path_J(port1, port2, **lengths)
    elif path_type == "L":
        p = path_L(port1, port2)
    elif path_type == "U":
        p = path_U(port1, port2, **lengths)
    elif path_type == "V":
        p = path_V(port1, port2)
    elif path_type == "Z":
        p = path_Z(port1, port2, **lengths)
    elif path_type == "manhattan":
        radius = max(port1.width, port2.width)
        p = path_manhattan(port1, port2, radius=radius)
    elif path_type == "manual":
        p = manual_path if isinstance(manual_path, Path) else Path(manual_path)
    elif path_type == "straight":
        p = path_straight(port1, port2)
    else:
        raise ValueError(
            f"route_sharp() received invalid path_type {path_type} not in "
            "{'manhattan', 'L', 'U', 'J', 'C', 'V', 'Z', 'straight', 'manual'}"
        )

    from gdsfactory.cross_section.utils import cross_section as _cross_section
    from gdsfactory.pdk import get_cross_section

    if cross_section:
        d = p.extrude(cross_section=get_cross_section(cross_section))
    elif width is None:
        if layer is None:
            layer = port1.layer
        x1 = _cross_section(width=port1.width, layer=layer, domain="unspecified")
        x2 = _cross_section(width=port2.width, layer=layer, domain="unspecified")
        trans = transition(cross_section1=x1, cross_section2=x2, width_type="linear")
        d = p.extrude_transition(transition=trans)
    else:
        if layer is None:
            raise ValueError("layer is required for width")
        d = p.extrude(cross_section=_cross_section(width=width, layer=layer))

    from gdsfactory._routes import _record_route

    ref = component << d
    _record_route(component, port1, port2, [ref], points=p.points, ordered=True)
