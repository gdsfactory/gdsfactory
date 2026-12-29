from typing import Annotated

import gdsfactory as gf
import gdsfactory.component_functions as cf

__all__ = ["straight", "straight_all_angle", "straight_array", "wire_straight"]


@gf.cell(symbol="straight")
def straight(
    length: Annotated[float, "um"] = 10.0,
    npoints: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = None,
    port_type: str | None = None,
) -> gf.Component:
    """Returns a Straight waveguide.

    Args:
        length: straight length (um).
        npoints: number of points.
        cross_section: specification (CrossSection, string or dict).
        width: width of the waveguide. If None, it will use the width of the cross_section.

    ```text
        o1  ──────────────── o2
                length
    ```

    Notes:
        A straight waveguide of `length` along +x, ports `o1` (west) and `o2`.
        At length 0, or one that rounds to it, it draws nothing and keeps both
        ports at the origin, as gdsfactory9's does. `npoints` is the path's point count. A `width` overrides
        the cross-section's core width.
    """
    return cf.straight(
        length=length,
        npoints=npoints,
        cross_section=cross_section,
        width=width,
        port_type=port_type,
    )


@gf.cell(symbol="wire-straight")
def wire_straight(
    length: float = 10.0,
    npoints: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec = "metal_routing",
    width: float | None = None,
) -> gf.Component:
    """Returns a Straight waveguide.

    Args:
        length: straight length (um).
        npoints: number of points.
        cross_section: specification (CrossSection, string or dict).
        width: width of the waveguide. If None, it will use the width of the cross_section.

    ```text
        o1  ──────────────── o2
                length
    ```

    Notes:
        A straight metal wire of `length`, ports `e1` (west) and `e2`. `npoints`
        is the path's point count. A `width` overrides the cross-section's.
    """
    return cf.wire_straight(
        length=length, npoints=npoints, cross_section=cross_section, width=width
    )


@gf.cell(symbol="straight-array")
def straight_array(
    n: int = 4,
    spacing: float = 4.0,
    length: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Array of straights connected with grating couplers.

    useful to align the 4 corners of the chip

    Args:
        n: number of straights.
        spacing: edge to edge straight spacing.
        length: straight length (um).
        cross_section: specification (CrossSection, string or dict).

    Notes:
        `n` parallel straights, `spacing` apart, ports named clockwise.
    """
    return cf.straight_array(
        n=n,
        spacing=spacing,
        length=length,
        cross_section=cross_section,
        straight="straight",
    )


@gf.cell(symbol="straight")
def straight_all_angle(
    length: float = 10.0,
    npoints: int = 2,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    width: float | None = 0.0,
) -> gf.Component:
    """Returns a Straight waveguide with offgrid ports.

    Args:
        length: straight length (um).
        npoints: number of points.
        cross_section: specification (CrossSection, string or dict).
        width: width of the waveguide. If None, it will use the width of the cross_section.

    ```text
        o1  ──────────────── o2
                length
    ```

    Notes:
        gdsfactory9's `straight_all_angle`: the same straight, swept point by
        point (issue #29): its polygons and ports keep
        their exact coordinates, so a parent that places it off grid rounds
        them once. `npoints` is the path's point count and `width` overrides
        the cross-section's.
    """
    return cf.straight_all_angle(
        length=length,
        npoints=npoints,
        cross_section=cross_section,
        width=width,
        straight="straight",
    )
