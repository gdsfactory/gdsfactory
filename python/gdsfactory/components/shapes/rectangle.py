from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "fiber_size",
    "grating_coupler_dual_pol_unit_cell",
    "marker_te",
    "marker_tm",
    "rectangle",
    "rectangles",
]

# gdsfactory's fiber mark diameter (um).
fiber_size = 10.4


@gf.cell
def rectangle(
    size: tuple[float, float] = (4.0, 2.0),
    layer: gt.LayerSpec = "WG",
    centered: bool = False,
    port_type: str | None = "electrical",
    port_orientations: Sequence[int] = (180, 90, 0, -90),
) -> gf.Component:
    """Returns a rectangle.

    Args:
        size: (tuple) Width and height of rectangle.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
        port_type: optical, electrical. None adds no ports.
        port_orientations: list of port_orientations to add. None adds no ports.

    Notes:
        A `compass` placed with its lower-left corner at the origin (or centred),
        with the same ports. gdsfactory9's `size=(x, y)` is the first
        positional; `port_type` is the ports' type, and a falsy
        one (`None`) adds no ports, as gdsfactory9's.
    """
    return cf.rectangle(
        size=size,
        layer=layer,
        centered=centered,
        port_type=port_type,
        port_orientations=port_orientations,
        compass=gf.c.compass,
    )


@gf.cell
def marker_te(
    size: tuple[float, float] = (10.4, 10.4),
    layer: gt.LayerSpec = "TE",
    centered: bool = True,
) -> gf.Component:
    """A centred square on the `TE` layer, marking a TE grating coupler.

    Args:
        size: size in x and y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    return cf.marker_te(
        size=size, layer=layer, centered=centered, rectangle=gf.c.rectangle
    )


@gf.cell
def marker_tm(
    size: tuple[float, float] = (10.4, 10.4),
    layer: gt.LayerSpec = "TM",
    centered: bool = True,
) -> gf.Component:
    """A centred square on the `TM` layer, marking a TM grating coupler.

    Args:
        size: size in x and y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    return cf.marker_tm(
        size=size, layer=layer, centered=centered, rectangle=gf.c.rectangle
    )


@gf.cell
def grating_coupler_dual_pol_unit_cell(
    size: tuple[float, float] = (0.3, 0.3),
    layer: gt.LayerSpec = "SLAB150",
    centered: bool = True,
) -> gf.Component:
    """One cell of a dual-polarization grating: a centred `rectangle` with no
    ports.

    Args:
        size: size in x and y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    return cf.grating_coupler_dual_pol_unit_cell(
        size=size, layer=layer, centered=centered, rectangle=gf.c.rectangle
    )


@gf.cell
def rectangles(
    size: tuple[float, float] = (4.0, 2.0),
    offsets: Sequence[float] | None = (0.0, 0.0),
    layers: Sequence[gt.LayerSpec] = ("WG", "SLAB150"),
    centered: bool = True,
) -> gf.Component:
    """Returns overimposed rectangles.

    Args:
        size: (tuple) Width and height of rectangle.
        offsets: list of offsets. If None, all rectangles have a zero offset.
        layers: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west of first rectangle to (0, 0).

    Keyword Args:
        port_type: optical, electrical.
        port_orientations: list of port_orientations to add.

    ```text
            ┌──────────────┐
            │              │
            │   ┌──────┐   │
            │   │      │   │
            │   │      ├───►
            │   │      │offset
            │   └──────┘   │
            │              │
            └──────────────┘
    ```

    Notes:
        Two `rectangle`s with a common centre, the second grown by `offsets[1]`
        on each side (the first by `offsets[0]`), one per `layers` entry.
    """
    return cf.rectangles(
        size=size,
        offsets=offsets,
        layers=layers,
        centered=centered,
        rectangle=gf.c.rectangle,
    )
