import gdsfactory as gf
from gdsfactory.component_functions.shapes.compass import compass
import gdsfactory.component_functions as cf

from gdsfactory.component_functions.shapes.rectangle import _marker

# gdsfactory's fiber mark diameter (um).
fiber_size = 10.4


@gf.cell
def rectangle(
    size=(4.0, 2.0),
    layer="WG",
    centered=False,
    port_type=None,
    port_orientations=(180, 90, 0, -90),
):
    """Returns a rectangle.

    Args:
        size: (tuple) Width and height of rectangle.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
        port_type: optical, electrical.
        port_orientations: list of port_orientations to add. None adds no ports.

    Notes:
        A `compass` placed with its lower-left corner at the origin (or centred),
        with the same ports. gdsfactory's `size=(x, y)` is the first
        positional; `port_type`, when given, is the ports' type.
    """
    return cf.rectangle(
        size=size,
        layer=layer,
        centered=centered,
        port_type=port_type,
        port_orientations=port_orientations,
        compass="compass",
    )


@gf.cell
def marker_te(size_x=10.4, size_y=10.4, layer="TE", centered=True):
    """A centred square on the `TE` layer, marking a TE grating coupler.

    Args:
        size_x: size in x.
        size_y: size in y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    return cf.marker_te(
        size=(size_x, size_y), layer=layer, centered=centered, rectangle="rectangle"
    )


@gf.cell
def marker_tm(size_x=10.4, size_y=10.4, layer="TM", centered=True):
    """A centred square on the `TM` layer, marking a TM grating coupler.

    Args:
        size_x: size in x.
        size_y: size in y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    return cf.marker_tm(
        size=(size_x, size_y), layer=layer, centered=centered, rectangle="rectangle"
    )


@gf.cell
def grating_coupler_dual_pol_unit_cell(
    size_x=0.3, size_y=0.3, layer="SLAB150", centered=True
):
    """One cell of a dual-polarization grating: a centred `rectangle` with no
    ports.

    Args:
        size_x: size in x.
        size_y: size in y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    return cf.grating_coupler_dual_pol_unit_cell(
        size=(size_x, size_y), layer=layer, centered=centered, rectangle="rectangle"
    )


@gf.cell
def rectangles(
    size=(4.0, 2.0), offsets=(0.0, 0.0), layers=("WG", "SLAB150"), centered=True
):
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
        rectangle="rectangle",
    )
