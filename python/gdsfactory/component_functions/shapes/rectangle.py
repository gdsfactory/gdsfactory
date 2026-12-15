"""shapes.rectangle: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.shapes.compass import compass


def rectangle(
    size=(4.0, 2.0),
    layer="WG",
    centered=False,
    port_type="electrical",
    port_orientations=(180, 90, 0, -90),
    *,
    compass,
):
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
    if isinstance(size, (int, float)):
        size_x = size_y = float(size)
    else:
        size_x, size_y = size
    c = gf.Component("rectangle")
    ref = c << gf.get_cell(compass)(
        size=(size_x, size_y),
        layer=layer,
        port_type=port_type,
        port_orientations=port_orientations,
    )
    if not centered:
        ref.move((size_x / 2, size_y / 2))
    c.add_ports(ref.ports)
    # gdsfactory creates the pad pin only for an electrical rectangle.
    names = list(ref.ports.names())
    if port_type == "electrical" and names:
        c.add_pin("pad", names)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def _marker(name, size_x, size_y, layer, centered, *, rectangle):
    c = gf.Component(name)
    c.add_ports(
        (
            c
            << gf.get_cell(rectangle)(
                size=(size_x, size_y), layer=layer, centered=centered
            )
        ).ports
    )
    c.add_pin("pad", ["e1", "e2", "e3", "e4"])
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def marker_te(size=(10.4, 10.4), layer="TE", centered=True, *, rectangle):
    """A centred square on the `TE` layer, marking a TE grating coupler.

    Args:
        size: size in x and y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    size_x, size_y = size
    return _marker("marker_te", size_x, size_y, layer, centered, rectangle=rectangle)


def marker_tm(size=(10.4, 10.4), layer="TM", centered=True, *, rectangle):
    """A centred square on the `TM` layer, marking a TM grating coupler.

    Args:
        size: size in x and y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    size_x, size_y = size
    return _marker("marker_tm", size_x, size_y, layer, centered, rectangle=rectangle)


def grating_coupler_dual_pol_unit_cell(
    size=(0.3, 0.3), layer="SLAB150", centered=True, *, rectangle
):
    """One cell of a dual-polarization grating: a centred `rectangle` with no
    ports.

    Args:
        size: size in x and y.
        layer: Specific layer to put polygon geometry on.
        centered: True sets center to (0, 0), False sets south-west to (0, 0).
    """
    size_x, size_y = size
    c = gf.Component("grating_coupler_dual_pol_unit_cell")
    c << gf.get_cell(rectangle)(size=(size_x, size_y), layer=layer, centered=centered)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def rectangles(
    size=(4.0, 2.0),
    offsets=(0.0, 0.0),
    layers=("WG", "SLAB150"),
    centered=True,
    *,
    rectangle,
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
    size_x, size_y = size
    offsets = offsets or (0.0, 0.0)
    c = gf.Component("rectangles")
    previous = None
    for layer, offset in zip(layers, offsets):
        ref = c << gf.get_cell(rectangle)(
            size=(size_x + 2 * offset, size_y + 2 * offset),
            layer=layer,
            centered=centered,
        )
        if previous is not None:
            ref.center = previous.center
        previous = ref
    return c
