"""containers.array_hexagonal: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf

from gdsfactory.component_functions.shapes.circle import circle


def array_hexagonal(
    component="circle", columns=10, rows=10, pitch=25.0, centered=True, add_ports=True
):
    """Returns a hexagonal close-packed array of components.

    Even rows are placed normally, odd rows are offset by pitch/2.
    Row spacing is pitch * sqrt(3)/2.

    Args:
        component: component to replicate.
        columns: number of columns.
        rows: number of rows.
        pitch: spacing between adjacent elements.
        centered: center the array around the origin.
        add_ports: add ports from each element.

    Notes:
        A hexagonal close-packed array of `component`: even rows plain, odd rows
        offset by `pitch/2`, rows `pitch*sqrt(3)/2` apart. gdsfactory9's default
        component is `circle`; here it is a component-reference parameter.
    """

    component = gf.get_component(component)

    import math

    c = gf.Component("array_hexagonal")
    row_spacing = pitch * math.sqrt(3) / 2
    refs = []
    for row in range(rows):
        x_offset = pitch / 2 if row % 2 else 0.0
        for col in range(columns):
            ref = c << component
            ref.move((col * pitch + x_offset, row * row_spacing))
            refs.append(ref)
            if add_ports:
                for port in component.ports:
                    c.add_port(f"{port.name}_{row + 1}_{col + 1}", port=ref[port.name])
    if centered:
        (xmin, ymin), (xmax, ymax) = c.bbox
        offset = (-(xmin + xmax) / 2, -(ymin + ymax) / 2)
        for ref in refs:
            ref.move(offset)
    return c
