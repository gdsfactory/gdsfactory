"""containers.array_hexagonal: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt

__all__ = ["array_hexagonal"]


def array_hexagonal(
    component: gt.ComponentSpecOrComponent = "circle",
    columns: int = 10,
    rows: int = 10,
    pitch: float = 25.0,
    centered: bool = True,
    add_ports: bool = True,
) -> gf.Component:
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
            refs.append((f"{row + 1}_{col + 1}", ref))
    if centered:
        (xmin, ymin), (xmax, ymax) = c.bbox
        offset = (-(xmin + xmax) / 2, -(ymin + ymax) / 2)
        for _, ref in refs:
            ref.move(offset)
    if add_ports:
        for suffix, ref in refs:
            for port in component.ports:
                c.add_port(f"{port.name}_{suffix}", port=ref[port.name])
    return c
