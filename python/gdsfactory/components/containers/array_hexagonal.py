import gdsfactory as gf
from gdsfactory.component_functions.shapes.circle import circle
import gdsfactory.component_functions as cf


@gf.cell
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
    return cf.array_hexagonal(
        component=component,
        columns=columns,
        rows=rows,
        pitch=pitch,
        centered=centered,
        add_ports=add_ports,
    )
