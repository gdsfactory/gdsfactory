import gdsfactory as gf
from gdsfactory.component_functions.shapes.C import C
import gdsfactory.component_functions as cf


@gf.cell
def array_polar(
    component="C",
    n_items=6,
    radius=50.0,
    start_angle=0.0,
    end_angle=360.0,
    rotate_items=True,
    add_ports=True,
):
    """Returns a polar/circular array of components.

    Places component refs at equal angular intervals around a circle.

    Args:
        component: component to replicate.
        n_items: number of items in the array.
        radius: radius of the circle.
        start_angle: starting angle in degrees.
        end_angle: ending angle in degrees.
        rotate_items: if True, rotate each item to point radially outward.
        add_ports: add ports from each element.

    Notes:
        `n_items` copies of `component` around a circle of `radius`, each turned
        to point outward (`rotate_items`), with `component`'s ports promoted
        (`add_ports`). gdsfactory9's default component is `C`; here it is a
        component-reference parameter.
    """
    return cf.array_polar(
        component=component,
        n_items=n_items,
        radius=radius,
        start_angle=start_angle,
        end_angle=end_angle,
        rotate_items=rotate_items,
        add_ports=add_ports,
    )
