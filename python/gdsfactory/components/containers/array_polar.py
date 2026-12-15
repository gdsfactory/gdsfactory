import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["array_polar"]


@gf.cell
def array_polar(
    component: gt.ComponentSpecOrComponent = "C",
    n_items: int = 6,
    radius: float = 50.0,
    start_angle: float = 0.0,
    end_angle: float = 360.0,
    rotate_items: bool = True,
    add_ports: bool = True,
) -> gf.Component:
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
