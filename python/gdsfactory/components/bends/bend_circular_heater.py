import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["bend_circular_heater"]


@gf.cell(symbol="bend")
def bend_circular_heater(
    radius: float | None = 10.0,
    angle: float = 90.0,
    npoints: int | None = 0,
    heater_to_wg_distance: float = 1.2,
    heater_width: float = 0.5,
    layer_heater: gt.LayerSpec = "HEATER",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    allow_min_radius_violation: bool = False,
) -> gf.Component:
    """Creates an arc of arclength `theta` starting at angle `start_angle`.

    Args:
        radius: in um. Defaults to cross_section.radius.
        angle: angle of arc (degrees).
        npoints: Number of points used per 360 degrees.
        heater_to_wg_distance: in um.
        heater_width: in um.
        layer_heater: for heater.
        cross_section: specification (CrossSection, string, CrossSectionFactory dict).
        allow_min_radius_violation: if True allows radius to be smaller than cross_section radius.

    Notes:
        A `bend_circular` with a heater strip `heater_to_wg_distance` from
        the core on each side.
    """
    return cf.bend_circular_heater(
        radius=radius,
        angle=angle,
        npoints=npoints,
        heater_to_wg_distance=heater_to_wg_distance,
        heater_width=heater_width,
        layer_heater=layer_heater,
        cross_section=cross_section,
        allow_min_radius_violation=allow_min_radius_violation,
    )
