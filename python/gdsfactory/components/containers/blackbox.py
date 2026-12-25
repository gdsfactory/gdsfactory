import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["blackbox"]


@gf.cell
def blackbox(
    component: gt.ComponentSpecOrComponent = "mmi1x2",
    layer: gt.LayerSpec = "FLOORPLAN",
) -> gf.Component:
    """Returns an outline of a component that keeps its ports and pins.

    Args:
        component: component to outline.
        layer: layer of the rectangle that replaces the geometry.

    Notes:
        One rectangle on `layer` covers `component`'s bounding box. Each port
        keeps its name, position, orientation, cross-section, type and `info`, and
        each pin its name and ports. The polygons, labels, child cells, nets,
        settings and `info` of `component` are left out.

        Like every cell, this one records its own arguments: its name and its
        settings say which `component` it outlines, and with which parameters.
        A written file carries both. To hand a layout to someone who should not
        see them, use `Component.to_blackbox`, which records neither.
    """
    return cf.blackbox(component=component, layer=layer)
