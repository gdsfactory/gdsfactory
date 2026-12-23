"""dies.die_frame_with_pads: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions._geometry import auto_rename_ports
from gdsfactory.component_functions.dies._helpers import _die_with_pads

__all__ = [
    "die_frame",
    "die_frame_phix",
    "die_frame_phix_dc",
    "die_frame_phix_rf",
    "die_frame_rf",
    "die_frame_with_pads",
]


def _frame(
    name: str,
    size_x: float,
    size_y: float,
    layer_floorplan: gt.LayerSpec,
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    c = gf.Component(name)
    c << gf.get_cell(rectangle)(
        size=(size_x, size_y), layer=layer_floorplan, centered=True
    )
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def die_frame(
    size: tuple[float, float] = (11200.0, 5000.0),
    layer_floorplan: gt.LayerSpec = "FLOORPLAN",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a rectangular die floorplan.

    Args:
        size: die frame size (width, height), in um.
        layer_floorplan: layer for the floorplan rectangle.

    Notes:
        A die's floorplan: a rectangle centred on the origin, no ports.
    """
    return _frame("die_frame", size[0], size[1], layer_floorplan, rectangle=rectangle)


def die_frame_rf(
    size: tuple[float, float] = (10400.0, 5000.0),
    layer_floorplan: gt.LayerSpec = "FLOORPLAN",
    *,
    rectangle: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Returns a rectangular die floorplan sized for RF dies.

    Args:
        size: die frame size (width, height), in um.
        layer_floorplan: layer for the floorplan rectangle.

    Notes:
        An RF die's floorplan: a rectangle centred on the origin, no ports.
    """
    return _frame(
        "die_frame_rf", size[0], size[1], layer_floorplan, rectangle=rectangle
    )


def die_frame_with_pads(
    die_frame: gt.ComponentSpecOrComponent = "die_frame",
    ngratings: int = 14,
    npads: int = 31,
    grating_pitch: float = 250.0,
    pad_pitch: float = 300.0,
    grating_coupler: gt.ComponentSpecOrComponent = "grating_coupler_te",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    pad: gt.ComponentSpecOrComponent = "pad",
    edge_to_pad_distance: float = 150.0,
    edge_to_grating_distance: float = 150.0,
    with_loopback: bool = True,
    loopback_radius: float | None = 0.0,
    pad_port_name_top: str = "e4",
    pad_port_name_bot: str = "e2",
    *,
    grating_coupler_array: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A die_frame with grating couplers and pads.

    Args:
        die_frame: die_frame spec.
        ngratings: the number of grating couplers.
        npads: the number of pads.
        grating_pitch: the pitch of the grating couplers, in um.
        pad_pitch: the pitch of the pads, in um.
        grating_coupler: the grating coupler component.
        cross_section: the cross section.
        pad: the pad component.
        edge_to_pad_distance: the distance from the edge to the pads, in um.
        edge_to_grating_distance: the distance from the edge to the grating couplers, in um.
        with_loopback: if True, adds a loopback between edge GCs. Only works for rotation = 90 for now.
        loopback_radius: optional radius for loopback.
        pad_port_name_top: name of the pad port name at the btop facing south.
        pad_port_name_bot: name of the pad port name at the bottom facing north.

    Notes:
        A die frame with grating couplers and pads, as gdsfactory9's
        `die_frame_with_pads`.
    """

    cross_section = gf.get_cross_section(cross_section)
    pad = gf.get_component(pad)

    frame = (
        die_frame
        if isinstance(die_frame, gf.Component)
        else gf.get_component(die_frame)
    )
    return _die_with_pads(
        "die_frame_with_pads",
        frame,
        frame.xsize,
        frame.ysize,
        ngratings,
        npads,
        grating_pitch,
        pad_pitch,
        grating_coupler,
        cross_section,
        pad,
        edge_to_pad_distance,
        edge_to_grating_distance,
        with_loopback,
        loopback_radius,
        pad_port_name_top,
        pad_port_name_bot,
        grating_coupler_array=grating_coupler_array,
    )


def _die_frame_phix(
    name: str,
    die_frame: gt.ComponentSpecOrComponent,
    nfibers: int,
    npads: int,
    npads_rf: int,
    fiber_pitch: float,
    pad_pitch: float,
    pad_pitch_gsg: float,
    edge_coupler: gt.ComponentSpecOrComponent | None,
    grating_coupler: gt.ComponentSpecOrComponent,
    cross_section: gf.cross_section.CrossSectionSpec,
    pad: gt.ComponentSpecOrComponent,
    pad_gsg: gt.ComponentSpecOrComponent,
    edge_to_pad_distance: float,
    edge_to_pad_distance_left: float | None,
    pad_port_name_top: str,
    pad_port_name_bot: str,
    pad_port_name_rf: str,
    layer_fiducial: gt.LayerSpec,
    fiducial_top_left: gt.ComponentSpecOrComponent | None,
    fiducial_top_right: gt.ComponentSpecOrComponent | None,
    fiducial_bottom_left: gt.ComponentSpecOrComponent | None,
    fiducial_bottom_right: gt.ComponentSpecOrComponent | None,
    layer_ruler: gt.LayerSpec,
    ruler_yoffset: float,
    ruler_xoffset: float,
    fiber_coupler_xoffset: float,
    with_right_fiber_coupler: bool,
    with_left_fiber_coupler: bool,
    text_offset: tuple[float, float],
    text: str,
    pad_side_distance: float,
    xoffset_rf_pads: float,
    pad_rotation_dc_north: float,
    pad_rotation_dc_south: float,
    pad_rotation_rf: float,
    with_loopback: bool,
    ruler_bbox_layers: Sequence[gt.LayerSpec] | None = None,
    ruler_bbox_offset: float = 3.0,
    *,
    circle: gt.ComponentSpecOrComponent,
    cross: gt.ComponentSpecOrComponent,
    edge_coupler_array: gt.ComponentSpecOrComponent,
    edge_coupler_array_with_loopback: gt.ComponentSpecOrComponent,
    grating_coupler_array: gt.ComponentSpecOrComponent,
    ruler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A PHIX die frame: edge-coupler arrays, corner rulers, fiducials and pads."""
    if npads > 60:
        raise ValueError("npads should be <= 60. Reach out to PHIX for support.")
    c = gf.Component(name)
    frame = (
        die_frame
        if isinstance(die_frame, gf.Component)
        else gf.get_component(die_frame)
    )
    fp = c << frame
    fp.x = 0.0
    fp.y = 0.0
    xs, ys = fp.xsize, fp.ysize

    edge_to_pad_distance_left = edge_to_pad_distance_left or edge_to_pad_distance
    optical = []
    if edge_coupler or grating_coupler:
        if edge_coupler:
            if with_loopback:
                array_factory = gf.get_cell(edge_coupler_array_with_loopback)
                gca = array_factory(
                    n=nfibers,
                    pitch=fiber_pitch,
                    edge_coupler=edge_coupler,
                    cross_section=cross_section,
                    text_offset=text_offset,
                    text=text,
                    x_reflection=False,
                )
                gca_left = array_factory(
                    n=nfibers,
                    pitch=fiber_pitch,
                    edge_coupler=edge_coupler,
                    cross_section=cross_section,
                    text_offset=(-text_offset[0], text_offset[1]),
                    text=text,
                    x_reflection=True,
                )
            else:
                array_factory = gf.get_cell(edge_coupler_array)
                gca = array_factory(
                    n=nfibers,
                    pitch=fiber_pitch,
                    edge_coupler=edge_coupler,
                    text_offset=text_offset,
                    text=text,
                    x_reflection=False,
                )
                gca_left = array_factory(
                    n=nfibers,
                    pitch=fiber_pitch,
                    edge_coupler=edge_coupler,
                    text_offset=(-text_offset[0], text_offset[1]),
                    text=text,
                    x_reflection=True,
                )
            if with_left_fiber_coupler:
                left = c << gca_left
                left.xmin = -xs / 2 - fiber_coupler_xoffset
                left.y = fp.y
                c.add_ports(left.ports, prefix="W")
                optical += [f"W{port.name}" for port in left.ports]
            if with_right_fiber_coupler:
                right = c << gca
                right.xmax = xs / 2 + fiber_coupler_xoffset
                right.y = fp.y
                c.add_ports(right.ports, prefix="E")
                optical += [f"E{port.name}" for port in right.ports]
        else:
            gca = gf.get_cell(grating_coupler_array)(
                n=nfibers,
                pitch=fiber_pitch,
                cross_section=cross_section,
                with_loopback=True,
            )
            gca_left = gca
            fiber_coupler_xoffset -= 750
            if with_left_fiber_coupler:
                left = c << gca_left
                left.rotate(-90.0)
                left.xmin = -xs / 2 - fiber_coupler_xoffset
                left.y = fp.y
                c.add_ports(left.ports, prefix="W")
                optical += [f"W{port.name}" for port in left.ports]
            if with_right_fiber_coupler:
                right = c << gca
                right.rotate(90.0)
                right.xmax = xs / 2 + fiber_coupler_xoffset
                right.y = fp.y
                c.add_ports(right.ports, prefix="E")
                optical += [f"E{port.name}" for port in right.ports]

    ruler_component = gf.get_cell(ruler)(
        layer=layer_ruler, bbox_layers=ruler_bbox_layers, bbox_offset=ruler_bbox_offset
    )
    if with_right_fiber_coupler:
        top_right = c << ruler_component
        top_right.xmax = fp.xmax - ruler_xoffset
        top_right.ymax = fp.ymax - 300 + ruler_yoffset
        bot_right = c << ruler_component
        bot_right.xmax = fp.xmax - ruler_xoffset
        bot_right.ymin = fp.ymin + 300 - ruler_yoffset
    if with_left_fiber_coupler:
        top_left = c << ruler_component
        top_left.rotate(180.0)
        top_left.xmin = fp.xmin + ruler_xoffset
        top_left.ymax = fp.ymax - 300 + ruler_yoffset
        bot_left = c << ruler_component
        bot_left.rotate(180.0)
        bot_left.xmin = fp.xmin + ruler_xoffset
        bot_left.ymin = fp.ymin + 300 - ruler_yoffset

    electrical = []
    if not with_left_fiber_coupler:
        y0 = fp.ymax - 390 - pad_pitch_gsg / 2 + 50
        if npads_rf:
            gsg = (
                pad_gsg
                if isinstance(pad_gsg, gf.Component)
                else gf.get_component(pad_gsg)
            )
            for i in range(npads_rf):
                ref = c << gsg
                ref.rotate(pad_rotation_rf)
                ref.y = y0 - i * pad_pitch_gsg
                ref.xmin = fp.xmin + xoffset_rf_pads
                c.add_port(f"e{i}", port=ref[pad_port_name_rf])
                electrical.append(f"e{i}")

    pad = pad if isinstance(pad, gf.Component) else gf.get_component(pad)
    x0_pads = -xs / 2 + pad_side_distance
    x0 = x0_pads
    circle_component = None

    if fiducial_top_left:
        top_left_fid = c << gf.get_component(fiducial_top_left)
        top_left_fid.center = (x0 - 150, ys / 2 - edge_to_pad_distance - 50)
    else:
        top_left_fid = c << gf.get_cell(cross)(
            layer=layer_fiducial, length=150, width=20
        )
        top_left_fid.xmax = x0 - 75
        top_left_fid.y = ys / 2 - edge_to_pad_distance - 50

    for i in range(npads):
        ref = c << pad
        ref.rotate(pad_rotation_dc_north)
        ref.xmin = x0 + i * pad_pitch
        ref.ymax = ys / 2 - edge_to_pad_distance
        c.add_port(f"N{i}", port=ref[pad_port_name_top])
        electrical.append(f"N{i}")
    if fiducial_top_right:
        top_right_fid = c << gf.get_component(fiducial_top_right)
        top_right_fid.center = (ref.xmax + 555, ys / 2 - edge_to_pad_distance - 50)
    else:
        if circle_component is None:
            circle_component = gf.get_cell(circle)(layer=layer_fiducial, radius=75)
        top_right_fid = c << circle_component
        top_right_fid.xmin = ref.xmax + 480
        top_right_fid.y = ys / 2 - edge_to_pad_distance - 50

    if fiducial_bottom_left:
        bot_left_fid = c << gf.get_component(fiducial_bottom_left)
        bot_left_fid.center = (x0 - 150, -ys / 2 + edge_to_pad_distance + 50)
    else:
        if circle_component is None:
            circle_component = gf.get_cell(circle)(layer=layer_fiducial, radius=75)
        bot_left_fid = c << circle_component
        bot_left_fid.xmax = x0 - 75
        bot_left_fid.y = -ys / 2 + edge_to_pad_distance + 50

    x0 = x0_pads
    for i in range(npads):
        ref = c << pad
        ref.rotate(pad_rotation_dc_south)
        ref.xmin = x0 + i * pad_pitch
        ref.ymin = -ys / 2 + edge_to_pad_distance
        c.add_port(f"S{i}", port=ref[pad_port_name_bot])
        electrical.append(f"S{i}")
    if fiducial_bottom_right:
        bot_right_fid = c << gf.get_component(fiducial_bottom_right)
        bot_right_fid.center = (ref.xmax + 555, -ys / 2 + edge_to_pad_distance + 75)
    else:
        if circle_component is None:
            circle_component = gf.get_cell(circle)(layer=layer_fiducial, radius=75)
        bot_right_fid = c << circle_component
        bot_right_fid.xmin = ref.xmax + 480
        bot_right_fid.ymin = -ys / 2 + edge_to_pad_distance

    mapping = auto_rename_ports(c, optical, electrical)
    for old in electrical:
        c.add_pin(old, [mapping[old]])
    return c


def die_frame_phix(
    die_frame: gt.ComponentSpecOrComponent = "die_frame",
    nfibers: int = 32,
    npads: int = 60,
    npads_rf: int = 6,
    fiber_pitch: float = 127.0,
    pad_pitch: float = 150.0,
    pad_pitch_gsg: float = 720.0,
    edge_coupler: gt.ComponentSpecOrComponent | None = "edge_coupler_silicon",
    grating_coupler: gt.ComponentSpecOrComponent = "",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_gsg: gt.ComponentSpecOrComponent = "pad_gsg",
    edge_to_pad_distance: float = 200.0,
    edge_to_pad_distance_left: float | None = 0.0,
    pad_port_name_top: str = "e4",
    pad_port_name_bot: str = "e2",
    pad_port_name_rf: str = "e2",
    layer_fiducial: gt.LayerSpec = "M3",
    fiducial_top_left: gt.ComponentSpecOrComponent | None = "",
    fiducial_top_right: gt.ComponentSpecOrComponent | None = "",
    fiducial_bottom_left: gt.ComponentSpecOrComponent | None = "",
    fiducial_bottom_right: gt.ComponentSpecOrComponent | None = "",
    layer_ruler: gt.LayerSpec = "WG",
    ruler_yoffset: float = 0.0,
    ruler_xoffset: float = 0.0,
    fiber_coupler_xoffset: float = 0.0,
    with_right_fiber_coupler: bool = True,
    with_left_fiber_coupler: bool = True,
    text_offset: tuple[float, float] = (20.0, 10.0),
    text: gt.ComponentSpecOrComponent | None = "text_rectangular",
    pad_side_distance: float = 1160.0,
    xoffset_rf_pads: float = 50.0,
    pad_rotation_dc_north: float = 0.0,
    pad_rotation_dc_south: float = 0.0,
    pad_rotation_rf: float = 0.0,
    with_loopback: bool = True,
    ruler_bbox_layers: tuple[gt.LayerSpec, ...] | None = None,
    ruler_bbox_offset: float = 3.0,
    *,
    circle: gt.ComponentSpecOrComponent,
    cross: gt.ComponentSpecOrComponent,
    edge_coupler_array: gt.ComponentSpecOrComponent,
    edge_coupler_array_with_loopback: gt.ComponentSpecOrComponent,
    grating_coupler_array: gt.ComponentSpecOrComponent,
    ruler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A die_frame with grating couplers and pads.

    Args:
        die_frame: die_frame spec.
        nfibers: the number of grating couplers.
        npads: the number of pads.
        npads_rf: the number of RF pads on the left side.
        fiber_pitch: the pitch of the grating couplers, in um.
        pad_pitch: the pitch of the pads, in um.
        pad_pitch_gsg: the pitch of the GSG pads, in um.
        edge_coupler: the grating coupler component.
        grating_coupler: Optional grating coupler.
        cross_section: the cross section.
        pad: the pad component.
        pad_gsg: the GSG pad component.
        edge_to_pad_distance: the distance from the edge to the pads, in um.
        edge_to_pad_distance_left: Optional distance from the left edge to the pads, in um. If None, uses edge_to_pad_distance for both sides.
        pad_port_name_top: name of the pad port name at the top facing south.
        pad_port_name_bot: name of the pad port name at the bottom facing north.
        pad_port_name_rf: name of the RF pad port name.
        layer_fiducial: layer for fiducials.
        fiducial_top_left: optional top-left fiducial. Defaults to the legacy cross on ``layer_fiducial``.
        fiducial_top_right: optional top-right fiducial. Defaults to the legacy circle on ``layer_fiducial``.
        fiducial_bottom_left: optional bottom-left fiducial. Defaults to the legacy circle on ``layer_fiducial``.
        fiducial_bottom_right: optional bottom-right fiducial. Defaults to the legacy circle on ``layer_fiducial``.
        layer_ruler: layer for ruler.
        ruler_yoffset: y-offset for ruler.
        ruler_xoffset: x-offset for ruler.
        fiber_coupler_xoffset: x-offset for fiber couplers.
        with_right_fiber_coupler: if True, adds edge couplers on the right side.
        with_left_fiber_coupler: if True, adds edge couplers on the left side.
        text_offset: offset for text.
        text: text component spec.
        pad_side_distance: distance from the die frame side to the first pad, in um.
        xoffset_rf_pads: RF pads x-offset.
        pad_rotation_dc_north: rotation for DC pads.
        pad_rotation_dc_south: rotation for DC pads.
        pad_rotation_rf: rotation for RF pads.
        with_loopback: if True, adds loopback structures.
        ruler_bbox_layers: layers for bbox.
        ruler_bbox_offset: offset for bbox.

    Notes:
        A PHIX die frame, as gdsfactory9's `die_frame_phix`.
    """

    cross_section = gf.get_cross_section(cross_section)
    pad = gf.get_component(pad)

    return _die_frame_phix(
        "die_frame_phix",
        die_frame,
        nfibers,
        npads,
        npads_rf,
        fiber_pitch,
        pad_pitch,
        pad_pitch_gsg,
        edge_coupler,
        grating_coupler,
        cross_section,
        pad,
        pad_gsg,
        edge_to_pad_distance,
        edge_to_pad_distance_left,
        pad_port_name_top,
        pad_port_name_bot,
        pad_port_name_rf,
        layer_fiducial,
        fiducial_top_left,
        fiducial_top_right,
        fiducial_bottom_left,
        fiducial_bottom_right,
        layer_ruler,
        ruler_yoffset,
        ruler_xoffset,
        fiber_coupler_xoffset,
        with_right_fiber_coupler,
        with_left_fiber_coupler,
        text_offset,
        text,
        pad_side_distance,
        xoffset_rf_pads,
        pad_rotation_dc_north,
        pad_rotation_dc_south,
        pad_rotation_rf,
        with_loopback,
        ruler_bbox_layers,
        ruler_bbox_offset,
        circle=circle,
        cross=cross,
        edge_coupler_array=edge_coupler_array,
        edge_coupler_array_with_loopback=edge_coupler_array_with_loopback,
        grating_coupler_array=grating_coupler_array,
        ruler=ruler,
    )


def die_frame_phix_dc(
    die_frame: gt.ComponentSpecOrComponent = "die_frame",
    nfibers: int = 32,
    npads: int = 59,
    npads_rf: int = 6,
    fiber_pitch: float = 127.0,
    pad_pitch: float = 150.0,
    pad_pitch_gsg: float = 720.0,
    edge_coupler: gt.ComponentSpecOrComponent | None = "edge_coupler_silicon",
    grating_coupler: gt.ComponentSpecOrComponent = "",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_gsg: gt.ComponentSpecOrComponent = "pad_gsg",
    edge_to_pad_distance: float = 200.0,
    pad_port_name_top: str = "e4",
    pad_port_name_bot: str = "e2",
    layer_fiducial: gt.LayerSpec = "M3",
    fiducial_top_left: gt.ComponentSpecOrComponent | None = "",
    fiducial_top_right: gt.ComponentSpecOrComponent | None = "",
    fiducial_bottom_left: gt.ComponentSpecOrComponent | None = "",
    fiducial_bottom_right: gt.ComponentSpecOrComponent | None = "",
    layer_ruler: gt.LayerSpec = "WG",
    ruler_yoffset: float = 0.0,
    ruler_xoffset: float = 0.0,
    with_right_fiber_coupler: bool = True,
    with_left_fiber_coupler: bool = True,
    fiber_coupler_xoffset: float = 0.0,
    text_offset: tuple[float, float] = (20.0, 10.0),
    text: gt.ComponentSpecOrComponent | None = "",
    pad_rotation_dc_north: float = 0.0,
    pad_rotation_dc_south: float = 0.0,
    pad_side_distance: float = 1160.0,
    ruler_bbox_layers: tuple[gt.LayerSpec, ...] | None = None,
    ruler_bbox_offset: float = 3.0,
    *,
    circle: gt.ComponentSpecOrComponent,
    cross: gt.ComponentSpecOrComponent,
    edge_coupler_array: gt.ComponentSpecOrComponent,
    edge_coupler_array_with_loopback: gt.ComponentSpecOrComponent,
    grating_coupler_array: gt.ComponentSpecOrComponent,
    ruler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A PHIX die frame with DC pads only.

    Args:
        die_frame: die_frame spec.
        nfibers: the number of grating couplers.
        npads: the number of pads.
        npads_rf: the number of RF pads on the left side.
        fiber_pitch: the pitch of the grating couplers, in um.
        pad_pitch: the pitch of the pads, in um.
        pad_pitch_gsg: the pitch of the GSG pads, in um.
        edge_coupler: the edge coupler component.
        grating_coupler: Optional grating coupler.
        cross_section: the cross section.
        pad: the pad component.
        pad_gsg: the GSG pad component.
        edge_to_pad_distance: the distance from the edge to the pads, in um.
        pad_port_name_top: name of the pad port name at the top facing south.
        pad_port_name_bot: name of the pad port name at the bottom facing north.
        layer_fiducial: layer for fiducials.
        fiducial_top_left: optional top-left fiducial; defaults to a cross.
        fiducial_top_right: optional top-right fiducial; defaults to a circle.
        fiducial_bottom_left: optional bottom-left fiducial; defaults to a circle.
        fiducial_bottom_right: optional bottom-right fiducial; defaults to a circle.
        layer_ruler: layer for ruler.
        ruler_yoffset: y-offset for ruler.
        ruler_xoffset: x-offset for ruler.
        with_right_fiber_coupler: if True, adds edge couplers on the right side.
        with_left_fiber_coupler: if True, adds edge couplers on the left side.
        fiber_coupler_xoffset: x-offset for fiber couplers.
        text_offset: offset for text.
        text: text component spec.
        pad_rotation_dc_north: rotation for DC pads.
        pad_rotation_dc_south: rotation for DC pads.
        pad_side_distance: distance from the die frame side to the first pad, in um.
        ruler_bbox_layers: layers for bbox.
        ruler_bbox_offset: offset for bbox.

    Notes:
        A PHIX die frame with DC pads only, as gdsfactory9's `die_frame_phix_dc`.
    """

    cross_section = gf.get_cross_section(cross_section)
    pad = gf.get_component(pad)

    return _die_frame_phix(
        "die_frame_phix_dc",
        die_frame,
        nfibers,
        npads,
        npads_rf,
        fiber_pitch,
        pad_pitch,
        pad_pitch_gsg,
        edge_coupler,
        grating_coupler,
        cross_section,
        pad,
        pad_gsg,
        edge_to_pad_distance,
        edge_to_pad_distance,
        pad_port_name_top,
        pad_port_name_bot,
        "e2",
        layer_fiducial,
        fiducial_top_left,
        fiducial_top_right,
        fiducial_bottom_left,
        fiducial_bottom_right,
        layer_ruler,
        ruler_yoffset,
        ruler_xoffset,
        fiber_coupler_xoffset,
        with_right_fiber_coupler,
        with_left_fiber_coupler,
        text_offset,
        text,
        pad_side_distance,
        50.0,
        pad_rotation_dc_north,
        pad_rotation_dc_south,
        0.0,
        True,
        ruler_bbox_layers,
        ruler_bbox_offset,
        circle=circle,
        cross=cross,
        edge_coupler_array=edge_coupler_array,
        edge_coupler_array_with_loopback=edge_coupler_array_with_loopback,
        grating_coupler_array=grating_coupler_array,
        ruler=ruler,
    )


def die_frame_phix_rf(
    die_frame: gt.ComponentSpecOrComponent = "die_frame_rf",
    nfibers: int = 32,
    npads: int = 59,
    npads_rf: int = 6,
    fiber_pitch: float = 127.0,
    pad_pitch: float = 150.0,
    pad_pitch_gsg: float = 720.0,
    edge_coupler: gt.ComponentSpecOrComponent | None = "edge_coupler_silicon",
    grating_coupler: gt.ComponentSpecOrComponent = "",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    pad: gt.ComponentSpecOrComponent = "pad",
    pad_gsg: gt.ComponentSpecOrComponent = "pad_gsg",
    edge_to_pad_distance: float = 200.0,
    pad_port_name_top: str = "e4",
    pad_port_name_bot: str = "e2",
    pad_port_name_rf: str = "e2",
    layer_fiducial: gt.LayerSpec = "M3",
    fiducial_top_left: gt.ComponentSpecOrComponent | None = "",
    fiducial_top_right: gt.ComponentSpecOrComponent | None = "",
    fiducial_bottom_left: gt.ComponentSpecOrComponent | None = "",
    fiducial_bottom_right: gt.ComponentSpecOrComponent | None = "",
    layer_ruler: gt.LayerSpec = "WG",
    ruler_yoffset: float = 0.0,
    ruler_xoffset: float = 0.0,
    with_right_fiber_coupler: bool = True,
    with_left_fiber_coupler: bool = False,
    fiber_coupler_xoffset: float = 0.0,
    text_offset: tuple[float, float] = (20.0, 10.0),
    text: gt.ComponentSpecOrComponent | None = "",
    pad_side_distance: float = 350.0,
    xoffset_rf_pads: float = 50.0,
    pad_rotation_rf: float = 0.0,
    pad_rotation_dc_north: float = 0.0,
    pad_rotation_dc_south: float = 0.0,
    ruler_bbox_layers: tuple[gt.LayerSpec, ...] | None = None,
    ruler_bbox_offset: float = 3.0,
    *,
    circle: gt.ComponentSpecOrComponent,
    cross: gt.ComponentSpecOrComponent,
    edge_coupler_array: gt.ComponentSpecOrComponent,
    edge_coupler_array_with_loopback: gt.ComponentSpecOrComponent,
    grating_coupler_array: gt.ComponentSpecOrComponent,
    ruler: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A PHIX die frame with DC and RF pads.

    Args:
        die_frame: die_frame spec.
        nfibers: the number of grating couplers.
        npads: the number of pads.
        npads_rf: the number of RF pads on the left side.
        fiber_pitch: the pitch of the grating couplers, in um.
        pad_pitch: the pitch of the pads, in um.
        pad_pitch_gsg: the pitch of the GSG pads, in um.
        edge_coupler: the edge coupler component.
        grating_coupler: Optional grating coupler.
        cross_section: the cross section.
        pad: the pad component.
        pad_gsg: the GSG pad component.
        edge_to_pad_distance: the distance from the edge to the pads, in um.
        pad_port_name_top: name of the pad port name at the top facing south.
        pad_port_name_bot: name of the pad port name at the bottom facing north.
        pad_port_name_rf: name of the RF pad port name.
        layer_fiducial: layer for fiducials.
        fiducial_top_left: optional top-left fiducial; defaults to a cross.
        fiducial_top_right: optional top-right fiducial; defaults to a circle.
        fiducial_bottom_left: optional bottom-left fiducial; defaults to a circle.
        fiducial_bottom_right: optional bottom-right fiducial; defaults to a circle.
        layer_ruler: layer for ruler.
        ruler_yoffset: y-offset for ruler.
        ruler_xoffset: x-offset for ruler.
        with_right_fiber_coupler: if True, adds edge couplers on the right side.
        with_left_fiber_coupler: if True, adds edge couplers on the left side.
        fiber_coupler_xoffset: x-offset for fiber couplers.
        text_offset: offset for text.
        text: text component spec.
        pad_side_distance: distance from the die frame side to the first pad, in um.
        xoffset_rf_pads: RF pads x-offset.
        pad_rotation_rf: rotation for RF pads.
        pad_rotation_dc_north: rotation for DC pads.
        pad_rotation_dc_south: rotation for DC pads.
        ruler_bbox_layers: layers for bbox.
        ruler_bbox_offset: offset for bbox.

    Notes:
        A PHIX die frame with DC and RF pads, as gdsfactory9's `die_frame_phix_rf`.
    """

    cross_section = gf.get_cross_section(cross_section)
    pad = gf.get_component(pad)

    return _die_frame_phix(
        "die_frame_phix_rf",
        die_frame,
        nfibers,
        npads,
        npads_rf,
        fiber_pitch,
        pad_pitch,
        pad_pitch_gsg,
        edge_coupler,
        grating_coupler,
        cross_section,
        pad,
        pad_gsg,
        edge_to_pad_distance,
        edge_to_pad_distance,
        pad_port_name_top,
        pad_port_name_bot,
        pad_port_name_rf,
        layer_fiducial,
        fiducial_top_left,
        fiducial_top_right,
        fiducial_bottom_left,
        fiducial_bottom_right,
        layer_ruler,
        ruler_yoffset,
        ruler_xoffset,
        fiber_coupler_xoffset,
        with_right_fiber_coupler,
        with_left_fiber_coupler,
        text_offset,
        text,
        pad_side_distance,
        xoffset_rf_pads,
        pad_rotation_dc_north,
        pad_rotation_dc_south,
        pad_rotation_rf,
        True,
        ruler_bbox_layers,
        ruler_bbox_offset,
        circle=circle,
        cross=cross,
        edge_coupler_array=edge_coupler_array,
        edge_coupler_array_with_loopback=edge_coupler_array_with_loopback,
        grating_coupler_array=grating_coupler_array,
        ruler=ruler,
    )
