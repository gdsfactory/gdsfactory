"""vias.via: gdsfactory-compatible cells rebuilt with gdsfactory10."""

from collections.abc import Sequence

import numpy as np

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["via", "via1", "via2", "via_circular", "viac"]


def via(
    size: tuple[float, float] = (0.7, 0.7),
    layer: gt.LayerSpec = "VIAC",
    enclosure: float = 1.0,
    pitch: float = 2.0,
    column_pitch: float | None = 0.0,
    row_pitch: float | None = 0.0,
    bbox_layers: Sequence[gt.LayerSpec] | None = None,
    bbox_offset: float = 0.0,
    bbox_offsets: Sequence[float] | None = None,
) -> gf.Component:
    """Rectangular via.

    Args:
        size: in x and y direction.
        layer: via layer.
        enclosure: inclusion of via.
        pitch: pitch between vias.
        column_pitch: Optional pitch between columns of vias. Default is pitch.
        row_pitch: Optional pitch between rows of vias. Default is pitch.
        bbox_layers: layers for the bounding box.
        bbox_offset: in um.
        bbox_offsets: List of offsets for each bbox_layer.

    ```text
        enclosure
        _________________________________________
        |<--->                                  |
        |             gap[0]    size[0]         |
        |             <------> <----->          |
        |      ______          ______           |
        |     |      |        |      |          |
        |     |      |        |      |  size[1] |
        |     |______|        |______|          |
        |      <------------->                  |
        |           pitch                       |
        |_______________________________________|
    ```

    Notes:
        One via, centred on the origin. It records its size, pitch and enclosure
        in `info` for a via stack to read; `column_pitch`/`row_pitch` 0 mean
        `pitch`. `bbox_layers` draws a bounding box on each, grown by
        `bbox_offsets` (or every entry by `bbox_offset`).
    """
    size_x, size_y = size
    c = gf.Component("via")
    c.add_rectangle(get_layer(layer), -size_x / 2, -size_y / 2, size_x / 2, size_y / 2)
    for bbox_layer, bbox in zip(
        bbox_layers or (), bbox_offsets or (bbox_offset,) * len(bbox_layers or ())
    ):
        c.add_rectangle(
            get_layer(bbox_layer),
            -size_x / 2 - bbox,
            -size_y / 2 - bbox,
            size_x / 2 + bbox,
            size_y / 2 + bbox,
        )
    c.info["row_pitch"] = row_pitch or pitch
    c.info["column_pitch"] = column_pitch or pitch
    c.info["enclosure"] = enclosure
    c.info["xsize"] = size_x
    c.info["ysize"] = size_y
    return c


def via_circular(
    radius: float = 0.35,
    layer: gt.LayerSpec = "VIAC",
    enclosure: float = 1.0,
    pitch: float | None = 2.0,
    column_pitch: float | None = 0.0,
    row_pitch: float | None = 0.0,
    angle_resolution: float = 2.5,
) -> gf.Component:
    """Circular via.

    Args:
        radius: in um.
        layer: via layer.
        enclosure: inclusion of via in um for the layer above.
        pitch: pitch between vias.
        column_pitch: Optional pitch between columns of vias. Default is pitch.
        row_pitch: Optional pitch between rows of vias. Default is pitch.
        angle_resolution: number of degrees per point.

    Notes:
        A round via of `radius`, centred on the origin, recording the same
        `info` keys (with `radius`).
    """
    if radius <= 0:
        raise ValueError(f"radius={radius} must be > 0")
    c = gf.Component("via_circular")
    t = np.linspace(0, 360, int(360 / angle_resolution) + 1) * np.pi / 180
    c.add_polygon(
        list(zip((radius * np.cos(t)).tolist(), (radius * np.sin(t)).tolist())),
        get_layer(layer),
    )
    c.info["row_pitch"] = row_pitch or pitch
    c.info["column_pitch"] = column_pitch or pitch
    c.info["enclosure"] = enclosure
    c.info["radius"] = radius
    c.info["xsize"] = 2 * radius
    c.info["ysize"] = 2 * radius
    return c


def _via(
    name: str,
    size_x: float,
    size_y: float,
    layer: gt.LayerSpec,
    *,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A named single via: one `via`, its `info` copied onto this cell."""
    c = gf.Component(name)
    one = gf.get_cell(via)(size=(size_x, size_y), layer=layer)
    c << one
    c.copy_child_info(one)
    # gdsfactory flattens here, so the netlist records no instances.
    c.flatten()
    return c


def via1(
    size: tuple[float, float] = (0.7, 0.7),
    layer: gt.LayerSpec = "VIA1",
    *,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `via` on `VIA1` (M1 to M2).

    Args:
        size: size in x and y.
        layer: via layer.

    ```text
        enclosure
        _________________________________________
        |<--->                                  |
        |             gap[0]    size[0]         |
        |             <------> <----->          |
        |      ______          ______           |
        |     |      |        |      |          |
        |     |      |        |      |  size[1] |
        |     |______|        |______|          |
        |      <------------->                  |
        |           pitch                       |
        |_______________________________________|
    ```
    """
    size_x, size_y = size
    return _via("via1", size_x, size_y, layer, via=via)


def via2(
    size: tuple[float, float] = (0.7, 0.7),
    layer: gt.LayerSpec = "VIA2",
    *,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `via` on `VIA2` (M2 to MTOP).

    Args:
        size: size in x and y.
        layer: via layer.

    ```text
        enclosure
        _________________________________________
        |<--->                                  |
        |             gap[0]    size[0]         |
        |             <------> <----->          |
        |      ______          ______           |
        |     |      |        |      |          |
        |     |      |        |      |  size[1] |
        |     |______|        |______|          |
        |      <------------->                  |
        |           pitch                       |
        |_______________________________________|
    ```
    """
    size_x, size_y = size
    return _via("via2", size_x, size_y, layer, via=via)


def viac(
    size: tuple[float, float] = (0.7, 0.7),
    layer: gt.LayerSpec = "VIAC",
    *,
    via: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `via` on `VIAC` (contact to M1).

    Args:
        size: size in x and y.
        layer: via layer.

    ```text
        enclosure
        _________________________________________
        |<--->                                  |
        |             gap[0]    size[0]         |
        |             <------> <----->          |
        |      ______          ______           |
        |     |      |        |      |          |
        |     |      |        |      |  size[1] |
        |     |______|        |______|          |
        |      <------------->                  |
        |           pitch                       |
        |_______________________________________|
    ```
    """
    size_x, size_y = size
    return _via("viac", size_x, size_y, layer, via=via)
