from collections.abc import Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt


@gf.cell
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
    return cf.via(
        size=size,
        layer=layer,
        enclosure=enclosure,
        pitch=pitch,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        bbox_layers=bbox_layers,
        bbox_offset=bbox_offset,
        bbox_offsets=bbox_offsets,
    )


@gf.cell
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
    return cf.via_circular(
        radius=radius,
        layer=layer,
        enclosure=enclosure,
        pitch=pitch,
        column_pitch=column_pitch,
        row_pitch=row_pitch,
        angle_resolution=angle_resolution,
    )


@gf.cell
def via1(
    size_x: float = 0.7, size_y: float = 0.7, layer: gt.LayerSpec = "VIA1"
) -> gf.Component:
    """A `via` on `VIA1` (M1 to M2).

    Args:
        size_x: size in x.
        size_y: size in y.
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
    return cf.via1(size=(size_x, size_y), layer=layer, via="via")


@gf.cell
def via2(
    size_x: float = 0.7, size_y: float = 0.7, layer: gt.LayerSpec = "VIA2"
) -> gf.Component:
    """A `via` on `VIA2` (M2 to MTOP).

    Args:
        size_x: size in x.
        size_y: size in y.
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
    return cf.via2(size=(size_x, size_y), layer=layer, via="via")


@gf.cell
def viac(
    size_x: float = 0.7, size_y: float = 0.7, layer: gt.LayerSpec = "VIAC"
) -> gf.Component:
    """A `via` on `VIAC` (contact to M1).

    Args:
        size_x: size in x.
        size_y: size in y.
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
    return cf.viac(size=(size_x, size_y), layer=layer, via="via")
