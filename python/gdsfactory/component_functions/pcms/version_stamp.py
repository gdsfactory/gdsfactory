"""pcms.version_stamp: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["pixel", "qrcode", "version_stamp"]


def pixel(size: int = 1, layer: gt.LayerSpec = "WG") -> gf.Component:
    """Returns a square pixel, the building block of the QR code.

    Args:
        size: side length of the square, in um.
        layer: layer to use.

    Notes:
        A `size` square centred on the origin.
    """
    c = gf.Component("pixel")
    a = size / 2
    c.add_polygon([(a, a), (a, -a), (-a, -a), (-a, a)], get_layer(layer))
    return c


def qrcode(
    data: str = "mask01", psize: int = 1, layer: gt.LayerSpec = "WG"
) -> gf.Component:
    """Returns QRCode.

    Args:
        data: string to encode.
        psize: pixel size.
        layer: layer to use.

    Notes:
        A QR code: a `psize` square per dark module, at `(i * psize, j * psize)`
        for matrix row `i` and column `j`, as gdsfactory9's `qrcode` places a pixel.
        The matrix comes from `gdsfactory.qr_matrix`, so the demo needs no
        `qrcode` package.
    """
    c = gf.Component("qrcode")
    lay = get_layer(layer)
    a = psize / 2
    for i, row in enumerate(gf.qr_matrix(data)):
        for j, value in enumerate(row):
            if value:
                x, y = i * psize, j * psize
                c.add_polygon(
                    [(x + a, y + a), (x + a, y - a), (x - a, y - a), (x - a, y + a)],
                    lay,
                )
    return c


def version_stamp(
    labels: tuple[str, ...] = ("demo_label",),
    with_qr_code: bool = False,
    layer: gt.LayerSpec = "WG",
    pixel_size: int = 1,
    version: str | None = "",
    text_size: int = 10,
    *,
    qrcode: gt.ComponentSpecOrComponent,
    text: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """Component with module version and date.

    Args:
        labels: Iterable of labels.
        with_qr_code: Whether to add a QR code with the date.
        layer: Layer to use.
        pixel_size: Pixel size.
        version: Version string.
        text_size: Text size.

    Notes:
        A module-version and date stamp of text labels, as gdsfactory9's
        `version_stamp`. The date is the live clock, so the geometry is not
        reproducible.
    """
    import datetime
    import platform

    now = datetime.datetime.now()
    timestamp = f"{now:%Y-%m-%d %H:%M:%S}"
    short_stamp = f"{now:%y.%m.%d.%H.%M.%S}"

    c = gf.Component("version_stamp")
    x = 0.0
    if with_qr_code:
        code = gf.get_cell(qrcode)(
            layer=layer, data=f"{timestamp}/{platform.node()}", psize=pixel_size
        )
        q = c << code
        q.center = (0.0, 0.0)
        x = q.xsize * 0.5 + 10

    _ = c << gf.get_cell(text)(
        position=(x, text_size + 2 * pixel_size),
        text=short_stamp,
        layer=layer,
        justify="left",
        size=text_size,
    )
    if version:
        _ = c << gf.get_cell(text)(
            position=(x, 0), text=version, layer=layer, justify="left", size=text_size
        )
    for i, line in enumerate(labels):
        _ = c << gf.get_cell(text)(
            position=(x, -(i + 1) * (text_size + 2 * pixel_size)),
            text=line,
            layer=layer,
            justify="left",
            size=text_size,
        )
    c.flatten()
    return c
