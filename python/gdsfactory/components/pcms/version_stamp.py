import gdsfactory as gf
from gdsfactory.component_functions.layers import get_layer
import gdsfactory.component_functions as cf


@gf.cell
def pixel(size=1, layer="WG"):
    """Returns a square pixel, the building block of the QR code.

    Args:
        size: side length of the square, in um.
        layer: layer to use.

    Notes:
        A `size` square centred on the origin.
    """
    return cf.pixel(size=size, layer=layer)


@gf.cell
def qrcode(data="mask01", psize=1, layer="WG"):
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
    return cf.qrcode(data=data, psize=psize, layer=layer)


@gf.cell
def version_stamp(
    labels=("demo_label",),
    with_qr_code=False,
    layer="WG",
    pixel_size=1,
    version="",
    text_size=10,
):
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
    return cf.version_stamp(
        labels=labels,
        with_qr_code=with_qr_code,
        layer=layer,
        pixel_size=pixel_size,
        version=version,
        text_size=text_size,
        qrcode="qrcode",
        text="text",
    )
