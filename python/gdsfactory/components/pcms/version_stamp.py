import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["pixel", "qrcode", "version_stamp"]


@gf.cell
def pixel(size: int = 1, layer: gt.LayerSpec = "WG") -> gf.Component:
    """Returns a square pixel, the building block of the QR code.

    Args:
        size: side length of the square, in um.
        layer: layer to use.

    Notes:
        A `size` square centred on the origin.
    """
    return cf.pixel(size=size, layer=layer)


@gf.cell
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
    return cf.qrcode(data=data, psize=psize, layer=layer)


@gf.cell
def version_stamp(
    labels: tuple[str, ...] = ("demo_label",),
    with_qr_code: bool = False,
    layer: gt.LayerSpec = "WG",
    pixel_size: int = 1,
    version: str | None = "",
    text_size: int = 10,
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
