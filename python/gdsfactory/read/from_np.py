"""gdsfactory10's mirror of gdsfactory9's ``read/from_np.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    import gdsfactory as gf
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import LayerSpec, PathType


__all__ = ["compute_area_signed", "from_image", "from_np"]


@mirrors("gdsfactory.read.from_np.compute_area_signed")
def compute_area_signed(pr: NDArray[np.float64]) -> float:
    """The signed area of a ring (>= 0 is counter-clockwise), as gdsfactory9's.

    Args:
        pr: Pr.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.read.from_np import compute_area_signed

        compute_area_signed(np.array([[0, 0], [4, 0], [4, 2], [0, 2]], dtype=float))
        ```
    """
    xs, ys = map(list, zip(*pr, strict=False))
    xs.append(xs[1])
    ys.append(ys[1])
    return sum(xs[i] * (ys[i + 1] - ys[i - 1]) for i in range(1, len(pr))) / 2.0


@mirrors("gdsfactory.read.from_np.from_image")
def from_image(
    image_path: PathType,
    nm_per_pixel: int = 20,
    layer: LayerSpec = (1, 0),
    threshold: float = 0.99,
    invert: bool = True,
) -> Component:
    """A component from an image file, as gdsfactory9's `from_image`.

    Re-modeled: gdsfactory10 has no matplotlib/PIL, so the image is loaded from a NumPy
    ``.npy`` array (a 3-channel image is flattened to luminance); the other arguments go to
    `from_np`.

    Args:
        image_path: png file path.
        nm_per_pixel: scale_factor.
        layer: layer tuple to output gds.
        threshold: value along which to find contours in the array.
        invert: Invert.

    Returns:
        Resulting component.
    """
    import numpy as np

    img = np.load(image_path)
    if getattr(img, "ndim", 0) == 3:
        img = 0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]
    return from_np(
        np.asarray(img),
        nm_per_pixel=nm_per_pixel,
        layer=layer,
        threshold=threshold,
        invert=invert,
    )


@mirrors("gdsfactory.read.from_np.from_np")
def from_np(
    ndarray: NDArray[np.float64],
    nm_per_pixel: int = 20,
    layer: tuple[int, int] = (1, 0),
    threshold: float = 0.99,
    invert: bool = True,
) -> Component:
    """A component from a 2D ndarray, as gdsfactory9's `from_np`.

    Contours are `skimage.measure.find_contours` at `threshold`, combined from
    the outside in so an island inside a hole is restored after its enclosing
    hole is subtracted (gdsfactory9's even-odd nesting). `layer` is a
    `(layer, datatype)` pair.

    Args:
        ndarray: 2D ndarray representing the device layout.
        nm_per_pixel: scale_factor.
        layer: layer tuple to output gds.
        threshold: value along which to find contours in the array.
        invert: invert the mask.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import numpy as np
        from gdsfactory.read.from_np import from_np

        img = np.zeros((20, 20), dtype=float)
        img[4:16, 4:16] = 1.0
        try:
            from_np(img, nm_per_pixel=100, invert=False).plot()
        except ModuleNotFoundError as err:
            print(f"optional dependency not installed: {err}")
        ```
    """
    import numpy as np
    from skimage import measure

    from gdsfactory import boolean
    from gdsfactory._gdsf import Component

    padded = np.pad(np.asarray(ndarray), 2)
    contours = measure.find_contours(padded, threshold)
    assert len(contours) > 0, (
        f"no contours found for threshold = {threshold}, maybe you can reduce the"
        " threshold"
    )
    scale = nm_per_pixel * 1e-3
    layer = tuple(layer)
    if not invert:
        c = Component()
        for contour in contours:
            if compute_area_signed(contour) >= 0:
                c.add_polygon((contour * scale).tolist(), layer=layer)
        # Nested kept contours union to their outermost enclosure.
        from gdsfactory import merge

        return merge(c, layer=layer)

    def one(contour: np.ndarray) -> gf.Component:
        part = Component()
        part.add_polygon((contour * scale).tolist(), layer=layer)
        return part

    region = None
    for area, contour in sorted(
        ((compute_area_signed(contour), contour) for contour in contours),
        key=lambda item: abs(item[0]),
        reverse=True,
    ):
        part = one(contour)
        if region is None:
            region = part
        else:
            region = boolean(region, part, "or" if area < 0 else "not")
    assert region is not None, "no contours found"
    return region
