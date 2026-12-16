"""gdsfactory10's mirror of gdsfactory9's ``export/to_np.py``.

gdsfactory9 rasterizes with `skimage.draw.polygon`; gdsfactory10 re-models it with a
vectorized even-odd scanline fill over the polygons it reads from the
component (gdsfactory10 keeps its dependencies to numpy).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from gdsfactory._gdsf import Component
    from gdsfactory.typings import Floats, Layers


__all__ = ["to_np"]


def _fill(
    polygon: Sequence[tuple[float, float]], px: np.ndarray, py: np.ndarray
) -> np.ndarray:
    """A boolean mask of the pixel centres inside `polygon` (even-odd rule)."""
    inside = np.zeros(px.shape, dtype=bool)
    x = polygon[:, 0]
    y = polygon[:, 1]
    count = len(polygon)
    j = count - 1
    for i in range(count):
        xi, yi = x[i], y[i]
        xj, yj = x[j], y[j]
        condition = ((yi > py) != (yj > py)) & (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-30) + xi
        )
        inside ^= condition
        j = i
    return inside


@mirrors("gdsfactory.export.to_np.to_np")
def to_np(
    component: Component,
    nm_per_pixel: int = 20,
    layers: Layers | None = ((1, 0),),
    values: Floats | None = None,
    pad_width: int = 1,
) -> NDArray[np.float64]:
    """A pixelated numpy array from a component's polygons, as gdsfactory9's.

    Re-modeled: the fill is numpy's, and `layers` are `(layer, datatype)`
    pairs (no PDK).

    Args:
        component: Component.
        nm_per_pixel: you can go from 20 (coarse) to 4 (fine).
        layers: to convert. Order matters (latter overwrite former). Defaults to WG. If None, converts all layers.
        values: associated to each layer (defaults to 1).
        pad_width: padding pixels around the image.

    Returns:
        Result of type `NDArray[np.float64]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.export.to_np import to_np

        arr = to_np(gf.components.rectangle(size=(2, 1)), nm_per_pixel=100)
        arr.shape
        ```
    """
    pixels_per_um = (1 / nm_per_pixel) * 1e3
    (xmin, ymin), (xmax, ymax) = component.bbox
    shape = (
        int(np.ceil((xmax - xmin) * pixels_per_um)),
        int(np.ceil((ymax - ymin) * pixels_per_um)),
    )
    image = np.zeros(shape, dtype=float)
    flat = component.copy_anonymous()
    flat.flatten()
    if layers is None:
        # The flattened component's layers, since a referenced cell's polygons
        # count too.
        layers = tuple(flat.layer_pairs())
    values = values or [1] * len(layers)

    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    # `shape[0]` is the x extent, `shape[1]` the y extent (gdsfactory's
    # `to_np` array is indexed `[x, y]`).
    px = xmin + (rows + 0.5) / pixels_per_um
    py = ymin + (cols + 0.5) / pixels_per_um

    for layer, value in zip(layers, values, strict=True):
        for polygon in flat.polygon_contours(layer):
            mask = _fill(np.asarray(polygon.exterior, dtype=np.float64), px, py)
            for hole in polygon.holes:
                mask &= ~_fill(np.asarray(hole, dtype=np.float64), px, py)
            image[mask] = value
    return np.pad(image, pad_width=pad_width)
