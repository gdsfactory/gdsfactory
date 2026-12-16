"""pcms.vernier_scale: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory.component_functions.layers import get_layer

__all__ = ["vernier_scale"]


def vernier_scale(
    n_divisions: int = 10,
    pitch_main: float = 10.0,
    pitch_vernier: float = 9.8,
    mark_width: float = 1.0,
    mark_height_main: float = 20.0,
    mark_height_vernier: float = 15.0,
    layer_main: gt.LayerSpec = "WG",
    layer_vernier: gt.LayerSpec = "SLAB150",
) -> gf.Component:
    """Vernier scale for overlay measurement.

    Creates two rows of rectangular marks: a main scale and a vernier scale.
    The slight pitch difference between the two scales allows sub-pitch
    overlay measurement. The zero marks of both scales are centered at the
    origin.

    Args:
        n_divisions: Number of marks on each side of the center mark (total marks per scale = 2 * n_divisions + 1).
        pitch_main: Center-to-center spacing of main scale marks in um.
        pitch_vernier: Center-to-center spacing of vernier scale marks in um.
        mark_width: Width of each rectangular mark in um.
        mark_height_main: Height of each main scale mark in um.
        mark_height_vernier: Height of each vernier scale mark in um.
        layer_main: Layer specification for the main scale marks.
        layer_vernier: Layer specification for the vernier scale marks.

    Notes:
        A vernier: marks `pitch_main` apart below the x axis on `layer_main`,
        and marks `pitch_vernier` apart above it on `layer_vernier`.
    """
    c = gf.Component("vernier_scale")
    hw = mark_width / 2
    for layer, pitch, height in (
        (layer_main, pitch_main, -mark_height_main),
        (layer_vernier, pitch_vernier, mark_height_vernier),
    ):
        lay = get_layer(layer)
        for i in range(-n_divisions, n_divisions + 1):
            x = i * pitch
            c.add_polygon(
                [(x - hw, 0), (x + hw, 0), (x + hw, height), (x - hw, height)], lay
            )
    return c
