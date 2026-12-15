from collections.abc import Callable, Sequence

import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["text_rectangular", "text_rectangular_multi_layer"]


@gf.cell
def text_rectangular(
    text: str = "abcd",
    size: float = 10.0,
    position: tuple[float, float] = (0.0, 0.0),
    justify: str = "left",
    layer: gt.LayerSpec = "WG",
    layers: Sequence[gt.LayerSpec] | None = None,
    font: Callable[[], dict[str, list[str]]] | None = None,
) -> gf.Component:
    """Pixel based font, guaranteed to be manhattan, without acute angles.

    Args:
        text: string.
        size: pixel size in um.
        position: coordinate.
        justify: left, right or center.
        layer: for text.
        layers: optional for duplicating the text.
        font: function that returns dictionary of characters.

    Notes:
        `text` in the 5x5 pixel font, `size` per pixel, the whole block offset
        by `position`; lines split on newlines,
        each `6 * size` below the last. `justify` (left, center, right) aligns the
        text's left edge, middle or right edge with `position`'s x. `layers` draws
        it on extra layers too.
    """
    return cf.text_rectangular(
        text=text,
        size=size,
        position=position,
        justify=justify,
        layer=layer,
        layers=layers,
        font=font,
    )


@gf.cell
def text_rectangular_multi_layer(
    text: str = "abcd",
    layers: Sequence[gt.LayerSpec] = ("WG", "M1", "M2", "MTOP"),
    text_factory: gt.ComponentSpecOrComponent = "text_rectangular",
    size: float = 10.0,
    justify: str = "left",
) -> gf.Component:
    """Returns rectangular text in different layers.

    Args:
        text: string of text.
        layers: list of layers to replicate the text.
        text_factory: function to create the text Components.
        size:
        justify:

    Keyword Args:
        size: pixel size.
        position: coordinate.
        justify: left, right or center.
        font: function that returns dictionary of characters.

    Notes:
        `text_factory` drawn on each of `layers` (WG, M1, M2 and MTOP by
        default).
    """
    return cf.text_rectangular_multi_layer(
        text=text, layers=layers, text_factory=text_factory, size=size, justify=justify
    )
