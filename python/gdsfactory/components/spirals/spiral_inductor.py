import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["spiral_inductor"]


@gf.cell(symbol="inductor-electrical")
def spiral_inductor(
    width: float = 3.0,
    pitch: float = 3.0,
    turns: int = 16,
    outer_diameter: float = 800,
    tail: float = 50.0,
    layer: gt.LayerSpec = "M1",
) -> gf.Component:
    """Polygonal spiral inductor.

    Args:
        width: Metal trace width in micrometers.
        pitch:
        turns:
        outer_diameter:
        tail:
        layer:

    Returns:
        Component with 2 RF ports:
          P1  ->  entry terminal  (layer_winding)
          P2  ->  exit terminal   (layer_underpass)

    Notes:
        A spiral inductor: a `tail` lead, `2 * turns` semicircles whose radius
        shrinks by `(pitch + width) / 2` each turn, and a closing `tail`; ports
        `e1` and `e2`.
    """
    return cf.spiral_inductor(
        width=width,
        pitch=pitch,
        turns=turns,
        outer_diameter=outer_diameter,
        tail=tail,
        layer=layer,
    )
