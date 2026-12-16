import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["fractal"]


@gf.cell
def fractal(
    fractal_type: str = "sierpinski_triangle",
    depth: int = 4,
    size: float = 100.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a fractal pattern.

    Args:
        fractal_type: type of fractal.
        depth: recursion depth (max recommended: 6).
        size: overall size of the fractal.
        layer: layer spec.

    Notes:
        A fractal of `depth` levels, `size` across: a Sierpinski triangle or
        carpet, or a Vicsek cross or saltire.
    """
    return cf.fractal(fractal_type=fractal_type, depth=depth, size=size, layer=layer)
