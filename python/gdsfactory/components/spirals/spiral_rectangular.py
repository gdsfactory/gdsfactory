import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["spiral_rectangular"]


@gf.cell
def spiral_rectangular(
    n_turns: int = 4,
    width: float = 1.0,
    start_length: float = 10.0,
    pitch: float = 3.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Returns a rectangular/Manhattan spiral as a polygon.

    Each segment grows by pitch per half-turn, building an expanding
    rectangular spiral. The outline is created with the given width offset.

    Args:
        n_turns: number of full turns.
        width: width of the spiral trace.
        start_length: initial segment length.
        pitch: spacing between adjacent turns (center-to-center).
        layer: layer spec.

    Notes:
        A rectangular spiral out from the origin: right, up, left, down, each
        pair of segments `pitch` longer than the last.
    """
    return cf.spiral_rectangular(
        n_turns=n_turns,
        width=width,
        start_length=start_length,
        pitch=pitch,
        layer=layer,
    )
