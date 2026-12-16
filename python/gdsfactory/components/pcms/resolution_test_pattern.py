import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["resolution_test_pattern"]


@gf.cell
def resolution_test_pattern(
    radius: float = 50.0,
    n_spokes: int = 36,
    width: float = 1.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Radial Siemens star resolution test pattern.

    Creates a circle of alternating filled/empty pie-shaped wedges.
    The pattern is useful for evaluating lithographic resolution,
    as the feature size decreases toward the center.

    Args:
        radius: Outer radius of the star pattern in um.
        n_spokes: Total number of spokes (filled + empty). Must be even.
        width: Target outer edge width of each spoke in um (informational; actual angular width is 360/n_spokes degrees).
        layer: Layer specification for the filled wedges.

    Notes:
        A Siemens star: every other one of `n_spokes` wedges of a `radius`
        disk.
    """
    return cf.resolution_test_pattern(
        radius=radius, n_spokes=n_spokes, width=width, layer=layer
    )
