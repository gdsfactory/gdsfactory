import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ytron_round"]


@gf.cell
def ytron_round(
    rho: float = 1.0,
    arm_lengths: tuple[float, float] = (500.0, 300.0),
    source_length: float = 500.0,
    arm_widths: tuple[float, float] = (200.0, 200.0),
    theta: float = 2.5,
    theta_resolution: float = 10.0,
    layer: gt.LayerSpec = "WG",
) -> gf.Component:
    """Ytron structure for superconducting nanowires.

    McCaughan, A. N., Abebe, N. S., Zhao, Q.-Y. & Berggren, K. K.
    Using Geometry To Sense Current. Nano Lett. 16, 7626-7631 (2016).
    <http://dx.doi.org/10.1021/acs.nanolett.6b03593>

    Args:
        rho: Radius of curvature of ytron intersection point.
        arm_lengths: Lengths of the left and right arms of the yTron, respectively.
        source_length: Length of the source of the yTron.
        arm_widths: Widths of the left and right arms of the yTron, respectively.
        theta: Angle between the two yTron arms.
        theta_resolution: Angle resolution for curvature of ytron intersection point.
        layer: Specific layer(s) to put polygon geometry on.

    Returns:
        Component containing a yTron geometry.

    Notes:
        A yTron: two arms meeting at a round junction of radius `rho` above a
        source; ports `left`, `right` and `source`. `arm_lengths`/`arm_widths` are
        `(left, right)`.
    """
    return cf.ytron_round(
        rho=rho,
        arm_lengths=arm_lengths,
        source_length=source_length,
        arm_widths=arm_widths,
        theta=theta,
        theta_resolution=theta_resolution,
        layer=layer,
    )
