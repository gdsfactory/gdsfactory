import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = [
    "crossing",
    "crossing45",
    "crossing_arm",
    "crossing_etched",
    "crossing_linear_taper",
]


@gf.cell(symbol="crossing-arm")
def crossing_arm(
    r1: float = 3.0,
    r2: float = 1.1,
    w: float = 1.2,
    L: float = 3.4,
    layer_slab: gt.LayerSpec = "SLAB150",
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """Returns crossing arm.

    Args:
        r1: ellipse radius1.
        r2: ellipse radius2.
        w: width in um.
        L: length in um.
        layer_slab: for the shallow etch.
        cross_section: spec.

    Notes:
        One arm of a crossing: an elliptical slab pad under a core that widens
        to `w` at the centre.
    """
    return cf.crossing_arm(
        r1=r1,
        r2=r2,
        w=w,
        L=L,
        layer_slab=layer_slab,
        cross_section=cross_section,
        ellipse="ellipse",
    )


@gf.cell(symbol="crossing")
def crossing(arm: gt.ComponentSpecOrComponent = "crossing_arm") -> gf.Component:
    """Waveguide crossing.

    Args:
        arm: arm spec.

    Notes:
        A waveguide crossing: four `arm`s turned a quarter apart.
    """
    return cf.crossing(arm=arm)


@gf.cell(symbol="crossing")
def crossing_etched(
    width: float = 0.5,
    r1: float = 3.0,
    r2: float = 1.1,
    w: float = 1.2,
    L: float = 3.4,
    layer_wg: gt.LayerSpec = "WG",
    layer_slab: gt.LayerSpec = "SLAB150",
) -> gf.Component:
    """Waveguide crossing.

    Full crossing has to be on WG layer (to start with a 220nm slab).
    Then we etch the ellipses down to 150nm slabs and we keep linear taper at 220nm.

    Args:
        width: input waveguides width.
        r1: radii.
        r2: radii.
        w: wide width.
        L: length.
        layer_wg: waveguide layer.
        layer_slab: shallow etch layer.

    Notes:
        A crossing drawn on one layer: two crossed ellipses and a cross-shaped
        taper.
    """
    return cf.crossing_etched(
        width=width,
        r1=r1,
        r2=r2,
        w=w,
        L=L,
        layer_wg=layer_wg,
        layer_slab=layer_slab,
        ellipse="ellipse",
    )


@gf.cell(symbol="crossing")
def crossing_linear_taper(
    width1: float = 2.5,
    width2: float = 0.5,
    length: float = 3.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    taper: gt.ComponentSpecOrComponent = "taper",
) -> gf.Component:
    """Returns Crossing based on a taper.

    The default is a dummy taper.

    Args:
        width1: input width.
        width2: output width.
        length: taper length.
        cross_section: cross_section spec.
        taper: taper spec.

    Notes:
        A crossing of four `taper`s, `width1` at the centre and `width2` at the
        ports.
    """
    return cf.crossing_linear_taper(
        width1=width1,
        width2=width2,
        length=length,
        cross_section=cross_section,
        taper=taper,
    )


@gf.cell(symbol="crossing45")
def crossing45(
    crossing: gt.ComponentSpecOrComponent = "crossing",
    port_spacing: float = 40.0,
    dx: float = 0.0,
    alpha: float = 0.08,
    npoints: int = 101,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bends: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""Returns 45deg crossing with bends.

    Args:
        crossing: crossing function.
        port_spacing: target I/O port spacing.
        dx: target length.
        alpha: optimization parameter. diminish it for tight bends,
        npoints:
        cross_section:
        cross_section_bends:

          increase it if raises assertion angle errors
        npoints: number of points.
        cross_section: cross_section spec.
        cross_section_bends: cross_section spec.


    The 45 Degree crossing CANNOT be kept as an SRef since
    we only allow for multiples of 90Deg rotations in SRef.

    ```text
        ----   ----
            \ /
             X
            / \
        ---    ----
    ```

    Notes:
        A 45-degree crossing with Bezier bends, as gdsfactory9's `crossing45`
        (the crossing is placed off-grid at 45 degrees).
    """
    return cf.crossing45(
        crossing=crossing,
        port_spacing=port_spacing,
        dx=dx,
        alpha=alpha,
        npoints=npoints,
        cross_section=cross_section,
        cross_section_bends=cross_section_bends,
        bezier="bezier",
    )
