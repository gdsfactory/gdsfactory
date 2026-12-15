import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["mode_converter"]


@gf.cell
def mode_converter(
    gap: float = 0.3,
    length: float = 10.0,
    coupler_straight_asymmetric: gt.ComponentSpecOrComponent = "coupler_straight_asymmetric",
    bend: gt.ComponentSpecOrComponent = "bend_s_mode_converter",
    taper: gt.ComponentSpecOrComponent = "taper",
    mm_width: float = 1.2,
    mc_mm_width: float = 1.0,
    sm_width: float = 0.5,
    taper_length: float = 25.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    r"""Returns Mode converter from TE0 to TE1.

    By matching the effective indices of two waveguides with different widths,
    light can couple from different transverse modes e.g. TE0 <-> TE1.
    <https://doi.org/10.1109/JPHOT.2019.2941742>

    Args:
        gap: directional coupler gap.
        length: coupler length interaction.
        coupler_straight_asymmetric: spec.
        bend: spec.
        taper: spec.
        mm_width: input/output multimode waveguide width.
        mc_mm_width: mode converter multimode waveguide width
        sm_width: single mode waveguide width.
        taper_length: taper length.
        cross_section: cross_section spec.

    ```text
        o2 ---           --- o4
              \         /
               \       /
                -------
        o1 -----=======----- o3
                |-----|
                length
    ```

        = : multimode width
        - : singlemode width

    Notes:
        A mode converter: a `coupler_straight_asymmetric` of a single-mode
        (`sm_width`) and a multimode (`mc_mm_width`) guide, the multimode one
        tapered to `mm_width` at both ends (`o1`, `o3`), the single-mode one
        bent away by `bend_s_mode_converter`s (`o2`, `o4`). gdsfactory9's coupler,
        bend and taper are components; here the demo's.
    """
    return cf.mode_converter(
        gap=gap,
        length=length,
        coupler_straight_asymmetric=coupler_straight_asymmetric,
        bend=bend,
        taper=taper,
        mm_width=mm_width,
        mc_mm_width=mc_mm_width,
        sm_width=sm_width,
        taper_length=taper_length,
        cross_section=cross_section,
    )
