import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["ring_double"]


@gf.cell(symbol="ring-double")
def ring_double(
    gap: float = 0.2,
    gap_top: float | None = 0.0,
    gap_bot: float | None = 0.0,
    radius: float | None = 10.0,
    length_x: float = 0.01,
    length_y: float = 0.01,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    length_extension: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    straight: gt.ComponentSpecOrComponent = "straight",
    coupler_ring: gt.ComponentSpecOrComponent = "coupler_ring",
    coupler_ring_top: gt.ComponentSpecOrComponent | None = None,
) -> gf.Component:
    """Returns a double bus ring.

    two couplers (ct: top, cb: bottom)
    connected with two vertical straights (sl: left, sr: right)

    Args:
        gap: gap between for coupler.
        gap_top: gap for the top coupler. Defaults to gap.
        gap_bot: gap for the bottom coupler. Defaults to gap.
        radius: for the bend and coupler.
        length_x: ring coupler length.
        length_y: vertical straight length.
        bend: 90 degrees bend spec.
        length_extension: straight length extension at the end of the coupler bottom ports.
        cross_section: cross_section spec.
        straight: straight spec.
        coupler_ring: ring coupler spec.
        coupler_ring_top: top ring coupler spec. Defaults to coupler_ring.

    ```text
           o2──────▲─────────o3
                   │gap_top
           xx──────▼─────────xxx
          xxx                   xxx
        xxx                       xxx
       xx                           xxx
       x                             xxx
      xx                              xx▲
      xx                              xx│length_y
      xx                              xx▼
      xx                             xx
       xx          length_x          x
        xx     ◄───────────────►    x
         xx                       xxx
           xx                   xxx
            xxx──────▲─────────xxx
                     │gap
             o1──────▼─────────◄──────────────► o4
                                length_extension
    ```

    Notes:
        An add-drop ring: two `coupler_ring`s, the top one turned half round,
        joined by risers of `length_y`. `o1`/`o2` are the lower bus, `o3`/`o4` the
        upper (`o3` west). `gap_top`/`gap_bot` 0 mean `gap`.
    """
    return cf.ring_double(
        gap=gap,
        gap_top=gap_top,
        gap_bot=gap_bot,
        radius=radius,
        length_x=length_x,
        length_y=length_y,
        bend=bend,
        length_extension=length_extension,
        cross_section=cross_section,
        straight=straight,
        coupler_ring=coupler_ring,
        coupler_ring_top=coupler_ring_top,
    )
