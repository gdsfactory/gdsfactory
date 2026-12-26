import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt

__all__ = ["coupler90", "coupler90circular"]


@gf.cell(symbol="coupler90")
def coupler90(
    gap: float = 0.2,
    radius: float | None = 10.0,
    length_straight: float | None = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bend: gf.cross_section.CrossSectionSpec | None = None,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    straight: gt.ComponentSpecOrComponent = "straight",
) -> gf.Component:
    """Straight coupled to a bend.

    Args:
        gap: um.
        radius: um.
        length_straight: optional length of the straight waveguide.
        cross_section: cross_section spec.
        cross_section_bend: optional bend cross_section spec. `None` uses `cross_section`.
        bend: bend spec.
        straight: for straight.

    ```text
            o3
             |
            /
           /
       o2_/
       o1___o4
    ```

    Notes:
        A straight along y=0 with a 90-degree bend above it, `gap` apart:
        `o1`/`o2` west (straight, bend), `o3` the bend's north end, `o4` the
        straight's east end. `length_straight` 0 means the bend's width;
        `cross_section_bend` is the bend's profile (the straight keeps
        `cross_section`), a band beyond its core surfacing as `e1`/`e2`.

        `bend` is the bend cell, as gdsfactory9's: the default is this SDK's Euler
        bend, and a caller may hand a resolved bend component (cspdk's `ring_single`
        passes a `p=0` one) so the coupler is drawn in that cell's geometry.
    """
    return cf.coupler90(
        gap=gap,
        radius=radius,
        length_straight=length_straight,
        cross_section=cross_section,
        cross_section_bend=cross_section_bend,
        bend=bend,
        straight=straight,
        _bend_euler="_bend_euler",
    )


@gf.cell(symbol="coupler90")
def coupler90circular(
    gap: float = 0.2,
    radius: float = 10.0,
    length_straight: float = 0.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_bend: gf.cross_section.CrossSectionSpec | None = None,
) -> gf.Component:
    """`coupler90` with a circular bend.

    Args:
        gap: um.
        radius: um.
        length_straight: optional length of the straight waveguide.
        cross_section: cross_section spec.
        cross_section_bend: optional bend cross_section spec. `None` uses `cross_section`.

    ```text
            o3
             |
            /
           /
       o2_/
       o1___o4
    ```
    """
    return cf.coupler90circular(
        gap=gap,
        radius=radius,
        length_straight=length_straight,
        cross_section=cross_section,
        cross_section_bend=cross_section_bend,
        bend_circular="bend_circular",
        straight="straight",
    )
