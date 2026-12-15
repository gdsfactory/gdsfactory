import gdsfactory as gf
import gdsfactory.component_functions as cf
import gdsfactory.typings as gt


@gf.cell(symbol="mzi1x1")
def mzi(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float | None = 0.1,
    splitter: gt.ComponentSpecOrComponent = "mmi1x2",
    combiner: gt.ComponentSpecOrComponent = "",
    straight: gt.ComponentSpecOrComponent = "straight",
    with_splitter: bool = True,
    port_e1_splitter: str = "o2",
    port_e0_splitter: str = "o3",
    port_e1_combiner: str = "o2",
    port_e0_combiner: str = "o3",
    straight_x_top: gt.ComponentSpecOrComponent | None = None,
    straight_x_bot: gt.ComponentSpecOrComponent | None = None,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    cross_section_x_top: gf.cross_section.CrossSectionSpec | None = None,
    cross_section_x_bot: gf.cross_section.CrossSectionSpec | None = None,
    auto_rename_ports: bool = True,
    bend: gt.ComponentSpecOrComponent = "bend_euler",
    straight_y: gt.ComponentSpecOrComponent | None = None,
    port1: str = "o1",
    port2: str = "o2",
    nbends: int = 2,
    mirror_bot: bool = False,
    min_length: float = 10e-3,
    auto_detect_port_names: bool = False,
    add_optical_ports_arms: bool = False,
) -> gf.Component:
    r"""Mzi.

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        splitter: splitter function.
        combiner: combiner function.
        straight: straight function.
        with_splitter: if False removes splitter.
        port_e1_splitter: east top splitter port.
        port_e0_splitter: east bot splitter port.
        port_e1_combiner: east top combiner port.
        port_e0_combiner: east bot combiner port.
        straight_x_top: top straight for length_x.
        straight_x_bot: bottom straight for length_x.
        cross_section: for routing (sxtop/sxbot to combiner).
        cross_section_x_top: optional top cross_section (defaults to cross_section).
        cross_section_x_bot: optional bottom cross_section (defaults to cross_section).
        auto_rename_ports: if True, renames ports.
        bend: 90 degrees bend library.
        straight_y: straight for length_y and delta_length.
        port1: input port name.
        port2: output port name.
        nbends: from straight top/bot to combiner (at least 2).
        mirror_bot: if true, mirrors the bottom arm.
        min_length: minimum length for the straight.
        auto_detect_port_names: whether to auto detect ports names. Ignores port_e* arguments if True.
        add_optical_ports_arms: add all other optical ports in the arms with top\\_ and bot\\_ prefix.

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```

    Notes:
        A Mach-Zehnder interferometer: `splitter` and `combiner` (the splitter
        when empty) joined by two arms of 90-degree Euler bends and straights, the
        lower arm `delta_length` longer (upper when negative). The combiner's
        lower port is joined to that arm in the recorded circuit. `straight_x_top`/
        `straight_x_bot` (a straight when empty) are the long top/bottom straights,
        `length_x` below 0 uses their own length. gdsfactory takes the splitter,
        combiner, bend and straights as specs; here they are resolved by name
        through the demo's `get_component`.
    """
    return cf.mzi(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        splitter=splitter,
        combiner=combiner,
        straight=straight,
        with_splitter=with_splitter,
        port_e1_splitter=port_e1_splitter,
        port_e0_splitter=port_e0_splitter,
        port_e1_combiner=port_e1_combiner,
        port_e0_combiner=port_e0_combiner,
        straight_x_top=straight_x_top,
        straight_x_bot=straight_x_bot,
        cross_section=cross_section,
        cross_section_x_top=cross_section_x_top,
        cross_section_x_bot=cross_section_x_bot,
        auto_rename_ports=auto_rename_ports,
        bend=bend,
        straight_y=straight_y,
        port1=port1,
        port2=port2,
        nbends=nbends,
        mirror_bot=mirror_bot,
        min_length=min_length,
        auto_detect_port_names=auto_detect_port_names,
        add_optical_ports_arms=add_optical_ports_arms,
    )


@gf.cell(symbol="mzi1x1")
def mzi1x2(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 0.1,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `mzi` with the 1x2 MMI as both splitter and combiner.

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi1x2(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzi-pin")
def mzi_pin(
    delta_length: float = 0.0,
    length_y: float = 2.0,
    length_x: float = 100.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """An mzi whose top long straight is a `straight_pin` on the `pin` profile
    (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi_pin(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzm-contacted")
def mzm(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """An mzi whose top and bottom long straights are `straight_pin`s
    (gdsfactory's `mzm` alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzm(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzi1x2")
def mzi1x2_2x2(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 0.1,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `mzi` with an `mmi1x2` splitter and an `mmi2x2` combiner
    (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi1x2_2x2(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzi2x2")
def mzi2x2_2x2(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    splitter: gt.ComponentSpecOrComponent = "mmi2x2",
    combiner: gt.ComponentSpecOrComponent = "mmi2x2",
    with_splitter: bool = True,
) -> gf.Component:
    """A `mzi` with an `mmi2x2` splitter and combiner (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).
        splitter: splitter function.
        combiner: combiner function.
        with_splitter: if False removes splitter.

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```

    Notes:
        gdsfactory's alias is the generic `mzi` with these settings, so it still
        takes `splitter`/`combiner`/`with_splitter`: a caller (the `mzi_lattice`s)
        that has built its own MMI couplers passes them in and they override the
        preset.
    """
    return cf.mzi2x2_2x2(
        delta_length=delta_length,
        length_y=length_y,
        cross_section=cross_section,
        splitter=splitter,
        combiner=combiner,
        with_splitter=with_splitter,
        mzi="mzi",
    )


@gf.cell(symbol="mzi2x2")
def mzi_coupler(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    splitter: gt.ComponentSpecOrComponent = "coupler",
    combiner: gt.ComponentSpecOrComponent = "coupler",
    with_splitter: bool = True,
) -> gf.Component:
    """A `mzi` with a `coupler` as splitter and combiner (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).
        splitter: splitter function.
        combiner: combiner function.
        with_splitter: if False removes splitter.

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```

    Notes:
        Like `mzi2x2_2x2`, gdsfactory's alias is the generic `mzi` with these
        settings, so `splitter`/`combiner`/`with_splitter` are still accepted and
        override the preset.
    """
    return cf.mzi_coupler(
        delta_length=delta_length,
        length_y=length_y,
        cross_section=cross_section,
        splitter=splitter,
        combiner=combiner,
        with_splitter=with_splitter,
        mzi="mzi",
    )


@gf.cell(symbol="mzi1x2-heater")
def mzi1x2_2x2_heater(
    delta_length: float = 0.0,
    length_y: float = 2.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `mzi` with an `mmi1x2` splitter, an `mmi2x2` combiner and a
    `straight_heater_metal` top arm (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi1x2_2x2_heater(
        delta_length=delta_length,
        length_y=length_y,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzi2x2-heater")
def mzi2x2_2x2_phase_shifter(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `mzi` with `mmi2x2` splitter and combiner and a
    `straight_heater_metal` top arm (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi2x2_2x2_phase_shifter(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzi1x1-heater")
def mzi_phase_shifter(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """A `mzi` with a `straight_heater_metal` top arm (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi_phase_shifter(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )


@gf.cell(symbol="mzi1x1-heater")
def mzi_phase_shifter_top_heater_metal(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    radius: float = 10.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
) -> gf.Component:
    """`mzi_phase_shifter` (gdsfactory's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
        radius: accepted for gdsfactory compatibility; ignored.
        cross_section: for routing (sxtop/sxbot to combiner).

    ```text
                       b2______b3
                      |  sxtop  |
              straight_y        |
                      |         |
                      b1        b4
            splitter==|         |==combiner
                      b5        b8
                      |         |
              straight_y        |
                      |         |
        delta_length/2          |
                      |         |
                     b6__sxbot__b7
                          Lx
    ```
    """
    return cf.mzi_phase_shifter_top_heater_metal(
        delta_length=delta_length,
        length_y=length_y,
        length_x=length_x,
        cross_section=cross_section,
        mzi="mzi",
    )
