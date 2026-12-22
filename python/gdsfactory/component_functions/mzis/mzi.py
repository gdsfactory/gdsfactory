"""mzis.mzi: gdsfactory-compatible cells rebuilt with gdsfactory10."""

import functools
from collections.abc import Callable
from typing import TypedDict

import gdsfactory as gf
import gdsfactory.typings as gt
from gdsfactory._routes import _declared_radius
from gdsfactory.component_functions._geometry import add_numbered_ports
from gdsfactory.component_functions.xsections import pin as pin_profile

__all__ = [
    "mzi",
    "mzi1x2",
    "mzi1x2_2x2",
    "mzi1x2_2x2_heater",
    "mzi2x2_2x2",
    "mzi2x2_2x2_phase_shifter",
    "mzi_coupler",
    "mzi_phase_shifter",
    "mzi_phase_shifter_top_heater_metal",
    "mzi_pin",
    "mzm",
]


def _as_component(spec: gt.ComponentSpecOrComponent) -> gf.Component:
    """A built component as-is, or a factory name resolved through the store."""
    if isinstance(spec, gf.Component):
        return spec
    return gf.get_component(spec)


def _east_ports_top_first(spec: gt.ComponentSpecOrComponent) -> list[str]:
    """Names of the east-facing optical ports of `spec`, top (largest y) first.

    Port iteration follows construction order, which is not geometric, so the
    top and bottom arms are told apart by y.
    """
    ports = [
        p
        for p in _as_component(spec).ports
        if abs(p.orientation) < 1e-6 and p.port_type == "optical"
    ]
    return [p.name for p in sorted(ports, key=lambda p: -p.y)]


class _ArmOptions(TypedDict, total=False):
    length: float
    cross_section: gf.cross_section.CrossSectionSpec


_ARM_DEFAULTS = frozenset(("length", "cross_section"))


def _inspect_arm_keywords(factory: Callable[..., object]) -> frozenset[str]:
    import inspect

    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return _ARM_DEFAULTS
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return _ARM_DEFAULTS
    return frozenset(
        name
        for name in _ARM_DEFAULTS
        if name in params and params[name].kind != inspect.Parameter.POSITIONAL_ONLY
    )


@functools.lru_cache(maxsize=256)
def _cached_arm_keywords(factory: Callable[..., object]) -> frozenset[str]:
    return _inspect_arm_keywords(factory)


def _arm_keywords(spec: gt.ComponentSpecOrComponent) -> set[str]:
    """Which MZI defaults can be supplied to this horizontal arm?"""
    from gdsfactory._resolve import _resolve_pcell, _spec_name

    # Inspect the factory, but leave the spec's own settings and validation
    # to get_component. In particular, never retry a failing factory call.
    while isinstance(spec, dict):
        spec = _resolve_pcell(spec) if "definition" in spec else _spec_name(spec)
    if isinstance(spec, gf.Component):
        return set()
    factory = gf.get_cell(spec)
    try:
        return set(_cached_arm_keywords(factory))
    except TypeError:
        return set(_inspect_arm_keywords(factory))


def _horizontal_arm(
    spec: gt.ComponentSpecOrComponent,
    xs: gf.cross_section.CrossSectionSpec,
    length: float | None,
) -> gf.Component:
    accepted = _arm_keywords(spec)
    options: _ArmOptions = {}
    if "cross_section" in accepted:
        options["cross_section"] = xs
    if length is not None and "length" in accepted:
        options["length"] = length
    arm = gf.get_component(spec, **options)
    if length is not None and "length" not in accepted:
        span = abs(arm["o1"].x - arm["o2"].x)
        if abs(span - length) > arm.kcl.dbu:
            raise ValueError(
                f"fixed MZI arm spans {span} um, incompatible with length_x={length} um"
            )
    return arm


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
        length_x: horizontal span in um. None or a nonpositive value uses the top arm's span.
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
        `straight_x_bot` (a straight when empty) are the long top/bottom straights.
        Each horizontal arm receives only the length and cross-section
        keywords its factory accepts. A fixed-length arm must span the
        requested distance so both arms reach the combiner.
    """
    cross_section = gf.get_cross_section(cross_section)
    combiner = combiner or splitter
    if auto_detect_port_names:
        # gdsfactory's: read the splitter's and combiner's east optical ports,
        # top first by y (not by iteration order, which is construction order),
        # overriding the port_e* arguments.
        splitter_ports = _east_ports_top_first(splitter)
        combiner_ports = _east_ports_top_first(combiner)
        port_e1_splitter, port_e0_splitter = splitter_ports[0], splitter_ports[1]
        port_e1_combiner, port_e0_combiner = combiner_ports[0], combiner_ports[1]
    # gdsfactory's `None` means "the same as the arm's": its `straight_x_top`/
    # `_x_bot` fall back to `straight`, and `cross_section_x_top`/`_x_bot` to
    # `cross_section`. A captured generic profile here is what made the long
    # straights 0.5 um against a 0.45 um arm.
    #
    straight_x_top = straight_x_top or straight
    straight_x_bot = straight_x_bot or straight
    straight_y = straight_y or straight
    cross_section_x_top = cross_section_x_top or cross_section
    cross_section_x_bot = cross_section_x_bot or cross_section
    bend_component = gf.get_component(bend, cross_section=cross_section)
    c = gf.Component("mzi")
    splitter_component = _as_component(splitter)
    if combiner is splitter or (
        isinstance(combiner, (str, dict)) and combiner == splitter
    ):
        combiner_component = splitter_component
    else:
        combiner_component = _as_component(combiner)
    if with_splitter:
        cp1 = c << splitter_component
        cp1_ports = cp1.ports
    else:
        cp1_ports = splitter_component.ports
    cp2 = c << combiner_component
    b5 = (c << bend_component).connect("o1", cp1_ports[port_e0_splitter], mirror=True)
    gap_splitter = cp1_ports[port_e0_splitter].y - cp1_ports[port_e1_splitter].y
    gap_combiner = cp2[port_e0_combiner].y - cp2[port_e1_combiner].y
    combiner_offset = -(gap_splitter - gap_combiner) / 2
    short_arm = length_y
    if short_arm + combiner_offset < 0:
        raise ValueError("length_y is too small for the splitter/combiner port gaps")
    long_arm = abs(delta_length) / 2 + short_arm
    bot_arm, top_arm = (
        (long_arm, short_arm) if delta_length > 0 else (short_arm, long_arm)
    )

    straight_components: dict[float, gf.Component] = {}
    straight_y_components: dict[float, gf.Component] = {}

    def _straight(length: float) -> gf.Component:
        component = straight_components.get(length)
        if component is None:
            component = straight_components[length] = gf.get_component(
                straight, length=length, cross_section=cross_section
            )
        return component

    def _straight_y(length: float) -> gf.Component:
        component = straight_y_components.get(length)
        if component is None:
            component = straight_y_components[length] = gf.get_component(
                straight_y, length=length, cross_section=cross_section
            )
        return component

    syl = (c << _straight_y(bot_arm)).connect("o1", b5["o2"])
    b6 = (c << bend_component).connect("o1", syl["o2"])

    span = length_x if length_x is not None and length_x > 0 else None
    top_horizontal = _horizontal_arm(straight_x_top, cross_section_x_top, span)
    sxt = c << top_horizontal
    if span is None:
        span = abs(sxt["o1"].x - sxt["o2"].x)
    same_arm = (
        straight_x_bot is straight_x_top
        or (
            isinstance(straight_x_bot, (str, dict)) and straight_x_bot == straight_x_top
        )
    ) and (
        cross_section_x_bot is cross_section_x_top
        or (
            isinstance(cross_section_x_bot, (str, dict))
            and cross_section_x_bot == cross_section_x_top
        )
    )
    if same_arm:
        settings = getattr(top_horizontal, "settings", None)
        if (length_x is not None and length_x > 0) or (
            "length" not in _arm_keywords(straight_x_bot)
            or (settings is not None and settings.get("length", None) == span)
        ):
            bottom_arm = top_horizontal
        else:
            bottom_arm = _horizontal_arm(straight_x_bot, cross_section_x_bot, span)
    else:
        bottom_arm = _horizontal_arm(straight_x_bot, cross_section_x_bot, span)
    sxb = c << bottom_arm
    sxb.connect("o1", b6["o2"], mirror=mirror_bot)
    b1 = (c << bend_component).connect("o1", cp1_ports[port_e1_splitter])
    sytl = (c << _straight_y(top_arm)).connect("o1", b1["o2"])
    b2 = (c << bend_component).connect("o2", sytl["o2"])
    sxt.connect("o1", b2["o1"])
    cp2.mirror_x()
    # gdsfactory spaces the combiner off the bend's own radius (its
    # `bend.info["radius"]`); gdsfactory10's bends do not record it in `info`, so read
    # the radius the resolved bend factory was built with.
    # The radius the bend reports, as gdsfactory 9 reads it; a bend called with
    # `radius=None` (the profile's radius) has no radius argument to read.
    radius = _declared_radius(bend_component)
    if radius is None:
        raise ValueError(
            "the bend neither reports the radius it drew in `info['radius']` nor "
            "takes one, and `mzi` spaces the combiner off it"
        )
    cp2.xmin = sxt["o2"].x + radius * nbends + 2 * min_length
    b3 = (c << bend_component).connect("o2", sxt["o2"])
    sytr = (c << _straight_y(top_arm + combiner_offset)).connect("o2", b3["o1"])
    b4 = (c << bend_component).connect("o1", sytr["o1"])
    b7 = (c << bend_component).connect("o1", sxb["o2"])
    sybr = (c << _straight(bot_arm + combiner_offset)).connect("o1", b7["o2"])
    # The combiner is placed by its top port. The bottom bend already meets
    # `port_e0_combiner`; record that joint, or the stored circuit leaves the
    # combiner's lower port open. gdsfactory never moves that bend: when the
    # port names given do not describe two ports that meet (the default
    # `port_e*` names on a 2x2 splitter, say) the bend stays at the end of its
    # arm and the joint is left open, so connect only when they meet.
    bottom = (c << bend_component).connect("o2", sybr["o2"])
    cp2.connect(port_e1_combiner, b4["o2"])
    meet = cp2[port_e0_combiner]
    gap_x = abs(bottom["o1"].x - meet.x)
    gap_y = abs(bottom["o1"].y - meet.y)
    if gap_x <= 2e-3 and gap_y <= 2e-3:
        bottom.connect("o1", meet)
    if not auto_rename_ports:
        # gdsfactory's pre-rename names: the splitter's inputs as `in_`, the
        # combiner's outputs as `ou_`, and the heater straights' electricals as
        # `top_`/`bot_`.
        for port in cp1_ports:
            if abs(port.orientation - 180.0) < 1e-6:
                c.add_port(f"in_{port.name}", port=port)
        for port in cp2.ports:
            if abs(port.orientation) < 1e-6:
                c.add_port(f"ou_{port.name}", port=port)
        for port in sxt.ports:
            if port.name.startswith(("l_", "r_")):
                c.add_port(f"top_{port.name}", port=port)
        for port in sxb.ports:
            if port.name.startswith(("l_", "r_")):
                c.add_port(f"bot_{port.name}", port=port)
        if add_optical_ports_arms:
            for port in sxt.ports:
                if port.port_type == "optical":
                    c.add_port(f"top_{port.name}", port=port)
            for port in sxb.ports:
                if port.port_type == "optical":
                    c.add_port(f"bot_{port.name}", port=port)
        return c
    # Optical ports, clockwise from the west: the splitter's inputs, then the
    # combiner's outputs (gdsfactory's `auto_rename_ports`). Without a placed
    # splitter, the free arm ports are the inputs.
    east = [p for p in cp2.ports if abs(p.orientation) < 1e-6]
    if with_splitter:
        west = [p for p in cp1_ports if abs(p.orientation - 180.0) < 1e-6]
        add_numbered_ports(c, west + east)
    else:
        c.add_port(port1, port=b1["o1"])
        c.add_port(port2, port=b5["o1"])
        add_numbered_ports(c, east, start=3)
    # Electrical ports of the top/bottom straights (a heater), clockwise too,
    # named `e1`... as gdsfactory's `auto_rename_ports` does.
    electrical = [
        port
        for port in list(sxt.ports) + list(sxb.ports)
        if port.name.startswith(("l_", "r_", "top_", "bot_"))
    ]
    add_numbered_ports(c, electrical, prefix="e")
    if add_optical_ports_arms:
        for port in sxt.ports:
            if port.port_type == "optical":
                c.add_port(f"top_{port.name}", port=port)
        for port in sxb.ports:
            if port.port_type == "optical":
                c.add_port(f"bot_{port.name}", port=port)
        # gdsfactory adds these before its final `auto_rename_ports`, so the arm
        # opticals are renumbered with the splitter/combiner ones (`o1`..).
        from gdsfactory.component_functions._geometry import auto_rename_ports

        optical_names = [port.name for port in c.ports if port.port_type == "optical"]
        electrical_names = [
            port.name for port in c.ports if port.port_type == "electrical"
        ]
        auto_rename_ports(c, optical_names, electrical_names)
    return c


def mzi1x2(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with the 1x2 MMI as both splitter and combiner.

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi1x2")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                cross_section=cross_section,
            )
        ).ports
    )
    return c


def mzi_pin(
    delta_length: float = 0.0,
    length_y: float = 2.0,
    length_x: float = 100.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """An mzi whose top long straight is a `straight_pin` on the `pin` profile
    (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi_pin")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                straight_x_top="straight_pin",
                cross_section_x_top=pin_profile(),
                cross_section=cross_section,
            )
        ).ports
    )
    for pin_name, port in (
        ("top_bot_e1", "e1"),
        ("top_bot_e2", "e4"),
        ("top_bot_e3", "e6"),
        ("top_bot_e4", "e7"),
        ("top_top_e1", "e2"),
        ("top_top_e2", "e3"),
        ("top_top_e3", "e5"),
        ("top_top_e4", "e8"),
    ):
        c.add_pin(pin_name, [port])
    return c


def mzm(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """An mzi whose top and bottom long straights are `straight_pin`s
    (gdsfactory9's `mzm` alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzm")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                straight_x_top="straight_pin",
                straight_x_bot="straight_pin",
                cross_section=cross_section,
            )
        ).ports
    )
    for pin_name, port in (
        ("top_bot_e1", "e3"),
        ("top_bot_e2", "e6"),
        ("top_bot_e3", "e10"),
        ("top_bot_e4", "e15"),
        ("top_top_e1", "e4"),
        ("top_top_e2", "e5"),
        ("top_top_e3", "e9"),
        ("top_top_e4", "e16"),
        ("bot_bot_e1", "e1"),
        ("bot_bot_e2", "e8"),
        ("bot_bot_e3", "e12"),
        ("bot_bot_e4", "e13"),
        ("bot_top_e1", "e2"),
        ("bot_top_e2", "e7"),
        ("bot_top_e3", "e11"),
        ("bot_top_e4", "e14"),
    ):
        c.add_pin(pin_name, [port])
    return c


def mzi1x2_2x2(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 0.1,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with an `mmi1x2` splitter and an `mmi2x2` combiner
    (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi1x2_2x2")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                combiner="mmi2x2",
                port_e1_combiner="o3",
                port_e0_combiner="o4",
                cross_section=cross_section,
            )
        ).ports
    )
    return c


def mzi2x2_2x2(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    splitter: gt.ComponentSpecOrComponent = "mmi2x2",
    combiner: gt.ComponentSpecOrComponent = "mmi2x2",
    with_splitter: bool = True,
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with an `mmi2x2` splitter and combiner (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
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
        gdsfactory9's alias is the generic `mzi` with these settings, so it still
        takes `splitter`/`combiner`/`with_splitter`: a caller (the `mzi_lattice`s)
        that has built its own MMI couplers passes them in and they override the
        preset.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi2x2_2x2")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=-1.0,
                splitter=splitter,
                combiner=combiner,
                with_splitter=with_splitter,
                port_e1_splitter="o3",
                port_e0_splitter="o4",
                port_e1_combiner="o3",
                port_e0_combiner="o4",
                cross_section=cross_section,
            )
        ).ports
    )
    return c


def mzi_coupler(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    splitter: gt.ComponentSpecOrComponent = "coupler",
    combiner: gt.ComponentSpecOrComponent = "coupler",
    with_splitter: bool = True,
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with a `coupler` as splitter and combiner (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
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
        Like `mzi2x2_2x2`, gdsfactory9's alias is the generic `mzi` with these
        settings, so `splitter`/`combiner`/`with_splitter` are still accepted and
        override the preset.
    """
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi_coupler")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=-1.0,
                splitter=splitter,
                combiner=combiner,
                with_splitter=with_splitter,
                port_e1_splitter="o3",
                port_e0_splitter="o4",
                port_e1_combiner="o3",
                port_e0_combiner="o4",
                cross_section=cross_section,
            )
        ).ports
    )
    return c


def mzi1x2_2x2_heater(
    delta_length: float = 0.0,
    length_y: float = 2.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with an `mmi1x2` splitter, an `mmi2x2` combiner and a
    `straight_heater_metal` top arm (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi1x2_2x2_heater")
    ref = c << gf.get_cell(mzi)(
        delta_length=delta_length,
        length_y=length_y,
        length_x=-1.0,
        combiner="mmi2x2",
        port_e1_combiner="o3",
        port_e0_combiner="o4",
        straight_x_top="straight_heater_metal",
        cross_section=cross_section,
    )
    # gdsfactory's `mzi` adds its ports in a fixed order and renames them in
    # place, so its port list reads o1, o3, o2, e1, e3, e6, e8, e2, e4, e5, e7.
    # A container that names ports by iteration (`splitter_tree`) sees that
    # order, so keep it here.
    for name in ("o1", "o3", "o2", "e1", "e3", "e6", "e8", "e2", "e4", "e5", "e7"):
        c.add_port(name, port=ref[name])
    for pin, port in (
        ("top_l_e1", "e1"),
        ("top_l_e2", "e3"),
        ("top_l_e3", "e6"),
        ("top_l_e4", "e8"),
        ("top_r_e1", "e2"),
        ("top_r_e2", "e4"),
        ("top_r_e3", "e5"),
        ("top_r_e4", "e7"),
    ):
        c.add_pin(pin, [port])
    return c


def mzi2x2_2x2_phase_shifter(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with `mmi2x2` splitter and combiner and a
    `straight_heater_metal` top arm (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi2x2_2x2_phase_shifter")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                splitter="mmi2x2",
                combiner="mmi2x2",
                port_e1_splitter="o3",
                port_e0_splitter="o4",
                port_e1_combiner="o3",
                port_e0_combiner="o4",
                straight_x_top="straight_heater_metal",
                cross_section=cross_section,
            )
        ).ports
    )
    for pin, port in (
        ("top_l_e1", "e1"),
        ("top_l_e2", "e3"),
        ("top_l_e3", "e6"),
        ("top_l_e4", "e8"),
        ("top_r_e1", "e2"),
        ("top_r_e2", "e4"),
        ("top_r_e3", "e5"),
        ("top_r_e4", "e7"),
    ):
        c.add_pin(pin, [port])
    return c


def mzi_phase_shifter(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """A `mzi` with a `straight_heater_metal` top arm (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi_phase_shifter")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                straight_x_top="straight_heater_metal",
                cross_section=cross_section,
            )
        ).ports
    )
    for pin, port in (
        ("top_l_e1", "e1"),
        ("top_l_e2", "e3"),
        ("top_l_e3", "e6"),
        ("top_l_e4", "e8"),
        ("top_r_e1", "e2"),
        ("top_r_e2", "e4"),
        ("top_r_e3", "e5"),
        ("top_r_e4", "e7"),
    ):
        c.add_pin(pin, [port])
    return c


def mzi_phase_shifter_top_heater_metal(
    delta_length: float = 10.0,
    length_y: float = 2.0,
    length_x: float = 200.0,
    cross_section: gf.cross_section.CrossSectionSpec = "strip",
    *,
    mzi: gt.ComponentSpecOrComponent,
) -> gf.Component:
    """`mzi_phase_shifter` (gdsfactory9's alias).

    Args:
        delta_length: bottom arm vertical extra length.
        length_y: vertical length for both and top arms.
        length_x: horizontal length. None uses to the straight_x_bot/top defaults.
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
    cross_section = gf.get_cross_section(cross_section)
    c = gf.Component("mzi_phase_shifter_top_heater_metal")
    c.add_ports(
        (
            c
            << gf.get_cell(mzi)(
                delta_length=delta_length,
                length_y=length_y,
                length_x=length_x,
                straight_x_top="straight_heater_metal",
                cross_section=cross_section,
            )
        ).ports
    )
    for pin, port in (
        ("top_l_e1", "e1"),
        ("top_l_e2", "e3"),
        ("top_l_e3", "e6"),
        ("top_l_e4", "e8"),
        ("top_r_e1", "e2"),
        ("top_r_e2", "e4"),
        ("top_r_e3", "e5"),
        ("top_r_e4", "e7"),
    ):
        c.add_pin(pin, [port])
    return c
