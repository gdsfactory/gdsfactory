"""gdsfactory10's mirror of gdsfactory9's ``port.py``."""

from __future__ import annotations

import csv
import warnings
from collections.abc import Callable, Iterable
from functools import partial
from typing import TYPE_CHECKING, Annotated, TypedDict

import numpy as np

from gdsfactory import _gdsf
from gdsfactory._gdsf import Port
from gdsfactory._migration import MirrorAdded, MirrorTypeDivergence, mirrors

if TYPE_CHECKING:
    from collections.abc import Sequence

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.component import Instance
    from gdsfactory.typings import (
        AngleInDegrees,
        ComponentFactory,
        CrossSectionSpec,
        LayerSpec,
        LayerSpecs,
        PathType,
        PortDict,
        Ports,
        SelectPorts,
        TPort,
    )


__all__ = [
    "Port",
    "PortKwargs",
    "PortNotOnGridError",
    "PortOrientationError",
    "PortTypeError",
    "auto_rename_ports",
    "auto_rename_ports_counter_clockwise",
    "auto_rename_ports_electrical",
    "auto_rename_ports_layer_orientation",
    "auto_rename_ports_orientation",
    "core_port",
    "csv2port",
    "deco_rename_ports",
    "flipped",
    "get_port_definitions",
    "get_ports_facing",
    "get_ports_list",
    "map_ports_layer_to_orientation",
    "map_ports_to_orientation_ccw",
    "map_ports_to_orientation_cw",
    "move_copy",
    "port_array",
    "pprint_ports",
    "read_port_markers",
    "rename_ports_by_orientation",
    "select_ports",
    "select_ports_electrical",
    "select_ports_list",
    "select_ports_optical",
    "select_ports_placement",
    "sort_ports_clockwise",
    "sort_ports_counter_clockwise",
    "to_dict",
    "valid_error_types",
]


class PortKwargs(TypedDict, total=False):
    """Kwargs accepted when adding a port (gdsfactory9's ``PortKwargs``)."""

    layer: int
    port_type: str
    cross_section: gt.CrossSectionSpec
    info: dict


class PortNotOnGridError(ValueError):
    """Raised when a port is off the grid (gdsfactory9's)."""


class PortOrientationError(ValueError):
    """Raised for a bad port orientation (gdsfactory9's)."""


class PortTypeError(ValueError):
    """Raised for a bad port type (gdsfactory9's)."""


@mirrors(
    "gdsfactory.port.select_ports",
    type_divergence={
        "ports": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
)
def select_ports(
    ports: Annotated[
        Ports | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    prefix: str | None = None,
    suffix: str | None = None,
    orientation: AngleInDegrees | None = None,
    width: float | None = None,
    names: Sequence[str] | None = None,
    clockwise: bool = True,
    sort_ports: bool = False,
    layer: LayerSpec | None = None,
    layers_excluded: Sequence[tuple[int, int]] | None = None,
    port_type: str | None = None,
) -> list[Port]:
    """Select ports by name, orientation, width or layer, as `gf.port.select_ports`.

    Returns a list. `port_type` matches a port's `port_type`: its legacy type,
    else its domain.

    Args:
        ports: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] port list.
        prefix: select ports with port name prefix.
        suffix: select ports with port name suffix.
        orientation: select ports with orientation in degrees.
        width: select ports with port width.
        names: select ports with port names.
        clockwise: if True, sort ports clockwise, False: counter-clockwise.
        sort_ports: if True, sort ports.
        layer: select ports with port GDS layer.
        layers_excluded: List of layers to exclude.
        port_type: select ports with port type (optical, electrical, vertical_te).

    Returns:
        List containing the selected ports.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import select_ports

        [p.name for p in select_ports(gf.components.mmi1x2().ports, orientation=0)]
        ```
    """
    selected = list(ports)
    if prefix:
        selected = [
            port for port in selected if port.name and port.name.startswith(prefix)
        ]
    if suffix:
        selected = [
            port for port in selected if port.name and port.name.endswith(suffix)
        ]
    if orientation is not None:
        selected = [
            port for port in selected if np.isclose(port.orientation, orientation)
        ]
    if width:
        selected = [port for port in selected if port.width == width]
    if names:
        selected = [port for port in selected if port.name in names]
    if port_type is not None:
        selected = [port for port in selected if port.port_type == port_type]
    if layer is not None:
        import warnings

        from gdsfactory import get_layer
        from gdsfactory._migration import GdsfDeprecationWarning

        warnings.warn(
            "select_ports(layer=...) is deprecated in gdsfactory10; filter by port_type or cross-section instead",
            GdsfDeprecationWarning,
            stacklevel=2,
        )
        wanted = tuple(get_layer(layer))
        selected = [
            port
            for port in selected
            if port.layer is not None and tuple(port.layer) == wanted
        ]
    if layers_excluded:
        import warnings

        from gdsfactory import get_layer
        from gdsfactory._migration import GdsfDeprecationWarning

        warnings.warn(
            "select_ports(layers_excluded=...) is deprecated in gdsfactory10; filter by port_type or cross-section instead",
            GdsfDeprecationWarning,
            stacklevel=2,
        )
        excluded = {tuple(get_layer(item)) for item in layers_excluded}
        selected = [
            port
            for port in selected
            if port.layer is None or tuple(port.layer) not in excluded
        ]
    if sort_ports:
        selected = (
            sort_ports_clockwise(selected)
            if clockwise
            else sort_ports_counter_clockwise(selected)
        )
    return selected


def _select_by_cross_section(
    ports: _gdsf.Ports | list[_gdsf.Port],
    cross_section: gt.CrossSectionSpec | None = None,
    **kwargs: object,
) -> list[gf.Port]:
    """`select_ports` then filter by cross-section name, if given.

    The `select_ports_optical`/`_electrical`/`_placement` partials select by
    `port_type`, as gdsfactory9's; a `cross_section` name narrows them further.
    """
    selected = select_ports(ports, **kwargs)
    if cross_section is not None:
        names = (
            {cross_section} if isinstance(cross_section, str) else set(cross_section)
        )
        selected = [port for port in selected if port.cross_section_name in names]
    return selected


select_ports_optical = partial(_select_by_cross_section, port_type="optical")
"""The optical ports, as gdsfactory's `partial(select_ports, port_type="optical")`.

A port's type is its legacy type, else its cross-section's domain, so an electrical or `unspecified` port is never selected; a
`cross_section` name narrows the selection further."""

select_ports_electrical = partial(_select_by_cross_section, port_type="electrical")
"""The electrical ports, as gdsfactory's `partial(select_ports, port_type="electrical")`.

A port's type is its cross-section's domain, so an optical
port is never selected; a `cross_section` name narrows the selection further."""

select_ports_placement = partial(_select_by_cross_section, port_type="placement")
"""The placement ports, as gdsfactory's `partial(select_ports, port_type="placement")`."""


def _renamed_copy(
    component: _gdsf.Component, renames: dict[str, str]
) -> _gdsf.Component:
    """A copy of `component` with ports renamed by `{original: new}`.

    gdsfactory10 ports are read-only views, so a renamer returns a
    container with new ports instead of mutating in place. Every port is kept,
    in the component's order, as gdsfactory9's in-place rename leaves them; a
    port `renames` does not name keeps its name.
    """
    from gdsfactory._gdsf import Component

    c = Component()
    reference = c << component
    for port in reference.ports:
        c.add_port(renames.get(port.name, port.name), port=port)
    c.copy_child_info(component)
    return c


class _RenamedPort:
    """A port view whose `name` a gdsfactory9 `_rename_ports_*` function can set.

    gdsfactory9's renamers set `p.name` on each port they are handed; a gdsfactory10
    port is read-only, so they are handed this stand-in, which
    reads everything else from the port and records the new name.
    """

    __slots__ = ("port", "name", "name_original")

    def __init__(self, port: _gdsf.Port) -> None:
        self.port = port
        self.name = port.name
        self.name_original = port.name

    @property
    def x(self) -> float:
        return self.port.x

    @property
    def y(self) -> float:
        return self.port.y

    @property
    def orientation(self) -> float:
        return self.port.orientation

    def __getattr__(self, attribute: str) -> object:
        return getattr(self.port, attribute)


def _direction_ports(ports: list[_gdsf.Port]) -> dict[str, list[_RenamedPort]]:
    """`{"E"|"N"|"W"|"S": [_RenamedPort, ...]}`, as gdsfactory9's renamers bucket them."""
    return _orientation_buckets([_RenamedPort(port) for port in ports])


def _rename_mapping(
    ports: list[_gdsf.Port], function: Callable[..., None], **kwargs: object
) -> dict[str, str]:
    """`{original: new}` from `function(direction_ports, **kwargs)`, as
    gdsfactory9's renamers name the ports, without mutating a port."""
    direction_ports = _direction_ports(ports)
    renamed = [port for group in direction_ports.values() for port in group]
    function(direction_ports, **kwargs)
    return {port.name_original: port.name for port in renamed}


def _rename_ports_facing_side(
    direction_ports: dict[str, list[_RenamedPort]], prefix: str = ""
) -> None:
    """Renames ports clockwise (gdsfactory9's)."""
    for direction, list_ports in list(direction_ports.items()):
        if direction in ["E", "W"]:
            # first sort along x then y
            list_ports.sort(key=lambda p: p.x)
            list_ports.sort(key=lambda p: p.y)

        if direction in ["S", "N"]:
            # first sort along y then x
            list_ports.sort(key=lambda p: p.y)
            list_ports.sort(key=lambda p: p.x)

        for i, p in enumerate(list_ports):
            p.name = prefix + direction + str(i)


def _rename_ports_facing_side_ccw(
    direction_ports: dict[str, list[_RenamedPort]], prefix: str = ""
) -> None:
    """Renames ports counter-clockwise (gdsfactory9's)."""
    for direction, list_ports in list(direction_ports.items()):
        if direction in ["E", "W"]:
            # first sort along x then y
            list_ports.sort(key=lambda p: -p.x)
            list_ports.sort(key=lambda p: -p.y)

        if direction in ["S", "N"]:
            # first sort along y then x
            list_ports.sort(key=lambda p: -p.y)
            list_ports.sort(key=lambda p: -p.x)

        for i, p in enumerate(list_ports):
            p.name = prefix + direction + str(i)


def _rename_ports_counter_clockwise(
    direction_ports: dict[str, list[_RenamedPort]], prefix: str = ""
) -> None:
    """Renames ports counter-clockwise from the bottom right (gdsfactory9's)."""
    east_ports = direction_ports["E"]
    east_ports.sort(key=lambda p: +p.y)  # sort south to north

    north_ports = direction_ports["N"]
    north_ports.sort(key=lambda p: -p.x)  # sort east to west

    west_ports = direction_ports["W"]
    west_ports.sort(key=lambda p: -p.y)  # sort north to south

    south_ports = direction_ports["S"]
    south_ports.sort(key=lambda p: +p.x)  # sort west to east

    ports = east_ports + north_ports + west_ports + south_ports

    for i, p in enumerate(ports):
        p.name = f"{prefix}{i + 1}" if prefix else f"{i + 1}"


def _rename_ports_clockwise(
    direction_ports: dict[str, list[_RenamedPort]], prefix: str = ""
) -> None:
    """Renames ports clockwise from the bottom left corner (gdsfactory9's)."""
    east_ports = direction_ports["E"]
    east_ports.sort(key=lambda p: -p.y)  # sort north to south

    north_ports = direction_ports["N"]
    north_ports.sort(key=lambda p: +p.x)  # sort west to east

    west_ports = direction_ports["W"]
    west_ports.sort(key=lambda p: +p.y)  # sort south to north

    south_ports = direction_ports["S"]
    south_ports.sort(key=lambda p: -p.x)  # sort east to west

    ports = west_ports + north_ports + east_ports + south_ports

    for i, p in enumerate(ports):
        p.name = f"{prefix}{i + 1}" if prefix else f"{i + 1}"


def _rename_ports_clockwise_top_right(
    direction_ports: dict[str, list[_RenamedPort]], prefix: str = ""
) -> None:
    """Renames ports clockwise from the top right corner (gdsfactory9's)."""
    east_ports = direction_ports["E"]
    east_ports.sort(key=lambda p: -p.y)  # sort north to south

    north_ports = direction_ports["N"]
    north_ports.sort(key=lambda p: +p.x)  # sort west to east

    west_ports = direction_ports["W"]
    west_ports.sort(key=lambda p: +p.y)  # sort south to north

    south_ports = direction_ports["S"]
    south_ports.sort(key=lambda p: -p.x)  # sort east to west

    ports = east_ports + south_ports + west_ports + north_ports

    for i, p in enumerate(ports):
        p.name = f"{prefix}{i + 1}" if prefix else f"{i + 1}"


def _layer_tuple(layer: gt.LayerSpec) -> tuple[int, int]:
    from gdsfactory import get_layer

    return tuple(get_layer(layer))


def _filters(**kwargs: object) -> dict[str, object]:
    """The `select_ports` criteria actually given (gdsfactory9 forwards only
    what its caller passed, so a custom selector never sees the rest)."""
    return {name: value for name, value in kwargs.items() if value is not None}


def _selected_renames(
    component: _gdsf.Component,
    select_ports: Callable[..., Sequence[gf.Port]] | None,
    function: Callable[..., None],
    prefix: str,
    layers_excluded: Sequence[gt.LayerSpec] | None = None,
    **kwargs: object,
) -> dict[str, str]:
    """`{original: new}` for `rename_ports_by_orientation`'s selection."""
    selector = globals()["select_ports"] if select_ports is None else select_ports
    ports = list(selector(component.ports, **_filters(**kwargs)))
    if layers_excluded:
        excluded = {_layer_tuple(layer) for layer in layers_excluded}
        ports = [
            port
            for port in ports
            if port.layer is None or tuple(port.layer) not in excluded
        ]
    return _rename_mapping(ports, function, prefix=prefix)


@mirrors(
    "gdsfactory.port.rename_ports_by_orientation",
    adds=("layer", "names", "orientation", "port_type", "suffix", "width"),
)
def rename_ports_by_orientation(
    component: Component,
    layers_excluded: LayerSpecs | None = None,
    select_ports: SelectPorts | None = None,
    function: Callable[..., None] = _rename_ports_facing_side,
    prefix: str = "o",
    layer: Annotated[LayerSpec | None, MirrorAdded] = None,
    suffix: Annotated[str | None, MirrorAdded] = None,
    orientation: Annotated[AngleInDegrees | None, MirrorAdded] = None,
    width: Annotated[float | None, MirrorAdded] = None,
    port_type: Annotated[str | None, MirrorAdded] = None,
    names: Annotated[Sequence[str] | None, MirrorAdded] = None,
) -> Component:
    """A copy of `component` with ports named by orientation (E/N/W/S), as gdsfactory9's.

    `select_ports(component.ports, **criteria)` picks the ports (gdsfactory9's
    `select_ports` when `None`), a port on a `layers_excluded` layer is left
    out, and `function` names the rest from their orientation, as gdsfactory9's
    `_rename_ports_*` functions do. The criteria gdsfactory9 takes as
    `**kwargs` (`layer`, `suffix`, `orientation`, `width`, `port_type`,
    `names`) are named here and handed on only when given.

    Re-modeled: a renamer returns a copy holding every port in
    the original order, the unselected ones under their old names.

    Args:
        component: to rename ports.
        layers_excluded: to exclude.
        select_ports: function to select_ports.
        function: to rename ports.
        prefix: to add on each port name.
        layer: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        suffix: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        orientation: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        width: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        port_type: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        names: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import rename_ports_by_orientation

        c = rename_ports_by_orientation(gf.components.straight_heater_metal())
        [p.name for p in c.ports]
        ```
    """
    renames = _selected_renames(
        component,
        select_ports,
        function,
        prefix,
        layers_excluded,
        layer=layer,
        suffix=suffix,
        orientation=orientation,
        width=width,
        port_type=port_type,
        names=names,
    )
    return _renamed_copy(component, renames)


def _select_ports_optical_or_unspecified(
    ports: list[_gdsf.Port], **kwargs: object
) -> list[gf.Port]:
    """`select_ports_optical`, counting an `unspecified` port as optical."""
    return [
        port
        for port in select_ports(ports, **kwargs)
        if port.port_type in ("optical", "unspecified")
    ]


@mirrors(
    "gdsfactory.port.auto_rename_ports",
    adds=("layer", "names", "orientation", "suffix", "width"),
)
def auto_rename_ports(
    component: Component,
    function: Callable[..., None] = _rename_ports_clockwise,
    select_ports_optical: Callable[..., list[Port]]
    | None = _select_ports_optical_or_unspecified,
    select_ports_electrical: Callable[..., list[Port]] | None = select_ports_electrical,
    select_ports_placement: Callable[..., list[Port]] | None = select_ports_placement,
    prefix: str = "",
    prefix_optical: str = "o",
    prefix_electrical: str = "e",
    prefix_placement: str = "p",
    port_type: str | None = None,
    layers_excluded: LayerSpecs | None = None,
    layer: Annotated[LayerSpec | None, MirrorAdded] = None,
    suffix: Annotated[str | None, MirrorAdded] = None,
    orientation: Annotated[AngleInDegrees | None, MirrorAdded] = None,
    width: Annotated[float | None, MirrorAdded] = None,
    names: Annotated[Sequence[str] | None, MirrorAdded] = None,
) -> Component:
    """A copy of `component` with ports renumbered, as gdsfactory9's.

    As gdsfactory9: each of `select_ports_optical`, `select_ports_electrical`
    and `select_ports_placement` picks a group (`None` skips it), and
    `rename_ports_by_orientation` names each group with `function` and its
    prefix (`o1`…, `e1`…, `p1`…); a port no group picks keeps its name. With
    `port_type` set, only that type is renamed, with `prefix`.
    `layers_excluded` and the `select_ports` criteria (`layer`, `suffix`,
    `orientation`, `width`, `names`) are handed on, as gdsfactory9's `**kwargs`.

    Unlike gdsfactory9, the default optical selector also picks an
    `unspecified` port: gdsfactory10 does not default a port to `"optical"` (its
    cross-section's domain decides), and this keeps the
    behaviour the function had before it separated the types. Passing
    `select_ports_optical=gf.port.select_ports_optical` selects optical
    ports only.

    Re-modeled: a renamer returns a copy, ports in the
    original order.

    Args:
        component: to auto_rename_ports.
        function: to rename ports.
        select_ports_optical: to select optical ports.
        select_ports_electrical: to select electrical ports.
        select_ports_placement: to select placement ports.
        prefix: prefix of the renamed ports when `port_type` is set.
        prefix_optical: prefix of optical ports.
        prefix_electrical: prefix of electrical ports.
        prefix_placement: prefix of electrical ports.
        port_type: select ports with port type (optical, electrical, vertical_te).
        layers_excluded: passed to `rename_ports_by_orientation`, as gdsfactory9's `**kwargs`.
        layer: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        suffix: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        orientation: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        width: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.
        names: [adds] passed to `select_ports`, as gdsfactory9's `**kwargs`.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import auto_rename_ports

        c = auto_rename_ports(gf.components.straight_heater_metal())
        [p.name for p in c.ports]
        ```
    """
    criteria: dict[str, object] = dict(
        layer=layer,
        suffix=suffix,
        orientation=orientation,
        width=width,
        names=names,
    )
    if port_type is None:
        groups = [
            (selector, group_prefix)
            for selector, group_prefix in (
                (select_ports_optical, prefix_optical),
                (select_ports_electrical, prefix_electrical),
                (select_ports_placement, prefix_placement),
            )
            if selector
        ]
    else:
        groups = [(select_ports, prefix)]
        criteria["port_type"] = port_type
    renames: dict[str, str] = {}
    for selector, group_prefix in groups:
        renames.update(
            _selected_renames(
                component, selector, function, group_prefix, layers_excluded, **criteria
            )
        )
    return _renamed_copy(component, renames)


auto_rename_ports_counter_clockwise = partial(
    auto_rename_ports, function=_rename_ports_counter_clockwise
)
"""`auto_rename_ports` counter-clockwise, as gdsfactory's."""

auto_rename_ports_electrical = partial(auto_rename_ports, select_ports_optical=None)
"""`auto_rename_ports` for electrical ports, as gdsfactory's."""

auto_rename_ports_orientation = partial(
    auto_rename_ports, function=_rename_ports_facing_side
)
"""`auto_rename_ports` by orientation, as gdsfactory's."""


def _layer_prefix(layer: gt.LayerSpec, port: _gdsf.Port) -> str:
    if layer is None:
        return f"{port.cross_section_name}_"
    return f"{layer[0]}_{layer[1]}_"


def _renames_by_layer(
    ports: list[_gdsf.Port], function: Callable[..., None]
) -> dict[str, str]:
    """`{original: new}` named per layer, `function` prefixing `<layer>_<datatype>_`."""
    by_layer: dict = {}
    for port in ports:
        layer = tuple(port.layer) if port.layer is not None else None
        by_layer.setdefault(layer, []).append(port)
    renames = {}
    for layer, group in by_layer.items():
        renames.update(
            _rename_mapping(group, function, prefix=_layer_prefix(layer, group[0]))
        )
    return renames


@mirrors("gdsfactory.port.auto_rename_ports_layer_orientation")
def auto_rename_ports_layer_orientation(
    component: Component,
    function: Callable[..., None] = _rename_ports_facing_side,
) -> Component:
    """A copy of `component` with ports named by layer and orientation (`1_0_W0`).

    `function` names each layer's ports from their orientation, as
    gdsfactory9's, prefixed `<layer>_<datatype>_`.

    Re-modeled: a renamer returns a copy where gdsfactory9
    returns `None`. Unlike gdsfactory 9.51, each layer is numbered on its own:
    9.51 keeps one set of direction buckets across layers, so a later layer's
    prefix renames the earlier layers' ports too.

    Args:
        component: Component to operate on.
        function: to rename ports.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import auto_rename_ports_layer_orientation

        c = auto_rename_ports_layer_orientation(gf.components.straight_heater_metal())
        [p.name for p in c.ports]
        ```
    """
    return _renamed_copy(component, _renames_by_layer(list(component.ports), function))


@mirrors("gdsfactory.port.core_port")
def core_port(port: Port) -> Port:
    """A port on the core alone, as gdsfactory9's.

    Re-modeled: a gdsfactory10 port is a read-only view and carries
    no separate cladding, so the port itself is the core port.

    Args:
        port: Port to inspect or transform.

    Returns:
        Result of type `Port`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import core_port

        core_port(gf.components.straight(length=10).ports["o1"]).name
        ```
    """
    return port


@mirrors("gdsfactory.port.csv2port")
def csv2port(csvpath: PathType) -> dict[str, list[str]]:
    """Ports read from a CSV file, as gdsfactory9's.

    Args:
        csvpath: Csvpath.

    Returns:
        Result of type `dict[str, list[str]]`.

    Example:
        ```gdsf
        import pathlib
        from gdsfactory.port import csv2port

        csv = pathlib.Path("ports.csv")
        csv.write_text("name,x,y,orientation,width,layer\\no1,0,0,180,0.5,1/0\\n", encoding="utf-8")
        list(csv2port(csv).keys())
        ```
    """
    ports = {}
    with open(csvpath, encoding="utf-8") as csvfile:
        for row in csv.reader(csvfile, delimiter=",", quotechar="|"):
            ports[row[0]] = row[1:]
    return ports


@mirrors("gdsfactory.port.deco_rename_ports")
def deco_rename_ports(component_factory: ComponentFactory) -> ComponentFactory:
    """A decorator that renames a factory's ports, as gdsfactory9's.

    Re-modeled: the wrapper replaces the result with the renamed copy.

    Args:
        component_factory: Component factory.

    Returns:
        Result of type `ComponentFactory`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import deco_rename_ports

        @deco_rename_ports
        def my_wg():
            return gf.components.straight(length=10)

        [p.name for p in my_wg().ports]
        ```
    """
    import functools

    @functools.wraps(component_factory)
    def auto_named_component_factory(*args: object, **kwargs: object) -> gf.Component:
        return auto_rename_ports(component_factory(*args, **kwargs))

    return auto_named_component_factory


@mirrors("gdsfactory.port.flipped")
def flipped(port: Port) -> Port:
    """The same port facing the other way, as `gf.port.flipped`.

    Re-modeled: a gdsfactory10 port is a read-only view, so this **derives a new
    view** rather than copying and mutating.

    Args:
        port: Port to inspect or transform.

    Returns:
        Result of type `Port`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import flipped

        p = gf.components.straight(length=10).ports["o1"]
        (p.orientation, flipped(p).orientation)
        ```
    """
    return port.flipped()


@mirrors("gdsfactory.port.get_port_definitions")
def get_port_definitions(ports: Ports) -> str:
    """Port definitions as `add_port` calls, as gdsfactory9's.

    Re-modeled: a gdsfactory10 port's `cross_section_name` stands in for gdsfactory9's
    `layer`/`port_type`.

    Args:
        ports: Ports to process.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import get_port_definitions

        get_port_definitions(gf.components.straight(length=10).ports)
        ```
    """
    return "\n".join(
        f"c.add_port(name='{port.name}', center={port.center}, "
        f"width={port.width}, orientation={port.orientation}, "
        f"cross_section_name={port.cross_section_name!r})"
        for port in ports
    )


@mirrors("gdsfactory.port.get_ports_facing")
def get_ports_facing(ports: Sequence[Port], direction: str = "W") -> list[Port]:
    """The ports facing a direction (E/N/W/S), as `gf.port.get_ports_facing`.

    `ports` is a `Ports`, a dict, or a `Component`/`Instance`. An
    unknown `direction` is a `ValueError` (gdsfactory9's `PortOrientationError`
    is not ported).

    Args:
        ports: Ports to process.
        direction: Direction.

    Returns:
        Result of type `list[Port]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import get_ports_facing

        [p.name for p in get_ports_facing(gf.components.mmi1x2(), direction="E")]
        ```
    """
    from gdsfactory._gdsf import Component, Instance

    if direction not in ("E", "N", "W", "S"):
        raise PortOrientationError(f"{direction} must be in ['E', 'N', 'W', 'S'] ")
    if isinstance(ports, dict):
        ports = list(ports.values())
    elif isinstance(ports, (Component, Instance)):
        ports = list(ports.ports)

    direction_ports = {"E": [], "N": [], "W": [], "S": []}
    for port in ports:
        angle = port.orientation % 360
        if angle <= 45 or angle >= 315:
            direction_ports["E"].append(port)
        elif angle <= 135:
            direction_ports["N"].append(port)
        elif angle <= 225:
            direction_ports["W"].append(port)
        else:
            direction_ports["S"].append(port)
    return direction_ports[direction]


def _orientation_buckets[P: _gdsf.Port | _RenamedPort](
    ports: list[P],
) -> dict[str, list[P]]:
    """Ports bucketed by the direction they face (E/N/W/S)."""
    buckets: dict[str, list[P]] = {"E": [], "N": [], "W": [], "S": []}
    for port in ports:
        angle = port.orientation % 360
        if angle <= 45 or angle >= 315:
            buckets["E"].append(port)
        elif angle <= 135:
            buckets["N"].append(port)
        elif angle <= 225:
            buckets["W"].append(port)
        else:
            buckets["S"].append(port)
    return buckets


def _port_values(ports: Iterable[_gdsf.Port] | dict[str, _gdsf.Port]) -> list[gf.Port]:
    return list(ports.values()) if isinstance(ports, dict) else list(ports)


@mirrors("gdsfactory.port.map_ports_layer_to_orientation")
def map_ports_layer_to_orientation(
    ports: PortDict,
    function: Callable[..., None] = _rename_ports_facing_side,
    layer: LayerSpec | None = None,
    prefix: str | None = None,
    suffix: str | None = None,
    orientation: AngleInDegrees | None = None,
    width: float | None = None,
    layers_excluded: Sequence[tuple[int, int]] | None = None,
    port_type: str | None = None,
    names: Sequence[str] | None = None,
    clockwise: bool = True,
    sort_ports: bool = False,
) -> dict[str, str]:
    """A `{renamed: original}` mapping by layer and orientation (`1_0_W0`), as gdsfactory9's.

    `select_ports` picks the ports from the criteria gdsfactory9 takes as
    `**kwargs`; `function` names each layer's ports from their orientation,
    prefixed `<layer>_<datatype>_`. No port is mutated. A
    port with no GDS layer is prefixed with its cross-section name.

    Args:
        ports: dict of ports (or a sequence of ports).
        function: to rename ports.
        layer: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        prefix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        suffix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        orientation: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        width: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        layers_excluded: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        port_type: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        names: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        clockwise: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        sort_ports: passed to `select_ports`, as gdsfactory9's `**kwargs`.

    Returns:
        Result of type `dict[str, str]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import map_ports_layer_to_orientation

        map_ports_layer_to_orientation(gf.components.straight_heater_metal().ports)
        ```
    """
    selected = select_ports(
        _port_values(ports),
        layer=layer,
        prefix=prefix,
        suffix=suffix,
        orientation=orientation,
        width=width,
        layers_excluded=layers_excluded,
        port_type=port_type,
        names=names,
        clockwise=clockwise,
        sort_ports=sort_ports,
    )
    return {new: old for old, new in _renames_by_layer(selected, function).items()}


@mirrors("gdsfactory.port.map_ports_to_orientation_cw")
def map_ports_to_orientation_cw(
    ports: PortDict,
    function: Callable[..., None] = _rename_ports_facing_side,
    layer: LayerSpec | None = None,
    prefix: str | None = None,
    suffix: str | None = None,
    orientation: AngleInDegrees | None = None,
    width: float | None = None,
    layers_excluded: Sequence[tuple[int, int]] | None = None,
    port_type: str | None = None,
    names: Sequence[str] | None = None,
    clockwise: bool = True,
    sort_ports: bool = False,
) -> dict[str, str]:
    """A `{renamed: original}` port mapping clockwise, as gdsfactory9's.

    `select_ports` picks the ports from the criteria gdsfactory9 takes as
    `**kwargs`, and `function` names them from their orientation. No port is
    mutated.

    Args:
        ports: dict of ports (or a sequence of ports).
        function: to rename ports.
        layer: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        prefix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        suffix: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        orientation: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        width: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        layers_excluded: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        port_type: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        names: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        clockwise: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        sort_ports: passed to `select_ports`, as gdsfactory9's `**kwargs`.

    Returns:
        Result of type `dict[str, str]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import map_ports_to_orientation_cw

        map_ports_to_orientation_cw(gf.components.straight_heater_metal().ports)
        ```
    """
    selected = select_ports(
        _port_values(ports),
        layer=layer,
        prefix=prefix,
        suffix=suffix,
        orientation=orientation,
        width=width,
        layers_excluded=layers_excluded,
        port_type=port_type,
        names=names,
        clockwise=clockwise,
        sort_ports=sort_ports,
    )
    return {new: old for old, new in _rename_mapping(selected, function).items()}


map_ports_to_orientation_ccw = partial(
    map_ports_to_orientation_cw, function=_rename_ports_facing_side_ccw
)
"""`map_ports_to_orientation_cw` counter-clockwise, as gdsfactory's."""


@mirrors("gdsfactory.port.move_copy")
def move_copy(
    port: Port,
    x: int = 0,
    y: int = 0,
) -> Port:
    """The port at a centre shifted by `(x, y)`, as `gf.port.move_copy`.

    Deprecated in gdsfactory9; gdsfactory10 keeps the shim, warns, and derives a new
    view.

    Args:
        port: Port to inspect or transform.
        x: X.
        y: Y.

    Returns:
        Result of type `Port`.

    Example:
        ```gdsf
        import warnings
        import gdsfactory as gf
        from gdsfactory.port import move_copy

        p = gf.components.straight(length=10).ports["o1"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p2 = move_copy(p, x=5, y=2)
        p2.center
        ```
    """
    warnings.warn(
        "move_copy(port, ...) is deprecated; use Port.moved(...) instead.",
        stacklevel=2,
    )
    return port.moved(x, y)


@mirrors("gdsfactory.port.port_array")
def port_array(
    center: tuple[float, float] = (0.0, 0.0),
    width: float = 0.5,
    orientation: AngleInDegrees = 0,
    pitch: tuple[float, float] = (10.0, 0.0),
    n: int = 2,
    layer: LayerSpec | None = None,
    port_type: str | None = None,
    cross_section: CrossSectionSpec | None = None,
    info: dict[str, object] | None = None,
) -> list[Port]:
    """A list of ports placed in an array, as gdsfactory9's.

    Re-modeled: the ports are built on a throwaway component; `cross_section`
    is honored, else a `layer` profile of `width` is built. `layer`,
    `port_type`, `cross_section` and `info` are gdsfactory9's `Unpack[PortKwargs]`
    fields, named here rather than carried in a bag;
    `info` is each port's `info`.

    Args:
        center: center point of the port.
        width: port width.
        orientation: angle in degrees.
        pitch: period of the port array.
        n: number of ports in the array.
        layer: Layer specification.
        port_type: Port type string.
        cross_section: Cross-section specification.
        info: Info.

    Returns:
        Result of type `list[Port]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import port_array

        ports = port_array(n=3, pitch=(0.0, 5.0), cross_section=gf.cross_section.strip())
        [p.center for p in ports]
        ```
    """
    from gdsfactory._gdsf import Component
    from gdsfactory.cross_section.utils import cross_section as _cross_section
    from gdsfactory.pdk import get_cross_section

    if cross_section is not None:
        profile = get_cross_section(cross_section)
    else:
        profile = _cross_section(width=width, layer=layer or "WG")
    c = Component()
    pitch_array = np.array(pitch)
    for i in range(n):
        position = np.array(center) + i * pitch_array - (n - 1) / 2 * pitch_array
        c.add_port(
            str(i),
            x=float(position[0]),
            y=float(position[1]),
            angle=orientation,
            cross_section=profile,
            port_type=port_type,
            info=info,
        )
    return list(c.ports)


@mirrors("gdsfactory.port.pprint_ports")
def pprint_ports(ports: Ports) -> None:
    """Print the ports as a plain text table.

    Re-modeled: gdsfactory9 prints a rich table with `layer`/`port_type` columns;
    gdsfactory10 prints the cross-section instead and takes no rich dependency.

    Args:
        ports: Ports to process.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import pprint_ports

        pprint_ports(gf.components.straight(length=10).ports)
        ```
    """
    keys = ["name", "width", "orientation", "cross_section", "center"]
    rows = [
        [
            str(port.name),
            str(round(port.width, 3)),
            str(port.orientation),
            str(port.cross_section_name),
            str(tuple(port.center)),
        ]
        for port in ports
    ]
    widths = [
        max(len(key), *(len(row[i]) for row in rows)) for i, key in enumerate(keys)
    ]
    print("  ".join(key.ljust(w) for key, w in zip(keys, widths)))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))


@mirrors("gdsfactory.port.read_port_markers")
def read_port_markers(
    component: Component, layers: LayerSpecs = ("PORT",)
) -> Component:
    """A component of the port marker polygons, as gdsfactory9's.

    Re-modeled: `layers` are names or `(layer, datatype)` pairs (no PDK).

    Args:
        component: Component to extract markers.
        layers: GDS layer specs.

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.add_pins import add_pin_rectangle
        from gdsfactory.port import read_port_markers

        c = gf.Component()
        ref = c << gf.components.straight(length=10)
        add_pin_rectangle(c, ref.ports["o1"], layer=(1, 10))
        read_port_markers(c, layers=((1, 10),)).plot()
        ```
    """
    from gdsfactory.functions import extract
    from gdsfactory.pdk import get_layer_tuple

    return extract(component, [get_layer_tuple(layer) for layer in layers])


@mirrors(
    "gdsfactory.port.select_ports_list",
    type_divergence={
        "ports": "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference",
    },
    adds=(
        "clockwise",
        "names",
        "orientation",
        "prefix",
        "sort_ports",
        "suffix",
        "width",
    ),
)
def select_ports_list(
    ports: Annotated[
        Ports | Ports | Instance,
        MirrorTypeDivergence(
            "gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference"
        ),
    ],
    layer: LayerSpec | None = None,
    prefix: Annotated[str | None, MirrorAdded] = None,
    suffix: Annotated[str | None, MirrorAdded] = None,
    orientation: Annotated[float | None, MirrorAdded] = None,
    width: Annotated[float | None, MirrorAdded] = None,
    layers_excluded: Sequence[tuple[int, int]] | None = None,
    port_type: str | None = None,
    names: Annotated[Sequence[str] | None, MirrorAdded] = None,
    sort_ports: Annotated[bool, MirrorAdded] = False,
    clockwise: Annotated[bool, MirrorAdded] = True,
) -> list[_gdsf.Port]:
    """The selected ports, as `gf.port.select_ports_list`.

    gdsfactory9 forwards `**kwargs` to `select_ports`; gdsfactory10 names every
    criterion, so the call is explicit.

    Args:
        ports: [type_divergence: gdsfactory10 uses Instance instead of gdsfactory9's ComponentReference] Ports to process.
        layer: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        prefix: [adds] Prefix.
        suffix: [adds] Suffix.
        orientation: [adds] Orientation.
        width: [adds] Main waveguide or strip width in um.
        layers_excluded: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        port_type: passed to `select_ports`, as gdsfactory9's `**kwargs`.
        names: [adds] Names.
        sort_ports: [adds] Sort ports.
        clockwise: [adds] Clockwise.

    Returns:
        Result of type `Ports`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import select_ports_list

        [p.name for p in select_ports_list(gf.components.straight_heater_metal().ports, port_type="optical")]
        ```
    """
    return select_ports(
        ports,
        layer=layer,
        prefix=prefix,
        suffix=suffix,
        orientation=orientation,
        width=width,
        layers_excluded=layers_excluded,
        port_type=port_type,
        names=names,
        clockwise=clockwise,
        sort_ports=sort_ports,
    )


get_ports_list = select_ports_list


@mirrors("gdsfactory.port.sort_ports_clockwise")
def sort_ports_clockwise(ports: Sequence[TPort]) -> list[TPort]:
    """Ports in clockwise order around the component, as gdsfactory9's.

    gdsfactory10's `Port.angle` is degrees (gdsfactory9's is orientation/90), so the
    direction is read from each port's `orientation`.

    Args:
        ports: Ports to process.

    Returns:
        Result of type `list[TPort]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import sort_ports_clockwise

        [p.name for p in sort_ports_clockwise(gf.components.mmi1x2().ports)]
        ```
    """
    direction_ports = {"E": [], "N": [], "W": [], "S": []}
    for port in ports:
        angle = port.orientation
        if angle <= 45 or angle >= 315:
            direction_ports["E"].append(port)
        elif angle <= 135:
            direction_ports["N"].append(port)
        elif angle <= 225:
            direction_ports["W"].append(port)
        else:
            direction_ports["S"].append(port)
    direction_ports["E"].sort(key=lambda port: -port.y)
    direction_ports["N"].sort(key=lambda port: +port.x)
    direction_ports["W"].sort(key=lambda port: +port.y)
    direction_ports["S"].sort(key=lambda port: -port.x)
    return (
        direction_ports["W"]
        + direction_ports["N"]
        + direction_ports["E"]
        + direction_ports["S"]
    )


@mirrors("gdsfactory.port.sort_ports_counter_clockwise")
def sort_ports_counter_clockwise(ports: Sequence[TPort]) -> list[TPort]:
    """Ports in counter-clockwise order, as gdsfactory9's.

    Args:
        ports: Ports to process.

    Returns:
        Result of type `list[TPort]`.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import sort_ports_counter_clockwise

        [p.name for p in sort_ports_counter_clockwise(gf.components.mmi1x2().ports)]
        ```
    """
    direction_ports = {"E": [], "N": [], "W": [], "S": []}
    for port in ports:
        angle = port.orientation
        if angle <= 45 or angle >= 315:
            direction_ports["E"].append(port)
        elif angle <= 135:
            direction_ports["N"].append(port)
        elif angle <= 225:
            direction_ports["W"].append(port)
        else:
            direction_ports["S"].append(port)
    direction_ports["E"].sort(key=lambda port: +port.y)
    direction_ports["N"].sort(key=lambda port: -port.x)
    direction_ports["W"].sort(key=lambda port: -port.y)
    direction_ports["S"].sort(key=lambda port: +port.x)
    return (
        direction_ports["E"]
        + direction_ports["N"]
        + direction_ports["W"]
        + direction_ports["S"]
    )


@mirrors(
    "gdsfactory.port.to_dict",
    type_divergence={
        "port": "gdsfactory10 has no kfactory type (kf.port.ProtoPort[Any])"
    },
)
def to_dict(
    port: Annotated[
        gf.Port,
        MirrorTypeDivergence(
            "gdsfactory10 has no kfactory type (kf.port.ProtoPort[Any])"
        ),
    ],
) -> dict[str, object]:
    """A port as a dict, as `gf.port.to_dict`.

    Re-modeled: a gdsfactory10 port carries a cross-section, not a `layer`, so that
    key is omitted and `cross_section_name` is added; `port_type` is the
    port's legacy type, else its domain.

    Args:
        port: [type_divergence: gdsfactory10 has no kfactory type (kf.port.ProtoPort[Any])] Port to inspect or transform.

    Returns:
        Port name, center, width, orientation, type and cross-section name.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.port import to_dict

        to_dict(gf.components.straight(length=10).ports["o1"])
        ```
    """
    return {
        "name": port.name,
        "center": port.center,
        "width": port.width,
        "orientation": port.orientation,
        "port_type": port.port_type,
        "cross_section_name": port.cross_section_name,
    }


valid_error_types = ["error", "warn", "ignore"]
