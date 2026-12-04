from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import wraps
from typing import TYPE_CHECKING, Any, ParamSpec, Protocol, cast, overload

import kfactory as kf
from cachetools import Cache
from kfactory import cell as _cell
from kfactory import vcell as _vcell
from kfactory.conf import CheckInstances
from kfactory.decorators import PortsDefinition
from kfactory.schematic import DSchematic
from kfactory.serialization import clean_name
from kfactory.typings import MetaData

from gdsfactory.non_manhattan import instances_are_checked, mark_instances_unchecked

if TYPE_CHECKING:
    from gdsfactory import Schematic
    from gdsfactory.component import Component, ComponentAllAngle
    from gdsfactory.typings import ComponentFactory, RoutingStrategies

ComponentParams = ParamSpec("ComponentParams")


def _module_basename(func: Callable[..., Any]) -> str:
    name, module = func.__name__, func.__module__
    return clean_name(name if module == "__main__" else f"{name}_{module}")


class ComponentFunc(Protocol[ComponentParams]):
    __name__: str

    def __call__(
        self, *args: ComponentParams.args, **kwargs: ComponentParams.kwargs
    ) -> Component: ...


@overload
def cell[**ComponentParams](
    _func: ComponentFunc[ComponentParams], /
) -> ComponentFunc[ComponentParams]: ...


@overload
def cell[**ComponentParams](
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    drop_params: list[str] | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
    lvs_equivalent_ports: list[list[str]] | None = None,
    schematic_function: Callable[ComponentParams, Schematic],
) -> Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]: ...


@overload
def cell(
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    drop_params: list[str] | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
    lvs_equivalent_ports: list[list[str]] | None = None,
    schematic_function: None = None,
) -> Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]: ...


def cell(
    _func: ComponentFunc[ComponentParams] | None = None,
    /,
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    drop_params: list[str] | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
    lvs_equivalent_ports: list[list[str]] | None = None,
    ports: PortsDefinition | None = None,
    schematic_function: Callable[ComponentParams, Schematic] | None = None,
) -> (
    ComponentFunc[ComponentParams]
    | Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]
):
    """Decorator to convert a function into a Component."""
    from gdsfactory.component import Component

    if with_module_name and _func is not None:
        basename = basename or _module_basename(_func)

    if drop_params is None:
        drop_params = ["self", "cls"]
    if post_process is None:
        post_process = []
    if not instances_are_checked(check_instances):
        # Remember the opt-out, so that writing the cell does not report the
        # instances below it either.
        post_process = [*post_process, mark_instances_unchecked]
    cell_kwargs: dict[str, Any] = dict(
        output_type=Component,
        set_settings=set_settings,
        set_name=set_name,
        check_ports=check_ports,
        check_instances=check_instances,
        snap_ports=snap_ports,
        add_port_layers=add_port_layers,
        cache=cache,
        basename=basename,
        drop_params=drop_params,
        register_factory=register_factory,
        overwrite_existing=overwrite_existing,
        layout_cache=layout_cache,
        info=info,
        post_process=post_process,
        debug_names=debug_names,
        tags=tags,
        lvs_equivalent_ports=lvs_equivalent_ports,
        ports=ports,
        schematic_function=schematic_function,
    )
    c: Any = _cell(**cell_kwargs) if _func is None else _cell(_func, **cell_kwargs)

    if _func is not None:
        c.is_gf_cell = True
        return cast(ComponentFunc[ComponentParams], c)

    @wraps(c)
    def wrapper(
        func: ComponentFunc[ComponentParams],
    ) -> ComponentFunc[ComponentParams]:
        decorated: Any
        if with_module_name and basename is None:
            decorated = _cell(
                func, **{**cell_kwargs, "basename": _module_basename(func)}
            )
        else:
            decorated = c(func)
        decorated.is_gf_cell = True
        return cast(ComponentFunc[ComponentParams], decorated)

    return wrapper


class ComponentAllAngleFunc(Protocol[ComponentParams]):
    __name__: str

    def __call__(
        self, *args: ComponentParams.args, **kwargs: ComponentParams.kwargs
    ) -> ComponentAllAngle: ...


@overload
def vcell[**ComponentParams](
    _func: ComponentAllAngleFunc[ComponentParams], /
) -> ComponentAllAngleFunc[ComponentParams]: ...


@overload
def vcell(
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    basename: str | None = None,
    drop_params: tuple[str, ...] = ("self", "cls"),
    register_factory: bool = True,
    ports: PortsDefinition | None = None,
    lvs_equivalent_ports: list[list[str]] | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
) -> Callable[
    [ComponentAllAngleFunc[ComponentParams]], ComponentAllAngleFunc[ComponentParams]
]: ...


def vcell[**ComponentParams](
    _func: ComponentAllAngleFunc[ComponentParams] | None = None,
    /,
    *,
    set_settings: bool = True,
    set_name: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    drop_params: tuple[str, ...] = ("self", "cls"),
    register_factory: bool = True,
    check_ports: bool = True,
    ports: PortsDefinition | None = None,
    lvs_equivalent_ports: list[list[str]] | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
) -> (
    ComponentAllAngleFunc[ComponentParams]
    | Callable[
        [ComponentAllAngleFunc[ComponentParams]], ComponentAllAngleFunc[ComponentParams]
    ]
):
    from gdsfactory.component import ComponentAllAngle

    if with_module_name and _func is not None:
        basename = basename or _module_basename(_func)

    vcell_kwargs: dict[str, Any] = dict(
        output_type=ComponentAllAngle,
        set_settings=set_settings,
        set_name=set_name,
        add_port_layers=add_port_layers,
        cache=cache,
        basename=basename,
        drop_params=list(drop_params),
        register_factory=register_factory,
        check_ports=check_ports,
        ports=ports,
        lvs_equivalent_ports=lvs_equivalent_ports,
        tags=tags,
    )
    vc: Any = _vcell(**vcell_kwargs) if _func is None else _vcell(_func, **vcell_kwargs)

    if _func is not None:
        vc.is_gf_vcell = True
        return cast(ComponentAllAngleFunc[ComponentParams], vc)

    @wraps(vc)
    def wrapper(
        func: ComponentAllAngleFunc[ComponentParams],
    ) -> ComponentAllAngleFunc[ComponentParams]:
        if with_module_name and basename is None:
            decorated: Any = _vcell(
                func, **{**vcell_kwargs, "basename": _module_basename(func)}
            )
        else:
            decorated = vc(func)
        decorated.is_gf_vcell = True
        return cast(ComponentAllAngleFunc[ComponentParams], decorated)

    return wrapper


@overload
def cell_with_module_name[**ComponentParams](
    _func: ComponentFunc[ComponentParams], /
) -> ComponentFunc[ComponentParams]: ...


@overload
def cell_with_module_name[**ComponentParams](
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    drop_params: list[str] | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    lvs_equivalent_ports: list[list[str]] | None = None,
    schematic_function: Callable[ComponentParams, Schematic],
) -> Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]: ...


@overload
def cell_with_module_name(
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    drop_params: list[str] | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    post_process: Iterable[Callable[[Component], None]] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    lvs_equivalent_ports: list[list[str]] | None = None,
    schematic_function: None = None,
) -> Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]: ...


def cell_with_module_name[**ComponentParams](
    _func: ComponentFunc[ComponentParams] | None = None,
    /,
    **kwargs: Any,
) -> (
    ComponentFunc[ComponentParams]
    | Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]
):
    """Decorator like ``cell`` but with ``with_module_name=True`` by default."""
    return cell(_func, with_module_name=True, **kwargs)  # type: ignore[call-overload,no-any-return]


@overload
def schematic_cell[**ComponentParams](
    _func: Callable[ComponentParams, DSchematic], /
) -> ComponentFunc[ComponentParams]: ...


@overload
def schematic_cell(
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
    factories: dict[str, ComponentFactory] | None = None,
    routing_strategies: RoutingStrategies | None = None,
) -> Callable[[ComponentFunc[ComponentParams]], ComponentFunc[ComponentParams]]: ...


def schematic_cell[**ComponentParams](
    _func: Callable[ComponentParams, DSchematic] | None = None,
    /,
    *,
    set_settings: bool = True,
    set_name: bool = True,
    check_ports: bool = True,
    check_instances: CheckInstances | None = None,
    snap_ports: bool = True,
    add_port_layers: bool = True,
    cache: Cache[int, Any] | dict[int, Any] | None = None,
    basename: str | None = None,
    register_factory: bool = True,
    overwrite_existing: bool | None = None,
    layout_cache: bool | None = None,
    info: dict[str, MetaData] | None = None,
    debug_names: bool | None = None,
    tags: list[str] | None = None,
    with_module_name: bool = False,
    lvs_equivalent_ports: list[list[str]] | None = None,
    ports: PortsDefinition | None = None,
    factories: dict[str, ComponentFactory] | None = None,
    routing_strategies: RoutingStrategies | None = None,
) -> Any:
    import gdsfactory as gf

    pdk = gf.get_active_pdk()

    factories = factories or pdk.cells
    routing_strategies = routing_strategies or pdk.routing_strategies
    if _func is None:
        return kf.kcl.schematic_cell(
            output_type=gf.Component,
            set_settings=set_settings,
            set_name=set_name,
            check_ports=check_ports,
            check_instances=check_instances,
            snap_ports=snap_ports,
            add_port_layers=add_port_layers,
            cache=cache,
            basename=basename,
            register_factory=register_factory,
            overwrite_existing=overwrite_existing,
            layout_cache=layout_cache,
            info=info,
            debug_names=debug_names,
            tags=tags,
            factories=factories,
            routing_strategies=routing_strategies,
        )

    return kf.kcl.schematic_cell(
        output_type=gf.Component,
        set_settings=set_settings,
        set_name=set_name,
        check_ports=check_ports,
        check_instances=check_instances,
        snap_ports=snap_ports,
        add_port_layers=add_port_layers,
        cache=cache,
        basename=basename,
        register_factory=register_factory,
        overwrite_existing=overwrite_existing,
        layout_cache=layout_cache,
        info=info,
        debug_names=debug_names,
        tags=tags,
        factories=factories,
        routing_strategies=routing_strategies,
    )(_func)
