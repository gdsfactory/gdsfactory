"""gdsfactory10's mirror of gdsfactory9's ``read/from_yaml.py``."""

from __future__ import annotations

import re
import typing
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors
from gdsfactory._removed import module_getattr, removed
from gdsfactory._resolve import _rehydrate, _resolve_cell_name
from gdsfactory._session import _store

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path
    from typing import IO, Callable

    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import InstanceOrVInstance, RoutingStrategies


__all__ = [
    "ConnectionsByTransformedInst",
    "LabelInstanceFunction",
    "PlacementConf",
    "cell_from_yaml",
    "from_yaml",
    "make_connection",
    "mirror",
    "mirror_demo",
    "pad_array",
    "port_array_electrical",
    "port_array_electrical2",
    "port_array_optical",
    "same_placement",
    "sample2",
    "sample_2x2_connections",
    "sample_add_gratings",
    "sample_add_gratings_doe",
    "sample_all_angle",
    "sample_array",
    "sample_array_connect_error",
    "sample_connections",
    "sample_docstring",
    "sample_doe",
    "sample_doe_function",
    "sample_mirror",
    "sample_mirror_simple",
    "sample_mmis",
    "sample_pdk",
    "sample_pdk_mzi",
    "sample_pdk_mzi_lattice",
    "sample_pdk_mzi_settings",
    "sample_rotation",
    "sample_rotation_hacky",
    "sample_route_bundle_electrical",
    "sample_width_missmatch",
    "sample_yaml_xmin",
    "transform_connections_dict",
    "valid_anchor_keywords",
    "valid_anchor_point_keywords",
    "valid_anchor_value_keywords",
    "valid_placement_keys",
    "valid_route_keys",
    "valid_top_level_keys",
    "yaml_anchor",
]

ConnectionsByTransformedInst = dict[str, dict[str, str]]
"""A `{instance: {port: transformed port}}` mapping, as gdsfactory's."""


class LabelInstanceFunction(Protocol):
    """Protocol for labelling an instance, as gdsfactory9's."""

    def __call__(
        self,
        component: gf.Component,
        reference: gf.Instance,
        layer: gt.LayerSpec | None = None,
        instance_name: str | None = None,
    ) -> None: ...


PlacementConf = dict[str, dict[str, int | float | str]]
"""A `{instance: placement}` mapping, as gdsfactory's."""


@mirrors(
    "gdsfactory.read.from_yaml.cell_from_yaml",
)
def cell_from_yaml(
    yaml_str: str | Path | IO[str] | dict[str, object],
    routing_strategies: RoutingStrategies | None = None,
    label_instance_function: LabelInstanceFunction | None = None,
    name: str | None = None,
) -> Callable[[], Component]:
    """A component factory from a `.pic.yml` netlist, as gdsfactory9's `cell_from_yaml`.

    Re-modeled: the netlist is lowered by the Rust `from_picyml` and composed
    through the open store.

    Args:
        yaml_str: YAML string or file.
        routing_strategies: for each route.
        label_instance_function: labels each instance; `None` is `add_instance_label`.
        name: component: (ComponentSpec) settings (Optional) length: 10 ...

    Returns:
        Result of type `Callable[[], Component]`.

    Example:
        ```gdsf
        from gdsfactory.read.from_yaml import cell_from_yaml

        yaml_str = '''
        instances:
          s1:
            component: straight
            settings:
              length: 10
        '''
        factory = cell_from_yaml(yaml_str, name="my_yaml_cell")
        factory().plot()
        ```
    """

    def factory() -> gf.Component:
        return from_yaml(
            yaml_str=yaml_str,
            routing_strategies=routing_strategies,
            label_instance_function=label_instance_function,
            name=name,
        )

    return factory


@mirrors(
    "gdsfactory.read.from_yaml.from_yaml",
)
def from_yaml(
    yaml_str: str | Path | IO[str] | dict[str, object],
    routing_strategies: RoutingStrategies | None = None,
    label_instance_function: LabelInstanceFunction | None = None,
    name: str | None = None,
) -> Component:
    """A component from a `.pic.yml` netlist, as gdsfactory9's `from_yaml`.

    Re-modeled: the netlist is lowered by the Rust `from_picyml`
    (`Session.pic_yml_to_circuit`) and composed through the open store; each
    referenced cell is realized on the calling thread, in the enclosing build's
    context, and the compose reads the build's staged cells, so a netlist read
    inside a cell build finds the instances it just realized.
    The composed instances carry the netlist's names, and
    `label_instance_function` (default `add_instance_label`) labels each; a
    no-op callable labels none. A bundle's `routing_strategy`
    resolves through `routing_strategies` first, then the PDK's strategies, then
    `gdsfactory.routing`.

    Args:
        yaml_str: YAML string or file.
        routing_strategies: for each route.
        label_instance_function: labels each instance; `None` is `add_instance_label`.
        name: component: (ComponentSpec) settings (Optional) length: 10 ...

    Returns:
        Resulting component.

    Example:
        ```gdsf
        from gdsfactory.read.from_yaml import from_yaml

        yaml_str = '''
        instances:
          s1:
            component: straight
            settings:
              length: 10
          b1:
            component: bend_euler
        connections:
          b1,o1: s1,o2
        '''
        from_yaml(yaml_str).plot()
        ```
    """
    import json
    import os
    import pathlib
    import re
    import tempfile

    import gdsfactory as gf

    if isinstance(yaml_str, os.PathLike):
        yaml_str = pathlib.Path(yaml_str).read_text(encoding="utf-8")
    elif isinstance(yaml_str, dict):
        # gdsfactory's `from_yaml` also takes a netlist mapping.
        import yaml

        yaml_str = yaml.safe_dump(yaml_str)
    elif (
        isinstance(yaml_str, str) and "\n" not in yaml_str and os.path.isfile(yaml_str)
    ):
        yaml_str = pathlib.Path(yaml_str).read_text(encoding="utf-8")

    session = _store()
    circuit_json = session.pic_yml_to_circuit(yaml_str)
    data = json.loads(circuit_json)
    # Resolve every instance's factory to its store name and realize it before
    # composing: the store needs the definition and the realization.
    for instance in data.get("instances", []):
        definition = instance.get("definition")
        if definition:
            import importlib
            import inspect

            resolved = _resolve_cell_name(definition)
            instance["definition"] = resolved
            module_name = gf.module_of(resolved)
            if not module_name:
                # A cell with no module path: a helper built inside another body,
                # whose realization the store already holds and whose name is all
                # there is to address it by. There is nothing to import and
                # nothing to re-realize.
                continue
            params = instance.get("params", {})
            factory = getattr(
                importlib.import_module(module_name),
                gf.leaf_of(resolved),
            )
            # The declared parameters are the interface; the `*args`/`**kwargs`
            # bags are not. gdsfactory records the bag in a component's settings
            # (`kwargs: []`) but **not** in the netlist's instance settings, and
            # passing one back would put a keyword named `kwargs` inside the bag,
            # which the next export writes as `["kwargs"]`.
            declared = inspect.signature(factory).parameters
            bags = {
                parameter.name
                for parameter in declared.values()
                if parameter.kind
                in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
            }
            accepted = set(declared) - bags
            dropped = sorted(
                name for name in params if name not in accepted and name not in bags
            )
            params = {name: value for name, value in params.items() if name in accepted}
            if dropped:
                # gdsfactory hands every setting to the factory and takes the
                # `TypeError`; gdsfactory10 drops it and says so, which is the divergence
                # a ported `.pic.yml` needs (its samples carry settings —
                # `allow_min_radius_violation`, `npoints` — that gdsfactory10's factories
                # have not modelled yet).
                import warnings

                from gdsfactory._migration import GdsfDivergenceWarning

                warnings.warn(
                    f".pic.yml instance {definition!r} carries settings this factory "
                    f"does not take: {dropped}; gdsfactory9 would raise, gdsfactory10 drops "
                    f"them",
                    GdsfDivergenceWarning,
                )
            params = {name: value for name, value in params.items() if name in accepted}
            # A setting that holds a cell or a profile arrives as its serialized
            # reference, which a factory takes for plain user data.
            params = {name: _rehydrate(value) for name, value in params.items()}
            realized = factory(**params)
            # The realization is keyed by the factory's canonical params;
            # `compose_circuit` looks it up, so use exactly those. Realizing on
            # the calling thread keeps the enclosing build's context, and the
            # compose reads the build's staged cells.
            instance["params"] = dict(realized.settings.model_dump())
    # The netlist's `name` is the cell's, as gdsfactory's; the
    # Rust lowering does not carry it.
    match = re.search(r"(?m)^name:\s*(\S+)\s*$", yaml_str)
    netlist_name = match.group(1) if match else None
    # The circuit schema has no `name` field: the file name carries it.
    circuit_name = name or netlist_name or data.pop("name", None) or "from_yaml"
    circuit_json = json.dumps(data)
    root = tempfile.mkdtemp()
    pathlib.Path(root, f"{circuit_name}.json").write_text(
        circuit_json, encoding="utf-8"
    )
    from gdsfactory._context import compose_context

    component = session.compose_circuit(root, circuit_name, compose_context(root))
    # A netlist's routes are **run**, as gdsfactory's are, and the composed cell
    # then references each route's own materialized cell. The netlist's instance names are matched to the composed
    # instances by order: the composition places the module's instances in the
    # order the lowering produced them.
    #
    cells, routes = _run_routes(
        component,
        [instance["name"] for instance in data.get("instances", [])],
        yaml_str,
        routing_strategies,
    )
    if cells:
        component = session.compose_circuit_with(
            root, circuit_name, cells, compose_context(root)
        )
        component.routes = routes
    _label_instances(
        component,
        [instance["name"] for instance in data.get("instances", [])],
        label_instance_function,
    )
    return component


def _label_instances(
    component: _gdsf.Component,
    instance_names: Sequence[str],
    label_instance_function: LabelInstanceFunction | None = None,
) -> None:
    """Name the composed instances after the netlist and label each, as
    gdsfactory9's `from_yaml` does.

    The composition places the module's instances first, in the order the
    lowering produced them, so the first `len(instance_names)` references are
    the netlist's; a route's cell follows them and is neither renamed nor
    labelled, as gdsfactory9 labels only the netlist's instances.
    `label_instance_function` is called as gdsfactory9 calls it
    (`component=`, `instance_name=`, `reference=`); `None` is
    `add_instance_label`. The component is then marked settled, so a cell
    returning it does not add the default labels again.
    """
    from gdsfactory._cell import _mark_instances_labelled
    from gdsfactory.add_pins import add_instance_label

    function = label_instance_function or add_instance_label
    references = list(component.insts)[: len(instance_names)]
    for name, reference in zip(instance_names, references):
        reference.name = name
    for name, reference in zip(instance_names, references):
        function(component=component, instance_name=name, reference=reference)
    _mark_instances_labelled(component)


def _run_routes(
    component: _gdsf.Component,
    instance_names: Sequence[str],
    yaml_str: str | IO[str],
    routing_strategies: Mapping[str, Callable[..., object]] | None = None,
) -> tuple[
    dict[str, list[tuple[gf.Component, tuple[float, float, float, bool]]]],
    dict[str, object],
]:
    """Run a netlist's route bundles and materialize each bundle as a cell.

    gdsfactory9's `from_yaml` runs each bundle's strategy on the composed cell;
    gdsfactory10 re-models the result as its own **cell**, which the composition then
    references, so the composed cell stays a function of stored artifacts
    rather than holding polygons nothing can re-derive.

    Returns `(placements by route key, routes by gdsfactory's key)`, the key
    being `<route name>-<from>-<to>`, which is how gdsfactory9 names them. The
    placements go to `compose_circuit_with` so the route materializes **inside**
    the composed cell.

    """
    import yaml

    import gdsfactory as gf
    from gdsfactory.component import Component

    document = yaml.safe_load(yaml_str) or {}
    bundles = document.get("routes") or {}
    if not bundles:
        return {}, {}
    by_name = dict(zip(instance_names, list(component.insts)))
    cells, routes = {}, {}
    with gf.build():
        for name, bundle in bundles.items():
            bundle = bundle or {}
            links = list((bundle.get("links") or {}).items())
            if not links:
                continue
            settings = dict(bundle.get("settings") or {})
            strategy = bundle.get("routing_strategy") or "route_bundle"
            # A route is built in its own frame, at the positions its ports
            # already have, so the cell is placed at the origin.
            staging = Component()
            route_cross_section = settings.get("cross_section")
            try:
                first = [
                    port
                    for source, _ in links
                    for port in _terminals(
                        by_name, source, staging, route_cross_section
                    )
                ]
                second = [
                    port
                    for _, destination in links
                    for port in _terminals(
                        by_name, destination, staging, route_cross_section
                    )
                ]
                if len(first) != len(second):
                    raise ValueError(
                        "a route's two ends must name the same number of ports: "
                        f"{len(first)} against {len(second)}"
                    )
                from gdsfactory.pdk import get_routing_strategies

                runner = (routing_strategies or {}).get(strategy)
                if runner is None:
                    runner = (get_routing_strategies() or {}).get(strategy)
                if runner is None:
                    runner = getattr(gf.routing, strategy)
                result = runner(staging, first, second, **settings)
                placed = gf.route_placements(staging)
            except Exception as error:
                # A bundle that cannot run is **warned and skipped**, as
                # gdsfactory's kfactory does ('Routing failed'), rather than
                # raised: `.pic.yml` compatibility is why this reader exists, and
                # the steps are kept either way (entry 8). A
                # terminal it cannot build counts too, so the whole bundle is
                # one attempt.
                warnings.warn(f"Routing failed for {name!r}: {error}", stacklevel=2)
                continue
            results = result if isinstance(result, list) else [result] * len(first)
            # One route per **port pair**: a link whose port part is a range
            # contributes as many pairs as it names, so the
            # results are walked in order and grouped under the link's own key.
            at = 0
            for source, _ in links:
                count = len(_port_names(source.partition(",")[2]))
                # Each resolved **pair** gets its own key, named by its two ports,
                # as gdsfactory names a route: `left,o3-1` against `right,o1-3` is
                # `left,o3-right,o1`, then `left,o2-right,o2`, then
                # `left,o1-right,o3`.
                for offset in range(count):
                    key = f"{name}-{first[at + offset].name}-{second[at + offset].name}"
                    # The bundle's cells are placed once, under its first net, as
                    # gdsfactory places them.
                    cells[key] = placed if at + offset == 0 else []
                    routes[key] = results[at + offset]
                at += count
    return cells, routes


def _port_names(spec: str) -> list[str]:
    """The port names a `.pic.yml` terminal's port part names.

    gdsfactory9's rule: at most one `-`, an inclusive **directional** range —
    `o1-3` is `o1, o2, o3` and `o3-1` is `o3, o2, o1` — the prefix taken from the
    first name's trailing digits and the suffix from the last name's leading ones. A name without a dash is itself.
    """
    if "-" not in spec:
        return [spec]
    if spec.count("-") > 1:
        raise ValueError(f"at most one '-' in a port range, got {spec!r}")
    first, last = spec.split("-")
    prefix = re.sub(r"[0-9]+$", "", first)
    start = re.sub(f"^{re.escape(prefix)}", "", first)
    suffix = re.sub(r"^[0-9]+", "", last)
    end = re.sub(f"{re.escape(suffix)}$", "", last)
    if not start.isdigit() or not end.isdigit():
        raise ValueError(f"a port range needs digits, got {spec!r}")
    step = 1 if int(end) >= int(start) else -1
    return [
        f"{prefix}{index}{suffix}" for index in range(int(start), int(end) + step, step)
    ]


def _terminals(
    by_name: Mapping[str, gf.Instance],
    terminal: str,
    staging: gf.Component,
    cross_section: gt.CrossSectionSpec,
) -> list[gf.Port]:
    """The ports a terminal names: one, or a **bundle** when its port part is a
    range."""
    instance, _, ports = terminal.partition(",")
    return [
        _terminal(by_name, f"{instance},{port}", staging, cross_section)
        for port in _port_names(ports)
    ]


def _terminal(
    by_name: Mapping[str, gf.Instance],
    terminal: str,
    staging: gf.Component,
    cross_section: gt.CrossSectionSpec,
) -> gf.Port:
    """A route terminal `instance,port`, as a port of the staging component.

    Re-modeled: a composed cell's references carry no placed ports
    (`Instance.ports` is empty for them — the composition stores references,
    not their summaries), so the world port is computed from the reference's
    transform and its child's local port, and added to the frame the route is
    built in.
    """
    import math

    instance, _, port = terminal.partition(",")
    # An arrayed-instance reference (`sa1<2.0>,o2`) names **one element**: the
    # element's port is the child's, offset by the element's grid position in
    # the reference's local frame. The element index *is* the port name, so the instance's own name is the base one and
    # the staging port keeps the written name.
    #
    base, column, row = _parse_maybe_arrayed_instance(instance)
    reference = by_name.get(base)
    if reference is None:
        raise ValueError(f"route terminal {terminal!r} names no placed instance")
    local = reference.cell.ports[port]
    transform = reference.dtrans
    x, y = local.center
    if column is not None and row is not None:
        _, _, column_pitch, row_pitch = reference.array
        x += column * column_pitch
        y += row * row_pitch
    if transform.mirror:
        y = -y
    angle = math.radians(transform.angle)
    world = (
        x * math.cos(angle) - y * math.sin(angle) + transform.disp.x,
        x * math.sin(angle) + y * math.cos(angle) + transform.disp.y,
    )
    orientation = (
        transform.angle - local.angle
        if transform.mirror
        else transform.angle + local.angle
    )
    return staging.add_port(
        f"{instance},{port}",
        x=world[0],
        y=world[1],
        angle=orientation % 360,
        # A `.pic.yml` route usually names no cross-section: the ports it joins
        # carry their own, and gdsfactory routes with those.
        cross_section=cross_section or local.cross_section,
    )


@mirrors("gdsfactory.read.from_yaml.make_connection")
def make_connection(
    instance_src_name: str,
    port_src_name: str,
    instance_dst_name: str,
    port_dst_name: str,
    instances: dict[str, InstanceOrVInstance],
    src_ia: int | None = None,
    src_ib: int | None = None,
    dst_ia: int | None = None,
    dst_ib: int | None = None,
) -> None:
    """Connect one instance's port to another's, as gdsfactory9's `make_connection`.

    Re-modeled: `instances` are gdsfactory10 references and the connect goes through
    `Instance.connect`. With both indices given, the port is that array
    element's (`ports[name, ia, ib]`), and the recorded connect names the
    element, so the netlist spells it `inst<ia.ib>,port`.

    Args:
        instance_src_name: source instance name.
        port_src_name: from instance_src_name.
        instance_dst_name: destination instance name.
        port_dst_name: from instance_dst_name.
        instances: dict of instances.
        src_ia: the a-index of the source instance, if it is an arrayed instance.
        src_ib: the b-index of the source instance, if it is an arrayed instance.
        dst_ia: the a-index of the destination instance, if it is an arrayed instance.
        dst_ib: the b-index of the destination instance, if it is an arrayed instance.

    Returns:
        None.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.read.from_yaml import make_connection

        c = gf.Component()
        s = c << gf.components.straight(length=10)
        b = c << gf.components.bend_euler()
        make_connection("b", "o1", "s", "o2", {"s": s, "b": b})
        c.plot()
        ```
    """
    instance_src_name = instance_src_name.strip()
    instance_dst_name = instance_dst_name.strip()
    port_src_name = port_src_name.strip()
    port_dst_name = port_dst_name.strip()
    if instance_src_name not in instances:
        raise ValueError(f"{instance_src_name!r} not in {list(instances.keys())}")
    if instance_dst_name not in instances:
        raise ValueError(f"{instance_dst_name!r} not in {list(instances.keys())}")
    instance_src = instances[instance_src_name]
    instance_dst = instances[instance_dst_name]
    src_names = [port.name for port in instance_src.ports]
    dst_names = [port.name for port in instance_dst.ports]
    if port_src_name not in src_names:
        raise ValueError(
            f"{port_src_name!r} not in {src_names} for {instance_src_name!r}"
        )
    if port_dst_name not in dst_names:
        raise ValueError(
            f"{port_dst_name!r} not in {dst_names} for {instance_dst_name!r}"
        )
    if src_ia is None or src_ib is None:
        src_port = instance_src.ports[port_src_name]
    else:
        src_port = instance_src.ports[port_src_name, src_ia, src_ib]
    if dst_ia is None or dst_ib is None:
        dst_port = instance_dst.ports[port_dst_name]
    else:
        dst_port = instance_dst.ports[port_dst_name, dst_ia, dst_ib]
    instance_src.connect(src_port, dst_port)


removed(
    "gdsfactory.read.from_yaml",
    "place",
    "the `.pic.yml` importer is Rust (gdsfactory.read.from_yaml); the Python "
    "placement helper is obsolete",
)


valid_anchor_point_keywords = [
    "ce",
    "cw",
    "nc",
    "ne",
    "nw",
    "sc",
    "se",
    "sw",
    "center",
    "cc",
]
"""The anchor keywords that name an `(x, y)` point."""

valid_anchor_value_keywords = ["south", "west", "east", "north"]
"""The anchor keywords that name a single `x` or `y` value."""

valid_anchor_keywords = valid_anchor_point_keywords + valid_anchor_value_keywords
"""Every valid anchor keyword."""

valid_placement_keys = [
    "x",
    "y",
    "xmin",
    "xmax",
    "ymin",
    "ymax",
    "dx",
    "dy",
    "rotation",
    "mirror",
    "port",
]
"""The recognized keys within a YAML placement."""

valid_route_keys = ["links", "settings", "routing_strategy"]
"""The recognized keys within a YAML route."""

valid_top_level_keys = [
    "name",
    "instances",
    "placements",
    "connections",
    "nets",
    "ports",
    "routes",
    "settings",
    "info",
    "pdk",
    "warnings",
    "schema",
    "schema_version",
]
"""The recognized top-level keys."""


def _parse_maybe_arrayed_instance(
    inst_spec: str,
) -> tuple[str, int | None, int | None]:
    """Parse an instance specifier that may or may not be arrayed."""
    left = inst_spec.find("<")
    if left == -1 or not inst_spec.endswith(">"):
        return inst_spec, None, None
    if inst_spec.find("<", left + 1) != -1:
        raise ValueError(
            f"Too many angle brackets in instance specification {inst_spec!r}"
        )
    inst_name = inst_spec[:left]
    array_spec = inst_spec[left + 1 : -1]
    dot = array_spec.find(".")
    if dot == -1:
        raise ValueError(
            f"Array specifier needs a '.', as my_ref<ia.ib>. Got {inst_spec}"
        )
    if array_spec.find(".", dot + 1) != -1:
        raise ValueError(f"Too many periods in array specifier. Got {inst_spec}")
    return inst_name, int(array_spec[:dot]), int(array_spec[dot + 1 :])


@mirrors("gdsfactory.read.from_yaml.transform_connections_dict")
def transform_connections_dict(
    connections_conf: dict[str, str],
) -> dict[str, dict[str, str | int | None]]:
    """A `{source instance: connection}` dict, as gdsfactory9's.

    Args:
        connections_conf: Connections conf.

    Returns:
        Result of type `dict[str, dict[str, str | int | None]]`.

    Example:
        ```gdsf
        from gdsfactory.read.from_yaml import transform_connections_dict

        transform_connections_dict({"b,o1": "s,o2"})
        ```
    """
    if not connections_conf:
        return {}
    attrs_by_src_inst: dict[str, dict[str, str | int | None]] = {}
    for port_src_string, port_dst_string in connections_conf.items():
        instance_src_name, port_src_name = port_src_string.split(",")
        instance_dst_name, port_dst_name = port_dst_string.split(",")
        instance_src_name, src_ia, src_ib = _parse_maybe_arrayed_instance(
            instance_src_name
        )
        instance_dst_name, dst_ia, dst_ib = _parse_maybe_arrayed_instance(
            instance_dst_name
        )
        attrs_by_src_inst[instance_src_name] = {
            "instance_src_name": instance_src_name,
            "port_src_name": port_src_name,
            "instance_dst_name": instance_dst_name,
            "port_dst_name": port_dst_name,
        }
        src_dict = attrs_by_src_inst[instance_src_name]
        if src_ia is not None:
            src_dict["src_ia"] = src_ia
            src_dict["src_ib"] = src_ib
        if dst_ia is not None:
            src_dict["dst_ia"] = dst_ia
            src_dict["dst_ib"] = dst_ib
    return attrs_by_src_inst


# The sample YAML strings and helper constants, copied verbatim from gdsfactory.

mirror = """
instances:
  a:
    component: bend_circular

placements:
  a:
    # rotation: 180
    mirror: True
    # mirror: False
"""

mirror_demo = """
name: mirror_demo
instances:
    mmi_long:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 5
placements:
    mmi_long:
        x: 0
        y: 0
        mirror: o1
        rotation: 0
"""

pad_array = """
name: pad_array
instances:
    pad_array:
      component: pad
      columns: 3
      column_pitch: 200

"""

port_array_electrical = """
instances:
  t:
    component: pad_array
    settings:
      port_orientation: 270
      columns: 10
      auto_rename_ports: True
  b:
    component: pad_array
    settings:
      port_orientation: 90
      columns: 10
      auto_rename_ports: True

placements:
  t:
    x: 500
    y: 900

routes:
  electrical:
    settings:
      start_straight_length: 150
      end_straight_length: 150
      cross_section: metal_routing
      allow_width_mismatch: True
      sort_ports: True
    links:
      t,e10-1: b,e1-10
"""

port_array_electrical2 = """
instances:
  t:
    component: pad
    settings:
      port_orientations:
        - 270
      port_orientation: null
      port_type: electrical
    array:
      columns: 3
      column_pitch: 150
  b:
    component: pad
    settings:
      port_orientations:
        - 90
      port_orientation: null
      port_type: electrical
    array:
      columns: 3
      column_pitch: 150

placements:
  t:
    x: 500
    y: 900

routes:
  electrical:
    settings:
      start_straight_length: 150
      end_straight_length: 150
      cross_section: metal_routing
      allow_width_mismatch: True
      sort_ports: True
    links:
      t<0-2.0>,e1: b<2-0.0>,e1
"""

port_array_optical = """
instances:
  a:
    component: nxn
  b:
    component: nxn

placements:
  b:
    x: 50
    y: 50
    rotation: 180
    # mirror: True
    mirror: False

routes:
  optical:
    settings:
        cross_section: strip
    links:
      a,o3-4: b,o4-3
"""

same_placement = """
name: yaml_anchor
instances:
    mzi1:
      component: mzi
    mzi2:
      component: mzi
"""

sample2 = """

name: sample_different_factory2

instances:
    tl:
      component: pad
    tr:
      component: pad

    mzi:
      component: mzi_phase_shifter_top_heater_metal

placements:
    mzi:
        ymax: tl,south
        dy: -100
    tl:
        x: mzi,west
        y: mzi,north
        dy: 100
    tr:
        x: mzi,west
        dx: 200
        y: mzi,north
        dy: 100

routes:
    electrical1:
        routing_strategy: route_bundle
        settings:
            separation: 20
            layer: [31, 0]
            width: 10

        links:
            mzi,e2: tr,e1

    electrical2:
        routing_strategy: route_bundle
        settings:
            separation: 20
            layer: [31, 0]
            width: 10

        links:
            mzi,e1: tl,e1


"""

sample_2x2_connections = """
name: connections_2x2_solution

instances:
    mmi_bottom:
      component: mmi2x2
      settings:
            length_mmi: 5
    mmi_top:
      component: mmi2x2
      settings:
            length_mmi: 10

placements:
    mmi_top:
        x: 100
        y: 100

routes:
    optical:
        links:
            mmi_bottom,o4: mmi_top,o1
            mmi_bottom,o3: mmi_top,o2

        settings:
            cross_section:
                cross_section: strip

"""

sample_add_gratings = """
name: sample_add_gratings
pdk: ubcpdk
instances:
  ring_te:
    component:
        component: add_fiber_array
        settings:
            component: ring_single

"""

sample_add_gratings_doe = """
name: sample_add_gratings_doe
pdk: ubcpdk
instances:
  ring_te:
    component:
        component: pack_doe
        settings:
            component: add_fiber_array
            settings:
                component: ring_single

"""

sample_all_angle = """
name: sample_all_angle

instances:
  s0:
    component: straight
    settings:
        length: 10
  b1:
    component: bend_euler_all_angle
    settings:
      radius: 10
      angle: 30
    virtual: True
  s1:
    component: straight
    settings:
      length: 10
connections:
  s1,o1: b1,o2
  s0,o2: b1,o1
"""

sample_array = """
name: sample_array

instances:
  sa1:
    component: straight
    settings:
      width: 2
    array:
        columns: 5
        column_pitch: 50
        rows: 4
        row_pitch: 10
  s2:
    component: straight

connections:
    s2,o2: sa1<2.3>,o1

routes:
    b1:
        links:
            sa1<3.0>,o2: sa1<4.0>,o1
            sa1<3.1>,o2: sa1<4.1>,o1
        settings:
            cross_section: strip

ports:
    o1: s2,o1
    o2: sa1<0.0>,o1
"""

sample_array_connect_error = """
name: sample_array_connect_error

instances:
  b1:
    component: bend_euler
    settings:
      radius: 20
  s1:
    component: straight
    settings:
      length: 10
    array:
      columns: 3
      rows: 1
      column_pitch: 100.0
      row_pitch: 0.0
connections:
  #s1<2.0>,o2: b1,o1
  b1,o1: s2<2.0>,o2
"""

sample_connections = """
name: sample_connections

instances:
    wgw:
      component: straight
      settings:
        length: 1
    wgn:
      component: straight
      settings:
        length: 0.5

connections:
    wgw,o1: wgn,o2
"""

sample_docstring = """
name: sample_docstring

instances:
    mmi_bot:
      component: mmi1x2
      settings:
        width_mmi: 5
        length_mmi: 11
    mmi_top:
      component: mmi1x2
      settings:
        width_mmi: 6
        length_mmi: 22

placements:
    mmi_top:
        port: o1
        x: 0
        y: 0
    mmi_bot:
        port: o1
        x: mmi_top,o2
        y: mmi_top,o2
        dx: 40
        dy: -40
routes:
    optical:
        links:
            mmi_top,o3: mmi_bot,o1
"""

sample_doe = """
name: mask

instances:
    mmi1x2_sweep:
       component: pack_doe
       settings:
         doe: mmi1x2
         do_permutations: True
         spacing: 100
         settings:
           length_mmi: [2, 100]
           width_mmi: [4, 10]
"""

sample_doe_function = """
name: mask_compact

instances:
  rings:
    component: pack_doe
    settings:
      doe: ring_single
      settings:
        radius: [30, 50, 20, 40]
        length_x: [1, 2, 3]
      do_permutations: True
      function:
        function: add_fiber_array
        settings:
            fanout_length: 200


  mzis:
    component: pack_doe_grid
    settings:
      doe: mzi
      settings:
        delta_length: [10, 100]
      do_permutations: True
      spacing: [10, 10]
      function: add_fiber_array

placements:
  rings:
    xmin: 50

  mzis:
    xmin: rings,east
"""

sample_mirror = """
name: sample_mirror
instances:
    mmi1:
      component: mmi1x2

    mmi2:
      component: mmi1x2

placements:
    mmi1:
        xmax: 0

    mmi2:
        xmin: mmi1,east
        mirror: True

"""

sample_mirror_simple = """
name: sample_mirror_simple

instances:
    s:
        component: straight

    b:
        component: bend_circular

placements:
    b:
        mirror: True
        port: o1

connections:
    b,o1: s,o2

"""

sample_mmis = """
name: sample_mmis

info:
    polarization: te
    wavelength: 1.55
    description: just a demo on adding metadata

instances:
    mmi_long:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 10
    mmi_short:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 5

placements:
    mmi_long:
        rotation: 180
        x: 100
        y: 100

routes:
    route_name1:
        links:
            mmi_short,o2: mmi_long,o1
        settings:
            cross_section: strip

ports:
    o1: mmi_short,o1
    o2: mmi_long,o2
    o3: mmi_long,o3
"""

sample_pdk = """

pdk: ubcpdk

info:
    polarization: te
    wavelength: 1.55
    description: mzi for ubcpdk


instances:
    yr:
      component: y_splitter
    yl:
      component: y_splitter

placements:
    yr:
        rotation: 180
        x: 100
        y: 100

routes:
    route_top:
        links:
            yl,opt2: yr,opt3
    route_bot:
        links:
            yl,opt3: yr,opt2
        routing_strategy: route_bundle


ports:
    o1: yl,opt1
    o2: yr,opt2
    o3: yr,opt3

"""

sample_pdk_mzi = """
name: mzi
pdk: ubcpdk

info:
    polarization: te
    wavelength: 1.55
    description: mzi for ubcpdk

instances:
    yr:
      component: y_splitter
    yl:
      component: y_splitter

placements:
    yr:
        rotation: 180
        x: 100
        y: 0

routes:
    route_top:
        links:
            yl,opt2: yr,opt3
    route_bot:
        links:
            yl,opt3: yr,opt2
        routing_strategy: route_bundle
        settings:
          steps: [dx: 30, dy: -40, dx: 20]

ports:
    o1: yl,opt1
    o2: yr,opt2
    o3: yr,opt3

"""

sample_pdk_mzi_lattice = """
name: lattice_filter
pdk: ubcpdk

instances:
    mzi1:
      component: mzi.icyaml

    mzi2:
      component: mzi.icyaml

"""

sample_pdk_mzi_settings = """
name: mzi

pdk: ubcpdk

settings:
   dy: -70

info:
    polarization: te
    wavelength: 1.55
    description: mzi for ubcpdk

instances:
    yr:
      component: ebeam_y_1550
    yl:
      component: ebeam_y_1550

placements:
    yr:
        rotation: 180
        x: 100
        y: 0

routes:
    route_top:
        links:
            yl,opt2: yr,opt3
        settings:
            cross_section: strip
    route_bot:
        links:
            yl,opt3: yr,opt2
        routing_strategy: route_bundle
        settings:
          steps: [dx: 30, dy: '${settings.y}', dx: 20]
          cross_section: strip


ports:
    o1: yl,opt1
    o2: yr,opt1
"""

sample_rotation = """
name: sample_rotation

instances:
  r1:
    component: rectangle
    settings:
        size: [4, 2]
  r2:
    component: rectangle
    settings:
        size: [2, 4]

placements:
    r1:
        xmin: 0
        ymin: 0
    r2:
        rotation: -90
        xmin: r1,east
        ymin: 0

"""

sample_rotation_hacky = """
name: sample_rotation

instances:
  r1:
    component: rectangle
    settings:
        size: [4, 2]
  r2:
    component: rectangle
    settings:
        size: [2, 4]

placements:
    r1:
        xmin: 0
        ymin: 0
    r2:
        rotation: 90
        xmin: r1,west
        ymin: 0

"""

sample_route_bundle_electrical = """
name: sample_route_bundle_electrical

instances:
  pad1:
    component: pad
    settings:
      layer: metal1
  pad2:
    component: pad
    settings: {}
  pad3:
    component: pad
    settings: {}
  pad4:
    component: pad
    settings: {}
  via:
    component: via1
    settings: {}
connections: {}
routes:
  bundle1:
    links:
      pad1,e3: pad2,e1
    routing_strategy: route_bundle_electrical
    settings:
      auto_taper: false
      allow_layer_mismatch: false
  bundle3:
    links:
      pad3,e3: pad4,e1
    routing_strategy: route_bundle_electrical
    settings:
      auto_taper: false
nets: []
ports: {}
placements:
  pad1:
    x: 0
    y: 0
    dx: 437.67
    dy: 26.62
    rotation: 0
    mirror: false
  pad2:
    dx: -74.566
    dy: 328.078
    rotation: 0
    mirror: false
  pad3:
    x: 0
    y: 0
    dx: 4.157782554626465
    dy: -99.9135284423828
  pad4:
    x: 0
    y: 0
    dx: 632.702
    dy: 352.855
    rotation: 0
    mirror: false
  via:
    x: 100
    y: 230
    dx: 0
    dy: 0
"""

sample_width_missmatch = """
name: sample_width_missmatch

instances:
  b1:
    component: bend_euler
    settings:
      width: 2
  s1:
    component: straight
    settings:
      length: 10
connections:
  b1,o1: s1,o2
"""

sample_yaml_xmin = """
name: mask_compact

instances:
    mmi1x2_sweep_pack:
       component: pack_doe
       settings:
         doe: mmi1x2
         settings:
             length_mmi: [2, 100]
             width_mmi: [4, 10]
         do_permutations: True
         spacing: 100
         function: add_fiber_array

    mzi_sweep:
       component: pack_doe
       settings:
         doe: mzi
         settings:
            delta_length: [10, 100]
         do_permutations: True
         spacing: 100
         function: add_fiber_array

placements:
    mmi1x2_sweep_pack:
        xmin: -10

    mzi_sweep:
        xmin: mmi1x2_sweep_pack,east

"""

yaml_anchor = """
name: yaml_anchor
instances:
    mmi_long:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 10
    mmi_short:
      component: mmi1x2
      settings:
        width_mmi: 4.5
        length_mmi: 5

placements:
    mmi_short:
        port: o3
        x: 0
        y: 0
    mmi_long:
        port: o1
        x: mmi_short,east
        y: mmi_short,north
        dx : 10
        dy: 10
"""


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)
