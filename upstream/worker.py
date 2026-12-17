#!/usr/bin/env python3
"""The gdsfactory9 reference oracle.

Runs **inside the gdsfactory9 environment** (`upstream/.venv`, `just upstream-venv`) and
is launched as a subprocess by `upstream/upstream.py`. It is never imported into
the SDK process: after the import-root rename both SDKs are `gdsfactory`, so
they cannot share one interpreter.

One request on stdin, one result on stdout:

    {"factory": "gdsfactory.components.straight", "params": {"length": 10}}
    -> {"version": "...", "gds": "<path>", "ports": [...], "bbox": [...],
        "netlist": {...}, "info": {...}}

`factory` is a dotted `module.attr`; the worker imports it, activates the
generic PDK, builds the component with `params`, writes its GDS into the
request's output directory (or a temporary one) and reports the bundle. The
SDK side builds the same factory name from its own package and compares the two
bundles (GDS by XOR, ports/netlists as data).
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import json
import pathlib
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, TypeGuard

if TYPE_CHECKING:
    import types


# The oracle runs against gdsfactory9, not the SDK on the checker's import path.
class _Port(Protocol):
    name: str
    center: tuple[float, float]
    orientation: float
    width: float


class _Bounds(Protocol):
    left: float
    bottom: float
    right: float
    top: float


def _has_edges(value: object) -> TypeGuard[_Bounds]:
    return hasattr(value, "left")


class _Component(Protocol):
    ports: Iterable[_Port]
    info: Mapping[str, object]
    bbox: _Bounds | Sequence[Sequence[float]] | Callable[[], _Bounds]

    def write_gds(self, path: str, /) -> pathlib.Path: ...
    def get_netlist(self) -> dict[str, object]: ...


class _BuildRequest(TypedDict):
    factory: str
    name: NotRequired[str]
    out_dir: NotRequired[str]
    params: NotRequired[dict[str, object]]


class _PortRecord(TypedDict):
    name: str
    center: list[float]
    orientation: float
    width: float
    layer: NotRequired[str]
    port_type: NotRequired[str]


def _resolve(factory: str) -> Callable[..., _Component]:
    module_name, _, attr = factory.rpartition(".")
    if not module_name:
        raise ValueError(f"factory must be a dotted `module.attr`, got {factory!r}")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _required(value: Callable[..., object]) -> list[str]:
    """The parameters `value` requires (no default)."""
    import inspect

    try:
        parameters = inspect.signature(value).parameters.values()
    except (TypeError, ValueError):
        return []
    return [
        p.name
        for p in parameters
        if p.default is inspect.Parameter.empty
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]


def _factories(gf: types.ModuleType) -> dict[str, tuple[str, Callable[..., object]]]:
    """Each gdsfactory9 cell factory by name: `(dotted path, callable)`.

    A `gdsfactory.components` export wins. A cell gdsfactory9 defines but does not
    export (`coupler_bent_half` in `couplers/coupler_bent.py`) is found in its
    module; a private helper (`_bendu_double`) answers to its bare name when no
    public cell has it, since gdsfactory10 exports such helpers as cells.
    """
    import inspect
    import pkgutil

    def usable(name: str, value: object) -> bool:
        return (
            callable(value) and not inspect.isclass(value) and not name.startswith("__")
        )

    found = {
        name: (f"gdsfactory.components.{name}", value)
        for name, value in sorted(vars(gf.components).items())
        if usable(name, value) and not name.startswith("_")
    }
    private = {}
    for info in pkgutil.walk_packages(gf.components.__path__, "gdsfactory.components."):
        try:
            module = importlib.import_module(info.name)
        except Exception:  # a module gdsfactory9 cannot import has no cells
            continue
        for name, value in sorted(vars(module).items()):
            if (
                not usable(name, value)
                or getattr(value, "__module__", info.name) != info.name
                and not hasattr(value, "func")
            ):
                continue
            if name.startswith("_"):
                private.setdefault(name.lstrip("_"), (f"{info.name}.{name}", value))
            else:
                found.setdefault(name, (f"{info.name}.{name}", value))
    for name, entry in private.items():
        found.setdefault(name, entry)
    return found


def _resolve_components(value: object) -> object:
    """Build every `{"__gdsf_component__": name}` in `value`, at any depth."""
    import gdsfactory as gf

    if isinstance(value, dict):
        if set(value) == {"__gdsf_component__"}:
            return gf.get_component(value["__gdsf_component__"])
        return {k: _resolve_components(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_components(v) for v in value]
    return value


def _ports(component: _Component) -> list[_PortRecord]:
    ports: list[_PortRecord] = []
    for port in component.ports:
        entry: _PortRecord = {
            "name": port.name,
            "center": [float(port.center[0]), float(port.center[1])],
            "orientation": float(port.orientation),
            "width": float(port.width),
        }
        layer = getattr(port, "layer", None)
        if layer is not None:
            entry["layer"] = str(layer)
        port_type = getattr(port, "port_type", None)
        if port_type is not None:
            entry["port_type"] = str(port_type)
        ports.append(entry)
    ports.sort(key=lambda p: p["name"])
    return ports


def _info(component: _Component) -> dict[str, object]:
    try:
        return dict(component.info)
    except Exception:
        return {}


def main() -> int:
    request = json.load(sys.stdin)

    if request.get("list"):
        import inspect

        import gdsfactory as gf

        names = sorted(
            name
            for name, value in vars(gf.components).items()
            if callable(value)
            and not inspect.isclass(value)
            and not name.startswith("_")
        )
        json.dump({"components": names}, sys.stdout)
        sys.stdout.write("\n")
        return 0

    if request.get("signatures"):
        # Each gdsfactory9 cell factory, its dotted path and the parameters it
        # requires (no default), so the SDK side can tell a cell gdsfactory9 lacks
        # from one it cannot build bare, without importing gdsfactory9 itself.
        import gdsfactory as gf

        factories = _factories(gf)
        signatures = {name: _required(value) for name, (_, value) in factories.items()}
        paths = {name: path for name, (path, _) in factories.items()}
        json.dump({"signatures": signatures, "factories": paths}, sys.stdout)
        sys.stdout.write("\n")
        return 0

    if "exec" in request:
        # Run one notebook cell's gdsfactory9 half in a fresh namespace and return
        # its last expression as JSON. The comparison notebooks are written for
        # a single kernel; this is how they obtain the gdsfactory9 half now that
        # both SDKs are `gdsfactory`.
        import gdsfactory as gf

        try:
            vars(gf.gpdk)["PDK"].activate()
        except Exception:
            try:
                vars(gf.gpdk)["get_generic_pdk"]().activate()
            except Exception:
                pass
        work = pathlib.Path(
            request.get("work") or tempfile.mkdtemp(prefix="gdsf-upstream-")
        )
        work.mkdir(parents=True, exist_ok=True)
        namespace: dict = {"__name__": "__main__", "gf": gf, "WORK": work}
        tree = ast.parse(request["exec"])
        body = tree.body
        value = None
        if body and isinstance(body[-1], ast.Expr):
            head, last = body[:-1], body[-1]
            if head:
                exec(
                    compile(ast.Module(head, []), "<upstream-cell>", "exec"), namespace
                )
            value = eval(
                compile(ast.Expression(last.value), "<upstream-cell>", "eval"),
                namespace,
            )
        else:
            exec(compile(tree, "<upstream-cell>", "exec"), namespace)
        json.dump({"result": json.loads(json.dumps(value, default=str))}, sys.stdout)
        sys.stdout.write("\n")
        return 0

    gf = _boot_gdsfactory()
    result = _build_one(gf, request)
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _boot_gdsfactory() -> types.ModuleType:
    import gdsfactory as gf
    import kfactory as kf

    kf.config.write_kfactory_settings = False
    # The generic PDK is gdsfactory9's standing process; activate it like the
    # comparison scripts do.
    try:
        vars(gf.gpdk)["PDK"].activate()
    except Exception:
        try:
            vars(gf.gpdk)["get_generic_pdk"]().activate()
        except Exception:
            pass
    return gf


def _build_one(gf: types.ModuleType, request: _BuildRequest) -> dict[str, object]:
    out_dir = pathlib.Path(
        request.get("out_dir") or tempfile.mkdtemp(prefix="gdsf-upstream-")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    factory = _resolve(request["factory"])
    params = {
        key: _resolve_components(value)
        for key, value in request.get("params", {}).items()
    }
    component = factory(**params)

    gds = out_dir / f"{request.get('name', 'cell')}.gds"
    component.write_gds(str(gds))

    netlist = None
    try:
        netlist = component.get_netlist()
    except Exception:
        netlist = None

    bbox_obj = component.bbox() if callable(component.bbox) else component.bbox
    if _has_edges(bbox_obj):
        bbox = [
            [float(bbox_obj.left), float(bbox_obj.bottom)],
            [float(bbox_obj.right), float(bbox_obj.top)],
        ]
    elif isinstance(bbox_obj, Sequence):
        bbox = [list(map(float, bbox_obj[0])), list(map(float, bbox_obj[1]))]

    else:
        raise TypeError(f"unrecognized bounding box: {bbox_obj!r}")
    return {
        "version": getattr(gf, "__version__", "unknown"),
        "gds": str(gds),
        "ports": _ports(component),
        "bbox": bbox,
        "netlist": netlist,
        "info": _info(component),
        "all_angle": "ComponentAllAngle" in type(component).__name__,
    }


def _serve() -> int:
    """Persistent NDJSON loop: import upstream once and handle build requests."""
    with contextlib.redirect_stdout(sys.stderr):
        gf = _boot_gdsfactory()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                result = _build_one(gf, request)
            reply = {"ok": result}
        except Exception:  # traceback returned to caller
            reply = {"error": traceback.format_exc()}
        json.dump(reply, sys.stdout)
        sys.stdout.write("\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(_serve() if "--serve" in sys.argv[1:] else main())
    except Exception:  # the traceback is the diagnostic
        traceback.print_exc()
        raise SystemExit(1)
