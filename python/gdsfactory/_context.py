"""Static technology selection and the immutable process of an outermost build."""

from __future__ import annotations

import contextvars
import functools
import importlib.util
import os
import sys
import typing
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypedDict

import gdsfactory._session as _session_module
from gdsfactory import _gdsf
from gdsfactory._session import _store

if TYPE_CHECKING:
    from gdsfactory.pdk import Technology

_TECHNOLOGY_CLS: type | None = None


def _technology_class() -> type:
    global _TECHNOLOGY_CLS
    cls = _TECHNOLOGY_CLS
    if cls is None:
        from gdsfactory.pdk import Technology

        cls = _TECHNOLOGY_CLS = Technology
    return cls


__all__ = [
    "context_id",
    "context_id_of_module",
    "current_context",
    "current_library",
    "current_module",
    "current_package",
    "current_technology",
    "current_project",
    "enter",
    "gdsf_project",
    "layers",
    "leave",
    "project_root_of_file",
    "project_root_of_module",
]

#: The `gdsfactory` package's own directory: a frame inside it is the library, never a
#: build's own code.
_GDSF_DIR = os.path.dirname(os.path.abspath(__file__))


def _path_key(path: str) -> str:
    """A path in the form the host compares it: Windows is case-insensitive."""
    return os.path.normcase(os.path.abspath(path))


#: The context the build runs in, entered once by the outermost cell wrapper
#: (project root, declaring module, library). All three are selected once:
#: loading a child module cannot move the build into that module's namespace.
_Build = tuple[str, str | None, "_Selection"]
_BUILD: contextvars.ContextVar[_Build | None] = contextvars.ContextVar(
    "gdsf_build_context", default=None
)


def _factory_origin() -> str:
    """The same scope for first lookup and transitive cache validation.

    A tech-inheriting design uses its selected library. Without a project
    technology the generic store may serve several distinct project modules;
    use the outermost module, not the SDK helper currently executing.
    """
    active = _BUILD.get()
    if active is not None:
        library = active[2].owner
        return library if library != "gdsfactory" else active[1] or ""
    library = current_library()
    return library if library != "gdsfactory" else current_module() or ""


_ContextToken = contextvars.Token[_Build | None]


@functools.cache
def gdsf_project() -> str:
    """gdsfactory10's own project: the `pyproject.toml` root above the `gdsfactory` package.

    A build that names no project resolves here — a script, a notebook, the
    ported test suite — which is what `get_active_pdk()` used to answer, only
    without a global and without a side effect.

    The walk stops at the install environment: a `gdsfactory` wheel installed into a
    project's own `.venv` sits under that project's `pyproject.toml`, and
    crossing the boundary would mistake the **consuming** project for gdsfactory10's
    own — pinning every one of its modules to gdsfactory10's generic process.
    """
    return _nearest_pyproject(_GDSF_DIR, _install_prefix()) or _GDSF_DIR


def _install_prefix() -> str | None:
    """The install environment `_GDSF_DIR` lives in, if any: the directory the
    walk above the `gdsfactory` package must not leave (a venv's `sys.prefix`, else
    the system `sys.base_prefix`).

    `None` for gdsfactory10 imported from a source checkout (an editable or path
    install), which is not under any environment prefix.
    """
    for prefix in (
        sys.prefix,
        getattr(sys, "base_prefix", sys.prefix),
        getattr(sys, "exec_prefix", sys.prefix),
    ):
        prefix = os.path.abspath(prefix)
        if _path_key(_GDSF_DIR) == _path_key(prefix) or _path_key(_GDSF_DIR).startswith(
            _path_key(prefix) + os.sep
        ):
            return prefix
    return None


def _nearest_pyproject(directory: str, stop: str | None = None) -> str | None:
    """The nearest `pyproject.toml` at or above `directory`, if any.

    `stop` is a directory not to walk above: the walk still checks it, but does
    not continue past it. The directory is **canonicalized**, so a symlinked
    project resolves the same as the scan.
    """
    directory = os.path.realpath(directory)
    stop = os.path.realpath(stop) if stop is not None else None
    while True:
        if os.path.exists(os.path.join(directory, "pyproject.toml")):
            return directory
        parent = os.path.dirname(directory)
        if parent == directory or (
            stop is not None and _path_key(directory) == _path_key(stop)
        ):
            return None
        directory = parent


_SITE_PACKAGES_ROOTS: dict[str, str | None] = {}


def _site_packages_root(file: str) -> str | None:
    """If `file` lives inside a `site-packages` directory, return that
    `site-packages` root so package walks stay inside the installed distribution
    rather than crossing into a consuming project's `pyproject.toml`."""
    path = os.path.abspath(file)
    if path in _SITE_PACKAGES_ROOTS:
        return _SITE_PACKAGES_ROOTS[path]
    marker = f"{os.sep}site-packages{os.sep}"
    idx = os.path.normcase(path).rfind(marker)
    root = path[: idx + len(marker) - 1] if idx != -1 else None
    _SITE_PACKAGES_ROOTS[path] = root
    return root


def project_root_of_file(file: str) -> str:
    """The Python project a file belongs to."""
    sp = _site_packages_root(file)
    if sp is not None:
        return sp
    return _nearest_pyproject(os.path.dirname(os.path.abspath(file))) or gdsf_project()


def project_root_of_module(module_name: str) -> str:
    """The project the module `module_name` belongs to, by its file."""
    module = sys.modules.get(module_name)
    file = getattr(module, "__file__", None)
    return project_root_of_file(file) if file else gdsf_project()


def _is_gdsf(file: str) -> bool:
    return _path_key(file).startswith(_path_key(_GDSF_DIR) + os.sep)


def _is_dependency(file: str) -> bool:
    """A frame in the standard library or an installed package is not a
    project's own code: gdsfactory10 is the library, and neither is the build."""
    path = _path_key(file)
    for prefix in {
        sys.prefix,
        sys.base_prefix,
        getattr(sys, "exec_prefix", sys.prefix),
    }:
        if prefix and path.startswith(_path_key(prefix) + os.sep):
            return True
    return f"{os.sep}site-packages{os.sep}" in path


def _frame_context() -> tuple[str, str] | None:
    """The project and module of the innermost stack frame that is a build's own
    code.

    A library frame is skipped, so a project calling gdsfactory10's library, and the
    library calling a layer name, still resolves in the project.
    """
    frame = sys._getframe(1)
    while frame is not None:
        file = frame.f_globals.get("__file__") or frame.f_code.co_filename
        if file and not _is_gdsf(file) and not _is_dependency(file):
            module = frame.f_globals.get("__name__") or ""
            return project_root_of_file(file), module
        frame = frame.f_back
    return None


def current_project() -> str:
    """The project the current build resolves names in."""
    entered = _BUILD.get()
    if entered is not None:
        return entered[0]
    frame = _frame_context()
    if frame is not None:
        return frame[0]
    return gdsf_project()


def current_module() -> str | None:
    """The module **declaring** the artifact the current build is in.

    The fallback for when no build has entered a context is the innermost frame
    that is a build's own code, so a layer resolved from a library cell called by
    a project script still names that script's module.
    """
    entered = _BUILD.get()
    if entered is not None:
        return entered[1]
    frame = _frame_context()
    return frame[1] if frame is not None else None


def _active_workspace_project_root() -> str | None:
    """The open project root whose `.gdsf/stores/` hosts library stores."""
    if _session_module._PROJECT_ROOT:
        return _session_module._PROJECT_ROOT
    return _gdsf.pyproject_root(os.path.join(os.getcwd(), "__init__.py"))


class _Selection(typing.NamedTuple):
    owner: str
    declaration: str
    tech: Technology


def _import_root(top: str) -> str | None:
    """Locate only a top-level package. Dotted find_spec runs initializers."""
    if top in sys.stdlib_module_names or top in {
        "numpy",
        "scipy",
        "matplotlib",
        "pydantic",
        "pytest",
    }:
        return None
    module = sys.modules.get(top)
    if module is None:
        spec = importlib.util.find_spec(top)
        if spec is None:
            return None
        locations = spec.submodule_search_locations
        file = spec.origin
    else:
        locations = vars(module).get("__path__")
        file = vars(module).get("__file__")
    if locations:
        return os.path.dirname(os.path.abspath(next(iter(locations))))
    if file and file.endswith(".py"):
        return os.path.dirname(os.path.abspath(file))
    return None


_GENERIC: _Selection | None = None


def _generic() -> _Selection:
    global _GENERIC
    selection = _GENERIC
    if selection is not None:
        gpdk = sys.modules.get("gdsfactory.gpdk")
        tech_module = sys.modules.get("gdsfactory.gpdk.tech")
        if gpdk is not None and tech_module is not None:
            if "TECH" in gpdk.__dict__:
                current = gpdk.__dict__["TECH"]
            else:
                current = tech_module.__dict__.get("TECH")
            if current is selection.tech:
                return selection
    from gdsfactory.gpdk import TECH

    selection = _Selection("gdsfactory", "gdsfactory.gpdk.tech", TECH)
    _GENERIC = selection
    return selection


def _resolve(module: str | None, *, required: bool = False) -> _Selection:
    if module == "gdsfactory" or (module and module.startswith("gdsfactory.")):
        return _generic()
    resolved = (
        _gdsf.resolve_technology(module, _import_root)
        if module and module != "__main__"
        else None
    )
    if resolved is None:
        if required:
            raise ValueError(f"No TECH declaration for {module!r}")
        return _generic()
    owner, declaration = resolved
    if owner == "gdsfactory":
        return _generic()
    if declaration not in sys.modules:
        # Static discovery can see a new file before FileFinder's cached
        # directory timestamp changes. Refresh before executing it, not on
        # failure: an exception inside the declaration must never be retried.
        importlib.invalidate_caches()
    namespace = importlib.import_module(declaration)
    # A declaration need not contain a factory. Track its source as well so
    # a long-lived host refreshes it (and its imports) on the next realization.
    if namespace.__file__:
        from gdsfactory._fingerprints import _declared_files, _fingerprint

        filename = os.path.abspath(namespace.__file__)
        if filename not in _declared_files:
            fingerprint = _fingerprint(filename, declaration)
            if fingerprint is not None:
                _declared_files[filename] = fingerprint
    value = vars(namespace).get("TECH")
    if not isinstance(value, _technology_class()):
        raise TypeError(
            f"{declaration}.TECH must be a gf.Technology, got {type(value).__name__}"
        )
    return _Selection(owner, declaration, value)


def _explicit(tech: Technology) -> _Selection:
    if not isinstance(tech, _technology_class()):
        raise TypeError("tech must be a gf.Technology")
    if tech is _generic().tech:
        return _generic()
    # This is an explicit argument, never a search for the 'active' kit.
    # Loaded package exports give the static resolver an entry point even
    # when the caller imported TECH under a different name.
    for name, module in sys.modules.copy().items():
        if (
            module is not None
            and name != "__main__"
            and vars(module).get("TECH") is tech
        ):
            selected = _resolve(name)
            if selected.tech is tech:
                return selected
    import hashlib

    key = hashlib.sha256(repr((tech.dbu, _process_entries(tech))).encode()).hexdigest()
    return _Selection("inline-" + key[:24], "", tech)


def _selection() -> _Selection:
    active = _BUILD.get()
    return active[2] if active else _resolve(current_module())


def current_technology() -> Technology:
    return _selection().tech


def current_library() -> str:
    return _selection().owner


def default_library(root: str) -> str:
    return _resolve(_package_of(root)).owner


def enter(
    module_name: str | None = None,
    *,
    tech: Technology | None = None,
    library: str | None = None,
    switch_store: bool = True,
) -> _ContextToken | None:
    """Choose once, before evaluating defaults or looking for a cached artifact."""
    if _BUILD.get() is not None:
        return None
    if tech is not None and library is not None:
        raise ValueError("choose tech or library, not both")
    if tech is not None:
        selected = _explicit(tech)
    elif library is not None:
        selected = _resolve(library, required=True)
        module_name = library
    else:
        selected = _resolve(module_name)
    root = project_root_of_module(module_name) if module_name else current_project()
    build_token = _BUILD.set((root, module_name, selected))
    try:
        _gdsf.set_grid(selected.tech.dbu)
        if switch_store:
            force = tech is not None or library is not None
            pinned = _session_module._PINNED_STORE is not None and not force
            _session_module._bind_build_store(
                selected.owner,
                None if pinned else _active_workspace_project_root(),
                force=force,
            )
        return build_token
    except BaseException:
        _BUILD.reset(build_token)
        _gdsf.clear_build_session()
        raise


def leave(token: _ContextToken | None) -> None:
    if token is not None:
        _BUILD.reset(token)
        _gdsf.clear_build_session()


def current_context() -> str | None:
    return _selection().declaration or None


def context_id_of_module(module_name: str) -> int:
    return _declare(_selection() if _BUILD.get() else _resolve(module_name))


def context_id(session: _gdsf.Session | None = None) -> int:
    return _declare(_selection(), session)


def compose_context(root: str) -> int:
    return (
        context_id()
        if _BUILD.get()
        else context_id_of_module(_package_of(root) or current_module() or "")
    )


class _LayerMapData(TypedDict):
    name: str
    layers: dict[str, list[int]]


def _layer_map_dict(layers: _gdsf.LayerMap) -> _LayerMapData:
    """A `LayerMap` as the interchange the store holds: name and pairs."""
    return {
        "name": getattr(layers, "name", ""),
        "layers": {key: list(value) for key, value in layers.items()},
    }


def _process_data(value: object) -> object:
    """A structure's value as JSON data.

    Every structure is content-addressed, so its bytes must be the same in
    every process. A value is **data** now — a `LayerMap`/`LayerStack`/
    `LayerViews`/`Material` has `to_dict`, a dataclass its fields, a dict is
    itself — so a value `json` cannot hold is a bug, named loudly by
    `json.dumps` rather than silently stringified into a memory address.

    """
    import dataclasses

    if isinstance(value, _gdsf.LayerValue):
        return [value[0], value[1]]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _process_data(to_dict())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _process_data(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _process_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_process_data(item) for item in value]
    return value


@functools.cache
def _process_entries(tech: Technology) -> list[tuple[str, str]]:
    """Separate native revisions for each independently consumed structure."""
    import json

    def encode(value: object) -> str:
        return json.dumps(_process_data(value), sort_keys=True, allow_nan=False)

    entries = [("layer_map", encode(_layer_map_dict(tech._layer_map())))]
    stack = tech.layer_stack
    if stack is not None:
        entries.append(("layer_stack", encode({"layers": stack.to_dict()})))
    for kind, value in (
        ("layer_views", tech.layer_views),
        ("material_library", tech.material_library),
        ("constants", tech.constants),
        ("materials", tech.materials),
        ("routing_strategies", tech.routing_strategies),
    ):
        if value is not None:
            entries.append((kind, encode(value)))
    entries.append(
        (
            "policy",
            encode(
                {
                    "dbu": tech.dbu,
                    "connectivity": tech.connectivity,
                    "layer_transitions": sorted(
                        tech.layer_transitions.items(), key=lambda item: encode(item[0])
                    ),
                    "port_cross_sections": sorted(tech.port_cross_sections.items()),
                }
            ),
        )
    )
    return entries


_LAST_DECLARED: tuple[object, str, object, int] | None = None


class _DeclaredContexts(dict):
    def __call__(self) -> dict:
        return self

    def cache_clear(self) -> None:
        self.clear()
        global _LAST_DECLARED
        _LAST_DECLARED = None


_declared_contexts = _DeclaredContexts()


def _declare(selected: _Selection, session: _gdsf.Session | None = None) -> int:
    global _LAST_DECLARED
    if session is None:
        session = _store()
    owner = selected.owner
    tech = selected.tech
    last = _LAST_DECLARED
    if last is not None and last[0] is session and last[1] == owner and last[2] is tech:
        return last[3]
    cache = _declared_contexts
    active = cache.get(session.path)
    if (
        active is None
        or active[0] is not session
        or active[1][0] != owner
        or active[1][1] is not tech
    ):
        active = (
            session,
            (owner, tech),
            session.declare_context(owner, _process_entries(tech)),
        )
        cache[session.path] = active
    _LAST_DECLARED = (session, owner, tech, active[2])
    return active[2]


@functools.cache
def _package_of(root: str) -> str:
    """A project's top-level **importable** package, or `""`.

    The resolution lives in `gdsf-project` (`package_of`), which owns project
    shape and already reads `pyproject.toml`: the packages the project declares
    it ships, the first that resolves, else the first top-level package
    directory. A distribution `[project] name` is **not** used — `my-pdk`
    distributes the package `my_pdk` and is not an import name — and `""` sends
    the build to the generic PDK.

    """
    return _gdsf.project_package(root) or ""


def current_package() -> str:
    """The current project's top-level package name, or `""`."""
    root = current_project()
    if root == gdsf_project():
        return ""
    return _package_of(root)


def layers() -> _gdsf.LayerMap:
    return current_technology()._layer_map()


def _component_technology(tech: Technology | None) -> Technology:
    if tech is None:
        return current_technology()
    if not isinstance(tech, _technology_class()):
        raise TypeError("tech must be a gf.Technology")
    if _BUILD.get() and tech is not current_technology():
        raise ValueError("a component cannot switch technology during a build")
    return tech


def _restore_technology(entries: dict[str, str]) -> Technology:
    """Rebuild from native process entries, without importing the author's kit."""
    import json

    from gdsfactory.technology import MaterialLibrary

    Technology = _technology_class()

    def pair(value: object) -> tuple[int, int]:
        if isinstance(value, list) and len(value) == 2:
            a, b = value
            if isinstance(a, int) and isinstance(b, int):
                return a, b
        raise ValueError(f"invalid stored layer pair: {value!r}")

    def key(
        value: object,
    ) -> str | tuple[int, int] | tuple[tuple[int, int], tuple[int, int]]:
        if isinstance(value, str):
            return value
        if isinstance(value, list) and len(value) == 2 and isinstance(value[0], list):
            return pair(value[0]), pair(value[1])
        return pair(value)

    layers = json.loads(entries["layer_map"])
    policy = json.loads(entries["policy"])
    return Technology(
        layers=_gdsf.LayerMap(
            layers["name"], **{k: tuple(v) for k, v in layers["layers"].items()}
        ),
        dbu=policy["dbu"],
        connectivity=policy["connectivity"],
        layer_transitions={key(k): v for k, v in policy["layer_transitions"]},
        port_cross_sections={pair(k): v for k, v in policy["port_cross_sections"]},
        constants=json.loads(entries.get("constants", "null")),
        layer_stack=_gdsf.LayerStack.from_json(entries["layer_stack"])
        if "layer_stack" in entries
        else None,
        layer_views=_gdsf.LayerViews.from_json(entries["layer_views"])
        if "layer_views" in entries
        else None,
        material_library=MaterialLibrary.from_dict(
            json.loads(entries["material_library"])
        )
        if "material_library" in entries
        else None,
        materials={
            name: _gdsf.Material(**data)
            for name, data in json.loads(entries["materials"]).items()
        },
        routing_strategies=json.loads(entries["routing_strategies"]),
    )


def _register_provider() -> None:
    """Hand the extension the current build's context id: the one callable it asks, because the context is derived here,
    from the entered build or the calling frame.

    """
    _gdsf.set_context_provider(
        _factory_origin, _component_technology, _restore_technology
    )


_register_provider()
