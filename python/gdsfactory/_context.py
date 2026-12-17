"""The build's context: the process a build resolves names in.

A **build** has one context, and it is a Python **process**: the project found
by walking up from the file that starts the build to the nearest
`pyproject.toml`, falling back to gdsfactory10's own project, narrowed to the **flavor**
of the module declaring the artifact — a PDK project may ship several (cspdk's
`si220`, `si500`, ...), each its own layer map, so `cspdk.si220.cells.mzi`
resolves in `cspdk.si220` rather than in whichever flavor's map is shallowest
project-wide. Names — a layer, a cross-section, a cell — resolve
in it, and nothing escapes it inside a build: a library cell called from a
foundry project builds *that* project's children, layers and profiles rather
than mixing in its own.


So resolution has three answers, and only three:

- a **name** resolves in the context project;
- an **FQN** selects a factory (an identity), never a process: the cell it names
  still resolves everything it references in the context;
- an **object** (a profile, a `(layer, datatype)` pair, a component) is already
  resolved and carries no scope at all.

The context is entered once, by the outermost `@cell`/`@xsection` wrapper of a
build, and carried in a `contextvars.ContextVar` — never a module global, so
concurrent builds in one process (a host application's, an agent's) do not race. Before any
wrapper is entered, the context is derived from the innermost stack frame that
is neither gdsfactory10's own code nor an installed dependency: a library's frame is
skipped, so a script calling gdsfactory10's library resolves in the script's project.

The project's own resources are looked up without a registry:

- its **layer map** is a `LayerMap` (or a plain `layers.py`-style `LAYERS` dict)
  in one of the modules of its package — the nearest declaring module up the
  declaring module's package ancestry for a flavor, `demo.layers`,
  `cspdk.si220.layers` — else gdsfactory10's generic map;
- its **cells and cross-sections** are its declarations in the store, filtered
  by its package;
- its **routing bend** is the `DEFAULT_BEND` its package declares, looked up the
  same way, so a project changes the bend its routers place without a call that
  has to run before a build on the right thread;
- its **stack, views and constants** are gdsfactory10's generic ones until a project
  declares its own.

"""

from __future__ import annotations

import contextvars
import functools
import os
import sys
import typing
from typing import TYPE_CHECKING, TypedDict

from gdsfactory import _gdsf
from gdsfactory._session import _store

if TYPE_CHECKING:
    import types

    from gdsfactory.pdk import Pdk


__all__ = [
    "context_id",
    "context_id_of_module",
    "current_context",
    "current_library",
    "current_module",
    "current_package",
    "current_pdk",
    "current_project",
    "declared_bend",
    "enter",
    "enter_library",
    "gdsf_project",
    "layers",
    "leave",
    "project_root_of_file",
    "project_root_of_module",
]

#: The `gdsfactory` package's own directory: a frame inside it is the library, never a
#: build's own code.
_GDSF_DIR = os.path.dirname(os.path.abspath(__file__))

#: The context the build runs in, entered once by the outermost cell wrapper
#: (project root, declaring module, library). All three are selected once:
#: loading a child module cannot move the build into that module's namespace.
_Build = tuple[str, str | None, str]
_BUILD: contextvars.ContextVar[_Build | None] = contextvars.ContextVar(
    "gdsf_build_context", default=None
)


def _factory_origin() -> str:
    """The same scope for first lookup and transitive cache validation.

    A tech-inheriting design uses its selected library. Without a project
    technology the generic store may serve several distinct project modules;
    use the outermost module, not the SDK helper currently executing.
    """
    library = current_library()
    return library if library != "gdsfactory" else current_module() or ""


_ContextToken = tuple[
    contextvars.Token[_Build | None],
    tuple[_gdsf.Session | None, str | None, str | None, str | None] | None,
]
_T = typing.TypeVar("_T")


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
        if _GDSF_DIR == prefix or _GDSF_DIR.startswith(prefix + os.sep):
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
        if parent == directory or directory == stop:
            return None
        directory = parent


def _site_packages_root(file: str) -> str | None:
    """If `file` lives inside a `site-packages` directory, return that
    `site-packages` root so package walks stay inside the installed distribution
    rather than crossing into a consuming project's `pyproject.toml`."""
    path = os.path.abspath(file)
    marker = f"{os.sep}site-packages{os.sep}"
    idx = path.rfind(marker)
    if idx != -1:
        return path[: idx + len(marker) - 1]
    return None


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
    return os.path.abspath(file).startswith(_GDSF_DIR + os.sep)


def _is_dependency(file: str) -> bool:
    """A frame in the standard library or an installed package is not a
    project's own code: gdsfactory10 is the library, and neither is the build."""
    path = os.path.abspath(file)
    for prefix in {
        sys.prefix,
        sys.base_prefix,
        getattr(sys, "exec_prefix", sys.prefix),
    }:
        if path.startswith(prefix + os.sep):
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
    from gdsfactory import _gdsf, _session

    if _session._PROJECT_ROOT:
        return _session._PROJECT_ROOT
    return _gdsf.pyproject_root(os.path.join(os.getcwd(), "__init__.py"))


def _store_library_for_module(module_name: str | None) -> str:
    """The tech-owning library id whose store `module_name` routes to."""
    if not module_name:
        return "gdsfactory"
    if module_name == "gdsfactory" or module_name.startswith("gdsfactory."):
        return "gdsfactory"
    flavor = _flavor_module(module_name)
    if flavor:
        return _library_of_flavor(flavor)
    # Tech-inheriting local module (e.g. `mycspdk.samples.sample0`): the
    # tech-owning library its package imports (strict on ambiguity unless
    # `with gf.build(library=...)` or the pyproject default names one).
    if _active_workspace_project_root():
        return _inherited_library(module_name)
    return "gdsfactory"


def _library_of_flavor(flavor: str, import_root: str | None = None) -> str:
    """The library id a flavor's declaring module names: its package
    (`cspdk.si220.cband.tech` -> `cspdk.si220.cband`), or the module itself
    when it is a package's `__init__`."""
    if "." not in flavor:
        return flavor
    module = sys.modules.get(flavor)
    file = getattr(module, "__file__", None) if module is not None else None
    if file:
        is_package = os.path.basename(file) == "__init__.py"
    else:
        is_package = import_root is not None and os.path.isdir(
            os.path.join(import_root, *flavor.split("."))
        )
    return flavor if is_package else flavor.rsplit(".", 1)[0]


def _tech_library_in(import_root: str, top_dir: str, directory: str) -> str | None:
    """The tech-owning library declaring a layer map nearest `directory`, walking
    its ancestry up to its top-level package `top_dir`, or `None`."""
    for ancestor in _ancestry_directories(directory, top_dir):
        found = _declaration_module(import_root, ancestor, "LayerMap")
        if found is not None:
            return _library_of_flavor(found, import_root)
    return None


#: Top-level names that never name a PDK: gdsfactory10 itself (the generic process).
_GENERIC_PACKAGES = frozenset({"gdsfactory", "gdsf", "kfactory", "klayout"})


@functools.cache
def _tech_library_of(name: str) -> str | None:
    """The tech-owning library an imported `name` belongs to, or `None`.

    `name` is a dotted import as the scanner records it, which may end in a
    symbol (`fakepdk.cband.cells.wg`): the longest prefix that is a module
    locates it. Only that package is read.
    """
    parts = name.split(".")
    top = parts[0]
    if top in _GENERIC_PACKAGES or top in sys.stdlib_module_names:
        return None
    top_dir = _declaring_directory(top)
    if top_dir is None:
        return None
    directory = None
    while parts and directory is None:
        directory = _declaring_directory(".".join(parts))
        parts.pop()
    if directory is None:
        return None
    return _tech_library_in(os.path.dirname(top_dir), top_dir, directory)


@functools.cache
def _package_imports(import_root: str, package_dir: str) -> tuple[str, ...]:
    from gdsfactory import _gdsf

    return tuple(_gdsf.package_imports(import_root, package_dir))


def _inherited_library(module_name: str) -> str:
    """The tech-owning library a tech-inheriting module builds in:
    its top-level package's (`_inherited_of`)."""
    top = module_name.split(".", 1)[0]
    return _inherited_of(
        top, project_root_of_module(module_name), _declaring_directory(top)
    )


@functools.cache
def _inherited_of(top: str, root: str, top_dir: str | None) -> str:
    """The tech-owning library the tech-inheriting package `top` builds in.

    It is the library the module's package statically imports — `mycspdk`
    importing `cspdk.si220.cband` builds in `cspdk.si220.cband` — read from that
    package and the packages it imports only, never from a scan of the project
    or its environment. A package importing several asks the pyproject default
    to choose and is ambiguous without one; a package importing none builds in
    the pyproject default, else gdsfactory10's generic process.

    """
    from gdsfactory import _gdsf

    hint = _gdsf.project_library_hint(root)
    matched: set[str] = set()
    if top_dir is not None:
        for name in _package_imports(os.path.dirname(top_dir), top_dir):
            if name.split(".", 1)[0] == top:
                continue
            library = _tech_library_of(name)
            # A library is imported when the import names it or something in
            # it, not merely its enclosing package (`fakepdk` holds several).
            if library is not None and (
                name == library or name.startswith(library + ".")
            ):
                matched.add(library)
    if len(matched) == 1:
        return next(iter(matched))
    if matched:
        if hint in matched:
            return hint
        candidates = ", ".join(sorted(matched))
        raise ValueError(
            f"Library {top} imports multiple libraries with different tech ({candidates}). "
            f"Define a LayerMap in {top} to make its tech explicit, set "
            "[tool.gdsfactory].default_library in pyproject.toml, or choose a build context."
        )
    return hint or "gdsfactory"


def default_library(root: str) -> str:
    """The library the project at `root` builds in by default.

    The pyproject default when it names one, else the library of the project's
    own package — its tech declaration, or the tech it imports — else gdsfactory10's
    generic process. Reads `pyproject.toml` and that package only.

    """
    from gdsfactory import _gdsf

    hint = _gdsf.project_library_hint(root)
    if hint:
        return hint
    package = _package_of(root)
    package_dir = _package_dir(root, package) if package else None
    if package_dir is None:
        return "gdsfactory"
    own = _tech_library_in(os.path.dirname(package_dir), package_dir, package_dir)
    if own is not None:
        return own
    try:
        return _inherited_of(package, root, package_dir)
    except ValueError:
        return "gdsfactory"


def current_library() -> str:
    """The active tech-owning library id for the current build."""
    from gdsfactory import _session

    entered = _BUILD.get()
    if entered is not None:
        return entered[2]
    if _session._ACTIVE_LIBRARY:
        return _session._ACTIVE_LIBRARY
    module = current_module()
    return _store_library_for_module(module)


def enter(module_name: str | None = None) -> _ContextToken | None:
    """Enter a build's context and activate its owning library store, if the
    build has not entered one yet."""
    if _BUILD.get() is not None:
        return None
    from gdsfactory import _session

    root = project_root_of_module(module_name) if module_name else current_project()
    library_id = _store_library_for_module(module_name)
    build_token = _BUILD.set((root, module_name, library_id))
    store_token = None
    try:
        if module_name:
            ws_root = _active_workspace_project_root()
            if ws_root:
                store_token = _session._activate_library_store(library_id, ws_root)
    except BaseException:
        _BUILD.reset(build_token)
        raise
    return (build_token, store_token)


def enter_library(library: str, *, switch_store: bool = True) -> _ContextToken:
    """Explicitly enter a library's tech context and optionally its target store.

    Used by `with gf.build(library=...)` and CLI `--library <id>` when a
    tech-less design library or script disambiguates its target PDK.
    """
    import importlib

    from gdsfactory import _session

    if library and library != "gdsfactory" and library not in sys.modules:
        try:
            importlib.import_module(library)
        except Exception:  # library may not be importable yet
            pass
    root = (
        project_root_of_module(library) if library != "gdsfactory" else gdsf_project()
    )
    build_token = _BUILD.set((root, library, library))
    store_token = None
    if switch_store:
        ws_root = _active_workspace_project_root()
        if ws_root:
            # Allow switching stores when unpinned or pinned to a sibling store
            # under `<ws_root>/.gdsf/stores/`, without hijacking a standalone
            # temporary `open_store(tmp)` path.
            pinned_is_library_store = (
                _session._PINNED_STORE is not None
                and _session._library_id_from_store_path(_session._PINNED_STORE)
                is not None
            )
            store_token = _session._activate_library_store(
                library,
                ws_root,
                force=(_session._PINNED_STORE is None or pinned_is_library_store),
            )
    return (build_token, store_token)


def leave(token: _ContextToken | None) -> None:
    """Leave the build's context and restore the prior active store."""
    if token is None:
        return
    if isinstance(token, tuple) and len(token) == 2:
        from gdsfactory import _session

        build_token, store_token = token
        try:
            _session._restore_library_store(store_token)
        finally:
            if build_token is not None:
                _BUILD.reset(build_token)
    else:
        _BUILD.reset(token)


def _declaring_directory(module_name: str) -> str | None:
    """The directory of the module `module_name`, if it has a file or spec."""
    module = sys.modules.get(module_name)
    file = getattr(module, "__file__", None) if module is not None else None
    if file:
        return os.path.dirname(os.path.abspath(file))
    import importlib.util

    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            if os.path.isdir(loc):
                return os.path.abspath(loc)
    if spec.origin and os.path.isfile(spec.origin):
        return os.path.dirname(os.path.abspath(spec.origin))
    return None


def _ancestry_directories(directory: str, boundary: str) -> list[str]:
    """`directory` and each of its ancestors up to `boundary`, deepest first."""
    directory = os.path.abspath(directory)
    boundary = os.path.abspath(boundary)
    if not (directory == boundary or directory.startswith(boundary + os.sep)):
        return [directory]
    out = []
    while True:
        out.append(directory)
        if directory == boundary:
            return out
        directory = os.path.dirname(directory)


@functools.cache
def _declaration_module(root: str, directory: str, kind: str) -> str | None:
    """`gdsf_scan`'s shallowest declaring module under `directory`, memoized.

    The walk reads every Python file under `directory`, so it is cached by
    `(root, directory, kind)`: every module of one flavor shares the answer, and
    without this a multi-flavor project re-walks its package once per module
    (the demo's import did it 23 times, ~46 ms).
    """
    from gdsfactory import _gdsf

    return _gdsf.declaration_module(root, directory, kind)


@functools.cache
def _flavor_structure(module_name: str, kind: str) -> str | None:
    """The module declaring `kind`'s structure for `module_name`'s process.

    Handles subpackage flavors (`cspdk.si220.cband`, `cspdk.si500`), sibling
    top-level packages (`ph18da`, `ph18dab`, `ph18dac`), installed `.venv`
    PDKs, and tech-inheriting design libraries (`mycspdk`, `myph18da`).
    """
    if (
        not module_name
        or module_name == "gdsfactory"
        or module_name.startswith("gdsfactory.")
    ):
        return None
    root = project_root_of_module(module_name)
    if os.path.abspath(root) == gdsf_project():
        return None
    # Use the module's own top-level package as the ancestry boundary so
    # sibling top-level packages (`ph18dab`, `ph18dac`) and installed venv PDKs
    # walk their own package instead of only the repo's first package.
    top_pkg = module_name.split(".", 1)[0]
    package_dir = _package_dir(root, top_pkg) or _package_dir(root, _package_of(root))
    directory = _declaring_directory(module_name)
    if package_dir and directory:
        for ancestor in _ancestry_directories(directory, package_dir):
            found = _declaration_module(root, ancestor, kind)
            if found is not None:
                return found
    # Tech-inheriting local library (e.g. `mycspdk`, `myph18da`): inherit from
    # its deterministically resolved tech-owning library.
    ws_root = _active_workspace_project_root()
    if ws_root and os.path.abspath(root) == os.path.abspath(ws_root):
        inherited = _inherited_library(module_name)
        if (
            inherited
            and inherited != "gdsfactory"
            and inherited != module_name
            and not module_name.startswith(inherited + ".")
        ):
            return _flavor_structure(inherited, kind)
    return None


@functools.cache
def _flavor_module(module_name: str) -> str | None:
    """The module declaring the layer map of `module_name`'s process."""
    return _flavor_structure(module_name, "LayerMap")


@functools.cache
def _flavor_declaration(module_name: str, kind: str, klass: type[_T]) -> _T | None:
    """The value of `kind` as `module_name`'s flavor declares it, or `None`."""
    declared = _flavor_structure(module_name, kind)
    if declared is None:
        return None
    import importlib

    module = sys.modules.get(declared)
    if module is None:
        try:
            module = importlib.import_module(declared)
        except Exception:  # a structure that cannot load is absent
            return None
    found = _instances(module, klass)
    return found[0][1] if found else None


def current_context() -> str | None:
    """The process the current build resolves names in.

    The module that declares the process's layer map, or `None` for gdsfactory10's
    generic process. It is the cache's scope: a call in one process is not a
    call in another.

    """
    module = current_module()
    return _flavor_module(module) if module else None


def context_id_of_module(module_name: str) -> int:
    """The process of `module_name`, as a content hash.

    Zero for gdsfactory10's generic process. It is the store's context id, the hash of
    the process binding, so two builds that resolve the same process share it
    and a tech edit moves it.

    """
    return declare_context(module_name)


def context_id() -> int:
    """The current build's process, as a content hash."""
    module = current_module()
    return declare_context(module) if module else 0


def context_id_of_root(root: str) -> int:
    """The process of the project at `root`, as a content hash.

    Zero when the project declares no layer map of its own, or cannot be
    imported. Used for a build that runs with no enclosing build:
    `compose_circuit(root, name, context)` resolves in the project the circuit file
    belongs to.

    """
    module = _declaration_module(
        os.path.abspath(root), os.path.abspath(root), "LayerMap"
    )
    if module is None:
        return 0
    import importlib

    try:
        importlib.import_module(module)
    except Exception:  # a project that cannot load has no context
        return 0
    return declare_context(module)


def compose_context(root: str) -> int:
    """The process a circuit compose resolves in.

    An enclosing build's context when there is one (a circuit is a
    parameter-less pcell, so a compose inside a build inherits it), else the
    project the file belongs to, `root`. Falls back to gdsfactory10's generic process.

    """
    if _BUILD.get() is not None:
        return context_id()
    return context_id_of_root(root) or context_id()


@functools.cache
def _declared_contexts() -> dict:
    return {}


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

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _process_data(to_dict())
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _process_data(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {str(key): _process_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_process_data(item) for item in value]
    return value


@functools.cache
def _process_entries(module_name: str, flavor: str) -> list[tuple[str, str]]:
    """The process's structures, as `(kind, canonical JSON)`.

    Encoded once per process: everything it reads is (the flavor's declarations,
    the generic PDK), and a context is declared once per **store**, so a process
    using several stores must not re-encode the whole process for each.

    The layer map, stack and views are the flavor's **own** declarations when it
    has them, else gdsfactory10's generic ones; a declared `DEFAULT_BEND` is an entry
    of its own, so editing it moves the process and rebuilds the cells a store
    cached under the old one; the constants, materials and routing strategies are
    the generic PDK's (no project declares those as a structure today).
    """
    import json

    from gdsfactory.gpdk import get_generic_pdk
    from gdsfactory.technology.layer_stack import LayerStack
    from gdsfactory.technology.layer_views import LayerViews

    def encode(value: object) -> str:
        return json.dumps(_process_data(value), sort_keys=True)

    generic = get_generic_pdk()
    stack = _flavor_declaration(module_name, "LayerStack", LayerStack)
    views = _flavor_declaration(module_name, "LayerViews", LayerViews)
    entries = [("layer_map", encode(_layer_map_dict(_layers_of_flavor(flavor))))]
    # The stack's interchange wraps the levels under `layers`, as its file does; the map and the views already carry their own wrapper.
    stack_value = stack or generic.layer_stack
    if stack_value is not None:
        entries.append(("layer_stack", encode({"layers": stack_value.to_dict()})))
    views_value = views or generic.layer_views
    if views_value is not None:
        entries.append(("layer_views", encode(views_value)))
    bend = _declared_bend_of(module_name)
    if bend is not None:
        entries.append(("routing_bend", encode(_bend_identity(bend))))
    for kind, value in (
        ("constants", generic.constants),
        ("routing_strategies", generic.routing_strategies),
    ):
        if value is not None:
            entries.append((kind, encode(value)))
    # A material is data now, so encode its own dict.
    materials = getattr(generic, "materials_index", None)
    if materials is not None:
        entries.append(
            (
                "materials",
                encode(
                    {
                        name: material.to_dict()
                        if hasattr(material, "to_dict")
                        else material
                        for name, material in materials.items()
                    }
                ),
            )
        )
    return entries


def declare_context(module_name: str) -> int:
    """Store the process `module_name` resolves in, returning its id.

    Each structure is written once as a content-addressed entry, with a
    `Context` binding an id — a content hash of the binding — to the
    fingerprints it resolves from. Idempotent per `(store_path, flavor)`, and
    silent on failure: the store is a derived cache, and a build must not fail
    because it could not be written.

    """
    flavor = _flavor_module(module_name)
    if flavor is None:
        return 0
    session = _store()
    cache_key = (os.path.abspath(session.path), flavor)
    cached = _declared_contexts().get(cache_key)
    if cached is not None:
        return cached
    root = project_root_of_module(module_name)
    name = _package_of(root) or module_name.split(".", 1)[0] or flavor
    try:
        context = session.declare_context(name, _process_entries(module_name, flavor))
    except Exception:  # a cache write must not fail a build
        return 0
    _declared_contexts()[cache_key] = context
    return context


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
    from gdsfactory import _gdsf

    return _gdsf.project_package(root) or ""


def current_package() -> str:
    """The current project's top-level package name, or `""`."""
    root = current_project()
    if root == gdsf_project():
        return ""
    return _package_of(root)


def _package_dir(root: str, package: str) -> str | None:
    """A package or dotted subpackage's directory: `<root>/<a/b>`,
    `<root>/src/<a/b>`, or the installed package's directory in `.venv`."""
    if not package:
        return None
    parts = package.split(".")
    for candidate in (
        os.path.join(root, *parts),
        os.path.join(root, "src", *parts),
    ):
        if os.path.isfile(os.path.join(candidate, "__init__.py")):
            return candidate
    module = sys.modules.get(package)
    if module is not None:
        file = getattr(module, "__file__", None)
        if file and os.path.isfile(file):
            return os.path.dirname(os.path.abspath(file))
    import importlib.util

    try:
        spec = importlib.util.find_spec(package)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is not None:
        if spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                if os.path.isdir(loc):
                    return os.path.abspath(loc)
        if spec.origin and os.path.isfile(spec.origin):
            return os.path.dirname(os.path.abspath(spec.origin))
    return None


def _layer_map_instances(module: types.ModuleType) -> list[_gdsf.LayerMap]:
    """The module-level `LayerMap` instances a module holds, by name."""
    from gdsfactory.technology.layer_map import LayerMap

    return [
        value
        for name, value in sorted(vars(module).items())
        if isinstance(value, LayerMap)
    ]


def _instances(module: types.ModuleType, klass: type[_T]) -> list[tuple[str, _T]]:
    """The module-level instances of `klass` a module holds, `(name, value)`."""
    return [
        (name, value)
        for name, value in sorted(vars(module).items())
        if isinstance(value, klass)
    ]


def _declared_structure(
    package: str, root: str, klass: type[_T]
) -> tuple[str, str, str, _T] | None:
    """Where a project **declares** a structure: `(module, file, name, value)`.

    The same walk [`_declared_layers`] makes for a layer map, generalised to the
    project's whole tech: the modules the process has
    loaded are asked first, and if none holds one, the package's files are
    scanned **by content** for the shallowest module binding a call of this kind
    (`gdsf_scan::declaration_module`), and only that module is imported. A
    re-export is answered where the declaration is made when the project makes
    one, and otherwise the module that re-exported it is the answer.

    """
    if not package:
        return None
    import importlib

    def look(module_name: str) -> tuple[str, str, str, _T] | None:
        module = sys.modules.get(module_name)
        if module is None:
            return None
        for name, value in _instances(module, klass):
            return (module_name, str(getattr(module, "__file__", "")), name, value)
        return None

    def loaded() -> list[str]:
        return sorted(
            (
                name
                for name in sys.modules
                if name == package or name.startswith(package + ".")
            ),
            key=lambda name: (name.count("."), name),
        )

    # A module that *makes* the declaration wins over one that only re-exports
    # it - the package's `__init__` usually re-exports what a sibling defines,
    # and it is the sibling an edit belongs in.
    exposed: tuple[str, str, str, object] | None = None
    for name in loaded():
        found = look(name)
        if found is None:
            continue
        if found[1] and _assigns(found[1], found[2]):
            return found
        if exposed is None:
            exposed = found
    directory = _package_dir(root, package)
    if directory is None:
        return exposed
    from gdsfactory import _gdsf

    scan_root = _scan_root_for_package_dir(root, directory, package)
    found_module = _gdsf.declaration_module(scan_root, directory, klass.__name__)
    if found_module is not None:
        try:
            importlib.import_module(found_module)
        except Exception:  # one that cannot load is not this project's
            pass
        found = look(found_module)
        if found is not None and found[1] and _assigns(found[1], found[2]):
            return found
    # A package may re-export what it declares elsewhere; importing it is what
    # makes a re-export visible.
    try:
        importlib.import_module(package)
    except Exception:  # a package that cannot load declares nothing
        return exposed
    for name in loaded():
        found = look(name)
        if found is None:
            continue
        if found[1] and _assigns(found[1], found[2]):
            return found
        if exposed is None:
            exposed = found
    return exposed


def _scan_root_for_package_dir(root: str, directory: str, package: str) -> str:
    """Import root to pass to `gdsf_scan` for `directory` (local or venv)."""
    sp = _site_packages_root(os.path.join(directory, "__init__.py"))
    if sp is not None:
        return sp
    abs_root = os.path.abspath(root)
    abs_dir = os.path.abspath(directory)
    if abs_dir == abs_root or abs_dir.startswith(abs_root + os.sep):
        return abs_root
    # Editable install outside `root`: walk up `len(package.split('.'))` segments.
    base = abs_dir
    for _ in package.split("."):
        base = os.path.dirname(base)
    return base


def _assigns(file: str, name: str) -> bool:
    """Whether the module at `file` makes the binding `name` itself."""
    from gdsfactory.technology import source

    return bool(file) and bool(name) and source.assigns(file, name)


def _declared_layers(package: str, root: str) -> _gdsf.LayerMap | None:
    """A project's layer map, as the `LayerMap` its package defines.

    The modules the process already imported are asked first — a module-level
    `LayerMap`, or a `LAYERS` mapping, under any name. If none holds one, the
    package's files are scanned **by content** (`gdsf_scan::layer_map_module`
    finds the shallowest module binding a `*LayerMap*(...)` name) and only that
    one module is imported, so a project need not import its own map, no
    filename is special, and the walking and parsing are the scanner's.
    """
    if not package:
        return None
    from gdsfactory import _gdsf
    from gdsfactory.technology.layer_map import LayerMap

    loaded = sorted(
        (
            name
            for name in sys.modules
            if name == package or name.startswith(package + ".")
        ),
        key=lambda name: (name.count("."), name),
    )
    for name in loaded:
        module = sys.modules.get(name)
        if module is None:
            continue
        found = _layer_map_instances(module)
        if found:
            return found[0]
        layers = getattr(module, "LAYERS", None)
        if isinstance(layers, dict):
            return LayerMap(package, **layers)
    directory = _package_dir(root, package)
    if directory is None:
        return None
    import importlib

    scan_root = _scan_root_for_package_dir(root, directory, package)
    name = _gdsf.layer_map_module(scan_root, directory)
    if name is not None:
        try:
            importlib.import_module(name)
        except Exception:  # a map that cannot load is not this project's
            pass
    # A package may **re-export** its map (`from myproject.tech import LAYER`),
    # or hold a `LAYERS` mapping of its own, rather than define a `LayerMap`; the
    # scan sees only definitions, so importing the package is what makes a
    # re-export visible - and the modules it loads are then read by the same
    # rule as the already-imported ones. A map re-exported from
    # *another project* (gdsfactory10's, say) counts too: it is the map the package
    # exposes, which is the answer the in-process path gives.
    try:
        importlib.import_module(package)
    except Exception:  # a package that cannot load has no map
        return None
    for name in sorted(
        (
            module_name
            for module_name in sys.modules
            if module_name == package or module_name.startswith(package + ".")
        ),
        key=lambda module_name: (module_name.count("."), module_name),
    ):
        module = sys.modules.get(name)
        if module is None:
            continue
        found = _layer_map_instances(module)
        if found:
            return found[0]
        layers = getattr(module, "LAYERS", None)
        if isinstance(layers, dict):
            return LayerMap(package, **layers)
    return None


@functools.cache
def _layers_of(root: str) -> _gdsf.LayerMap:
    """The layer map a project resolves layer names in."""
    if os.path.abspath(root) == gdsf_project():
        from gdsfactory.component_functions.layers import LAYERS
        from gdsfactory.gpdk.layer_map import LAYER as GENERIC
        from gdsfactory.technology.layer_map import LayerMap

        # gdsfactory10's own map is the **union** of the two that answered before: the generic PDK's `LAYER` (which `gdsfactory.get_layer` resolved
        # in, and which names the marker layers `PORTE`/`PORTH`) and the
        # component library's `LAYERS` (which its 84 files resolved in). The
        # library's names come first so `get_layer_name` keeps the name it gave.
        return LayerMap("generic", **{**LAYERS, **dict(GENERIC.items())})
    return _declared_layers(_package_of(root), root) or _layers_of(gdsf_project())


@functools.cache
def _layers_of_flavor(module_name: str) -> _gdsf.LayerMap:
    """The layer map a process resolves names in, by its declaring module."""
    import importlib

    module = sys.modules.get(module_name)
    if module is None:
        module = importlib.import_module(module_name)
    found = _layer_map_instances(module)
    if found:
        return found[0]
    layers = getattr(module, "LAYERS", None)
    if isinstance(layers, dict):
        from gdsfactory.technology.layer_map import LayerMap

        return LayerMap(_package_of(project_root_of_module(module_name)), **layers)
    return _layers_of(gdsf_project())


def layers() -> _gdsf.LayerMap:
    """The current build's layer map."""
    context = current_context()
    if context is None:
        return _layers_of(gdsf_project())
    return _layers_of_flavor(context)


#: The attribute a project binds to declare the bend its routers place.
_BEND_ATTRIBUTE = "DEFAULT_BEND"


def _declared_bend_of(module_name: str | None) -> object | None:
    """The bend the package ancestry of `module_name` declares, or `None`."""
    while module_name:
        module = sys.modules.get(module_name)
        declared = getattr(module, _BEND_ATTRIBUTE, None) if module else None
        if declared is not None:
            return declared
        if "." not in module_name:
            return None
        module_name = module_name.rsplit(".", 1)[0]
    return None


def declared_bend() -> object | None:
    """The bend the current build's project declares, or `None`.

    A project declares it once, in its package - `DEFAULT_BEND = "bend_fixed"` in
    `my_pdk/__init__.py`, or in any module of it that the package re-exports the
    name from. The **nearest** module holding it up the declaring module's package
    ancestry answers, so a flavor's own declaration (`cspdk.si220`) wins over its
    project's (`cspdk`), exactly as the layer map and stack resolve: the
    declaration belongs to the build's project and flavor, not to the process
    that happened to import first.

    Read on every call, so a build on any thread sees it - the value is the
    project's, not a context the calling thread had to inherit.

    Returns:
        The declared bend (a cell factory, a name or spec, or a built cell), or
        `None` when the project declares none.
    """
    return _declared_bend_of(current_module())


def _bend_identity(bend: object) -> str:
    """A declared bend as the store records it: what it is, not where it lives."""
    import json

    if isinstance(bend, str):
        return f"name:{bend}"
    if isinstance(bend, dict):
        return "spec:" + json.dumps(bend, sort_keys=True, default=str)
    factory = getattr(bend, "function_name", None)
    if factory:
        return f"factory:{factory}"
    return f"cell:{getattr(bend, 'name', '')}"


@functools.cache
def _pdk_of(root: str) -> Pdk:
    """The current build's PDK, as the **legacy view** gdsfactory9 code expects.

    A `Pdk` is a value a project holds, not something anything resolves through: this one binds the build's prefix, layer map and
    views so `Pdk.cells`, `Pdk.cross_sections` and `get_active_pdk()` keep
    answering for gdsfactory-shaped callers.

    A project is a **PDK project** when it has a layer map of its own; one that does not - the repository's comparison workspace, a
    script's directory - gets gdsfactory10's generic PDK, whose name-spelled
    `cross_sections` dict is what a gdsfactory9 caller could register into.
    """
    from gdsfactory.gpdk import get_generic_pdk

    generic = get_generic_pdk()
    if os.path.abspath(root) == gdsf_project():
        return generic
    package = _package_of(root)
    layers = _declared_layers(package, root)
    if layers is None:
        return generic
    from gdsfactory.pdk import Pdk

    return Pdk(
        name=package or "generic",
        prefix=package,
        layers=layers if layers is not None else generic.layers,
        layer_stack=generic.layer_stack,
        layer_views=generic.layer_views,
        constants=generic.constants,
        materials_index=generic.materials_index,
        routing_strategies=generic.routing_strategies,
        layer_transitions=generic.layer_transitions,
        connectivity=generic.connectivity,
    )


@functools.cache
def _pdk_of_flavor(module_name: str) -> Pdk:
    """The `Pdk` view of one flavor's process."""
    from gdsfactory.gpdk import get_generic_pdk
    from gdsfactory.pdk import Pdk
    from gdsfactory.technology.layer_stack import LayerStack
    from gdsfactory.technology.layer_views import LayerViews

    generic = get_generic_pdk()
    root = project_root_of_module(module_name)
    package = _package_of(root)
    stack = _flavor_declaration(module_name, "LayerStack", LayerStack)
    views = _flavor_declaration(module_name, "LayerViews", LayerViews)
    return Pdk(
        name=package or "generic",
        prefix=package,
        layers=_layers_of_flavor(module_name),
        layer_stack=stack or generic.layer_stack,
        layer_views=views or generic.layer_views,
        constants=generic.constants,
        materials_index=generic.materials_index,
        routing_strategies=generic.routing_strategies,
        layer_transitions=generic.layer_transitions,
        connectivity=generic.connectivity,
    )


def current_pdk() -> Pdk:
    """The legacy `Pdk` view of the current build's context."""
    context = current_context()
    if context is None:
        return _pdk_of(gdsf_project())
    return _pdk_of_flavor(context)


def _register_provider() -> None:
    """Hand the extension the current build's context id: the one callable it asks, because the context is derived here,
    from the entered build or the calling frame.

    """
    from gdsfactory import _gdsf

    _gdsf.set_context_provider(context_id, _factory_origin)


_register_provider()
