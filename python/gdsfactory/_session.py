"""The store a process builds into.

The open session is the extension's (`_gdsf.current_session`); this module
chooses the store a process uses (`open_store`, or the project's `.gdsf` on
first use), installs the project's declared grid, runs one build at a time per
thread, and flushes pending declarations at exit — the last two are effects of
importing it.

"""

from __future__ import annotations

import atexit
import contextlib
import importlib.machinery
import os
import sys
import typing

if typing.TYPE_CHECKING:
    from gdsfactory.pdk import Technology
from collections.abc import Callable, Generator

from gdsfactory import _gdsf
from gdsfactory._fingerprints import _fingerprint, _local
from gdsfactory._gdsf import Session

_T = typing.TypeVar("_T")


def _default_store_path() -> str:
    """The store used before `open_store`: the project's default library store
    `<root>/.gdsf/stores/<default_library>`.

    The default library is the one the project's own package builds in, chosen
    like any build's: from the package's own tech
    declaration, or the tech it imports — never from a scan of the project or
    its environment. Outside any project (no `pyproject.toml` above the current
    directory) it falls back to a temporary store, which is never shared.

    """
    import tempfile

    root = _gdsf.pyproject_root(os.path.join(os.getcwd(), "__init__.py"))
    if root is not None:
        from gdsfactory._context import default_library

        return _gdsf.library_store_dir(root, default_library(root))
    return os.path.join(tempfile.gettempdir(), "gdsf-python-store.gdsf")


#: The store a process uses, resolved on first use (`_store_path()`): choosing
#: the default reads the project's package, which importing gdsfactory10 must not pay
#: for, and a script that calls `open_store` never needs it.
_STORE_PATH: str | None = None
_PROJECT_ROOT: str | None = _gdsf.pyproject_root(
    os.path.join(os.getcwd(), "__init__.py")
)
# Canonicalize the root the way the scan does: the scanner
# resolves a symlinked project root, so Python must too or the context (and the
# cache key) differs between the scan and the SDK.
if _PROJECT_ROOT is not None:
    _PROJECT_ROOT = os.path.realpath(_PROJECT_ROOT)
#: Set by an explicit `open_store(path)` call; when set, automatic context-based
#: store switching stays pinned to that store unless `with build(library=...)`
#: explicitly targets another library.
_PINNED_STORE: str | None = None
_ACTIVE_LIBRARY: str | None = None


# A failed call has no artifact key, but its factory revision is still an input.
_Consumed = list[int | tuple[str, int]]


def _frames() -> list[_Consumed]:
    frames = getattr(_local, "frames", None)
    if frames is None:
        frames = _local.frames = []
    return frames


def _input_source(factory: str) -> str | None:
    """Find a lazy dependency without executing its package or its body.

    A stored relative path belongs to the *child's* project. The same path
    under the caller can still exist after switching library installations.
    Walk ordinary file-backed modules as the import path resolves them,
    honoring packages already loaded. Unresolvable names are cache misses.
    """
    module = factory.rpartition(".")[0]
    parts = module.split(".")
    if not all(part.isidentifier() for part in parts):
        return None
    search = None
    for i in range(len(parts)):
        name = ".".join(parts[: i + 1])
        if name in sys.modules:
            loaded = sys.modules[name]
            if loaded is None:
                return None
            source = vars(loaded).get("__file__")
            search = vars(loaded).get("__path__")
        else:
            try:
                spec = importlib.machinery.PathFinder.find_spec(name, search)
            except (ImportError, KeyError, OSError):
                # A nested namespace package can require its parent's
                # live __path__. Importing it here would run user code.
                return None
            if spec is None or not isinstance(
                spec.loader, importlib.machinery.SourceFileLoader
            ):
                return None
            source = spec.origin
            search = spec.submodule_search_locations
        if i + 1 == len(parts):
            return os.path.abspath(source) if source else None
        if search is None:
            return None
    return None


def _observe(
    session: Session,
    name: str,
    params: list[tuple[str, object]],
    source_file: str | None,
    context: int,
    unknowns: list[tuple[str, int, str | None]] | None = None,
) -> bool:
    """Observe the input revisions of `name`'s stored candidates that this
    process has not declared — a factory its body imports lazily, say — by
    fingerprinting the source selected by the current import path.
    Returns whether any was observed, so the lookup is worth repeating."""
    if not source_file:
        return False
    observed = False
    if unknowns is None:
        unknowns = session.unknown_inputs(name, params, context)
    for factory, fingerprint, source in unknowns:
        if not source:
            continue
        path = _input_source(factory)
        if path and os.path.isfile(path) and _fingerprint(path) == fingerprint:
            session.observe(factory, fingerprint)
            _observed[factory] = (path, fingerprint)
            observed = True
    return observed


def _recheck_observed(session: Session) -> None:
    """Withdraw an observation whose source file has changed since: the
    revision it vouched for is no longer the code on disk."""
    for factory, (path, fingerprint) in list(_observed.items()):
        current = (
            _fingerprint(path)
            if _input_source(factory) == path and os.path.isfile(path)
            else None
        )
        if current != fingerprint:
            # Fingerprint 0 is no revision: the factory is unknown again.
            session.observe(factory, current or 0)
            if current is None:
                del _observed[factory]
            else:
                _observed[factory] = (path, current)


def _consume_profile(key: int) -> None:
    """A live profile used directly by add_port or extrude is a build input."""
    frames = _frames()
    if frames and key not in frames[-1]:
        if _store()._argument_is_stale(key):
            raise RuntimeError(
                "cross-section was built from stale inputs; call it again"
            )
        _consume(key)


_gdsf.set_profile_consumer(_consume_profile)


def _consume(key: int) -> None:
    """Record that the running factory body consumed artifact `key`."""
    frames = getattr(_local, "frames", None)
    if frames is None:
        frames = _local.frames = []
    if frames:
        frames[-1].append(key)


def _build(
    session: Session,
    lookup: Callable[[], _T | None],
    run: Callable[[_Consumed], _T],
    name: str,
    code_hash: int,
    publish: bool = True,
    *,
    sources: list[tuple[str, int]] | None = None,
) -> _T:
    """Resolve one factory call inside a build.

    `lookup()` asks the build and the store for a current result; on a miss,
    `run(consumed)` runs the body with a fresh consumed-frame and stages the
    result, returning `(result, key)`. The outermost call publishes everything
    staged under it, even when a nested call raised: what completed is valid.
    With `publish=False` (a declaration's own build) the outermost call leaves
    it for the next publish instead.
    """
    session.enter(publish, sources)
    try:
        found = lookup()
        if found is not None:
            return found
        frame: _Consumed = []
        frames = _frames()
        frames.append(frame)
        try:
            return run(frame)
        except BaseException:
            # A caller may catch this and build a fallback. Without a
            # result key to consume, pass on the failed body's inputs
            # directly, including cache hits and earlier failed calls.
            if len(frames) > 1:
                frames[-2].extend(frame)
                frames[-2].append((name, code_hash))
            raise
        finally:
            frames.pop()
    finally:
        session.exit(publish)


def _project_root_of(store: str) -> str:
    """The project a store belongs to: the nearest `pyproject.toml` above it.

    A store is usually beside the project's `pyproject.toml`, but a host application may keep
    one a level deeper (`.gdsf/store`), so the store's parent is not the root.
    A store under no project at all falls back to its own directory. The root is
    **canonicalized**, so a symlinked project resolves the same as the scan.
    """
    directory = os.path.realpath(os.path.dirname(store))
    candidate = directory
    while True:
        if os.path.exists(os.path.join(candidate, "pyproject.toml")):
            return candidate
        parent = os.path.dirname(candidate)
        if parent == candidate:
            return directory
        candidate = parent


def open_store(path: str) -> None:
    """Use `path` as the backing store (call before authoring cells).

    Opening it also fixes the project root that `@cell` records source paths
    against: the nearest `pyproject.toml` at or above the store. Opening the
    same path again **reuses** the open store, so its replication journal
    survives; the web owner is read by the host page after a realize.
    """
    _open_store(path)


def _open_store(path: str, dbu: float | None = None) -> None:
    global _STORE_PATH, _PROJECT_ROOT, _PINNED_STORE, _ACTIVE_LIBRARY
    path = os.path.realpath(path)
    current = _gdsf.current_session()
    _PINNED_STORE = path
    _ACTIVE_LIBRARY = _library_id_from_store_path(path)
    if (
        current is not None
        and os.path.abspath(current.path) == path
        and (dbu is None or dbu == current.dbu)
    ):
        return
    del current
    # Registrations still pending belong to the store being left; the new store registers every declaration when it opens.
    _flush()
    _STORE_PATH = path
    _PROJECT_ROOT = _project_root_of(path)
    from gdsfactory._context import _declared_contexts

    _declared_contexts.cache_clear()
    _gdsf.open_pooled_session(path, _PROJECT_ROOT, replace=True, dbu=dbu)


def _library_id_from_store_path(path: str) -> str | None:
    """Extracts `<library-id>` from `<root>/.gdsf/stores/<library-id>`, if shaped so."""
    norm = os.path.abspath(path)
    parent = os.path.dirname(norm)
    grandparent = os.path.dirname(parent)
    if (
        os.path.basename(parent) == "stores"
        and os.path.basename(grandparent) == ".gdsf"
    ):
        return os.path.basename(norm) or None
    return None


def _bind_build_store(owner: str, root: str | None, *, force: bool) -> None:
    """Route only this build. Explicit destinations stay process-wide."""
    current = _gdsf.current_session()
    dbu = _gdsf.dbu()
    if _PINNED_STORE is not None and not force:
        if current is None or current.dbu != dbu:
            raise ValueError("technology grid conflicts with the pinned store")
        return
    if root:
        target = _gdsf.library_store_dir(root, owner)
    elif owner == "gdsfactory":
        target = _default_store_path()
    else:
        # A notebook outside a project still needs independent owner stores.
        import tempfile

        target = _gdsf.library_store_dir(tempfile.gettempdir(), owner)
    if current is not None and (
        current.path == target
        or os.path.realpath(current.path) == os.path.realpath(target)
    ):
        if current.dbu != dbu:
            raise ValueError("technology grid conflicts with an open store")
        return
    # Retain a first neutral session for loose geometry, as for an implicit
    # open. A non-neutral build never changes another thread's default.
    _gdsf.open_pooled_session(
        target, root, dbu=dbu, scoped=current is not None or owner != "gdsfactory"
    )


def _activate_library_store(
    library_id: str, project_root: str | None = None, *, force: bool = False
) -> tuple[Session | None, str | None, str | None, str | None] | None:
    """Activates `<project_root>/.gdsf/stores/<library_id>` via the session pool.

    Returns a restore token `(prev_session, prev_store_path, prev_project_root,
    prev_active_library)`, or `None` when store switching is pinned and not
    forced.
    """
    global _STORE_PATH, _PROJECT_ROOT, _ACTIVE_LIBRARY
    if _PINNED_STORE is not None and not force:
        if _require_session().dbu != _gdsf.dbu():
            raise ValueError("technology grid conflicts with the pinned store")
        return None
    root = (
        project_root
        or _PROJECT_ROOT
        or _gdsf.pyproject_root(os.path.join(os.getcwd(), "__init__.py"))
    )
    if root is None:
        return None
    target = os.path.abspath(_gdsf.library_store_dir(root, library_id))
    prev_session = _gdsf.current_session()
    prev_state = (prev_session, _STORE_PATH, _PROJECT_ROOT, _ACTIVE_LIBRARY)
    if (
        prev_session is not None
        and os.path.abspath(prev_session.path) == target
        and _ACTIVE_LIBRARY == library_id
    ):
        return prev_state
    _gdsf.open_pooled_session(target, root, dbu=_gdsf.dbu())
    _STORE_PATH = target
    _PROJECT_ROOT = root
    _ACTIVE_LIBRARY = library_id
    return prev_state


def _restore_library_store(
    token: tuple[Session | None, str | None, str | None, str | None] | None,
) -> None:
    """Restores the session active before `_activate_library_store`."""
    global _STORE_PATH, _PROJECT_ROOT, _ACTIVE_LIBRARY
    if token is None:
        return
    prev_session, prev_store_path, prev_project_root, prev_active_library = token
    if prev_session is None and _ACTIVE_LIBRARY == "gdsfactory":
        # Keep the neutral session available to loose geometry operations.
        return
    _STORE_PATH = prev_store_path
    _PROJECT_ROOT = prev_project_root
    _ACTIVE_LIBRARY = prev_active_library
    if prev_session is not None:
        _gdsf.set_current_session(prev_session, prev_project_root)
    else:
        _gdsf.clear_current_session()


def _flush() -> None:
    """Write every pooled store's pending registrations, if any."""
    _gdsf.flush_all_sessions()


atexit.register(_flush)


@contextlib.contextmanager
def build(
    *, tech: Technology | None = None, library: str | None = None
) -> Generator[None]:
    """Build everything called inside the block as **one** build: what it stages is published in a single write transaction when the
    block ends, also when it raises.

    Pass a technology value, or a qualified library ID at a serialization
    boundary. A nested build inherits the outer selection.

        with gdsfactory.build(tech=blue):
            component = draw_chip()
    """
    from gdsfactory._context import current_module

    with _build_scope(current_module(), tech=tech, library=library):
        yield


@contextlib.contextmanager
def _build_scope(
    module: str | None,
    *,
    tech: Technology | None = None,
    library: str | None = None,
    destination: str | None = None,
) -> Generator[None]:
    from gdsfactory._context import enter, leave

    token = enter(module, tech=tech, library=library, switch_store=destination is None)
    try:
        if destination is not None:
            _open_store(destination, dbu=_gdsf.dbu())
        session = _store()
        session.enter()
        try:
            yield
        finally:
            session.exit()
    finally:
        leave(token)


def _require_session() -> Session:
    session = _gdsf.current_session()
    if session is None:
        raise RuntimeError("no store is open; call gdsfactory.open_store first")
    return session


def revision() -> int:
    """The open store's revision: how many write transactions have committed
    changes to it, in any process."""
    return _require_session().revision()


def _store_path() -> str:
    """The store the process uses: the open one, else the default, resolved once."""
    global _STORE_PATH
    current = _gdsf.current_session()
    if current is not None:
        return current.path
    if _STORE_PATH is None:
        _STORE_PATH = _default_store_path()
    return _STORE_PATH


def store_path() -> str:
    """The store the SDK is currently using."""
    return _store_path()


def definition(
    name: str,
) -> tuple[int, list[tuple[str, str]], tuple[str, int] | None] | None:
    """The stored definition for `name`.

    Returns `(code_hash, [(param, type)], (file, line))`; the source location is
    `None` if it was not recorded. The port contract is not stored per
    definition; a realized cell's ports carry it.
    """
    return _store().definition(name)


def definitions() -> list[tuple[str, str]]:
    """The store's definitions as `(name, kind)`; kind is `cell`, `circuit`,
    `xsection`, `materializer` or `abstract`."""
    return _store().definitions()


def factories_by_tag(tag: str) -> list[str]:
    """The names of the definitions carrying `tag`, sorted.

    gdsfactory9's `Factories.get_by_tag`, over gdsfactory10's store: `@cell(tags=[...])`
    records the tags with the definition, and this selects by one.
    """
    return _store().factories_by_tag(tag)


_PROJECT_ROOTS: dict[str, str | None] = {}
_RELATIVE_SOURCES: dict[tuple[str, str, str], str] = {}
_ROOT_UNSET = object()


def _relative_source(file: str) -> str:
    """`file` relative to the project root, `/`-separated.

    The root is the nearest `pyproject.toml` above the file; failing that, the
    directory the store was opened in; failing that, the file's directory.
    A store on a different volume cannot be a relative path base.
    """
    absolute = os.path.abspath(file)
    root = _project_root(absolute)
    key = (absolute, root, os.sep)
    relative = _RELATIVE_SOURCES.get(key)
    if relative is not None:
        return relative
    try:
        relative = os.path.relpath(absolute, root)
    except ValueError:
        # On Windows the store and an imported package can live on different
        # drives or UNC shares. Keep its package path just as fingerprints do.
        from gdsfactory._fingerprints import _import_root

        relative = os.path.relpath(absolute, _import_root(absolute))
    relative = relative.replace(os.sep, "/")
    _RELATIVE_SOURCES[key] = relative
    return relative


def _project_root(absolute: str) -> str:
    """The project root of an absolute file path (see `_relative_source`)."""
    directory = os.path.dirname(absolute)
    root = _PROJECT_ROOTS.get(directory, _ROOT_UNSET)
    if root is _ROOT_UNSET:
        path = directory
        visited = []
        while True:
            cached = _PROJECT_ROOTS.get(path, _ROOT_UNSET)
            if cached is not _ROOT_UNSET:
                root = cached
                break
            visited.append(path)
            if os.path.exists(os.path.join(path, "pyproject.toml")):
                root = path
                break
            parent = os.path.dirname(path)
            if parent == path:
                root = None
                break
            path = parent
        for entry in visited:
            _PROJECT_ROOTS[entry] = root
    if root is None:
        root = _PROJECT_ROOT or os.path.dirname(absolute)
    return root


def _store() -> Session:
    """The current session, opening the default store when none is current.

    The extension holds it.

    """
    session = _gdsf.current_session()
    if session is None:
        session = _gdsf.open_pooled_session(_store_path(), _PROJECT_ROOT)
    return session


# Revisions this process observed rather than declared: factory name ->
# (source path, fingerprint), re-checked before each lookup.
_observed: dict[str, tuple[str, int]] = {}
