"""The import hook and code identity.

`SourceFileLoader` is patched here, at import, so every project module the
process loads records the hash of the source it ran; a factory's revision is
the fingerprint of its module's import closure, and a wrapper whose module was
reloaded or edited since it was declared refuses to run. Importing this module
installs the hook and records what was loaded before it, so `gdsfactory`
imports it first.

"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import sys
import threading
import time
from collections.abc import Callable
from enum import Enum
from types import CodeType, FunctionType, ModuleType
from typing import Literal

from gdsfactory import _gdsf

# There is no in-process cache of results: every call resolves through the
# store, since another process may change it. The extension holds declared
# factories; the build context supplies their resolution scope.
#
# Per thread (a build belongs to its thread): one frame per
# factory call whose body is running, holding the artifact ids its nested
# factory calls returned, which the result consumed.
_local = threading.local()


def _path_key(path: str) -> str:
    """A path in the form the host compares it: Windows is case-insensitive."""
    return os.path.normcase(os.path.abspath(path))


# Project modules `_refresh_project` forgot, with the declaration counter at
# that moment: a wrapper from one of them declared before it, and not imported
# again, is stale.
_purged: dict[str, int] = {}

# Declarations in order: a wrapper made later (by a reload) supersedes one
# made earlier under the same name.
_generation = 0


_Snapshot = tuple[int, tuple[tuple[str, int, tuple[int, ...]], ...]]
_SourceState = tuple[CodeType, tuple[tuple[str, _Snapshot], ...]]


def _next_generation() -> int:
    global _generation
    _generation += 1
    return _generation


# What each project module ran, by absolute path and module name: the hash of the bytes it was loaded from, recorded by the
# import hook below, by comparing its running code with a compile of the file
# (`_verify_frames`, `_record_loaded`), or `_FOREIGN` when what ran is not, or
# cannot be shown to be, the file.
_executed: dict[str, dict[str, int | Literal[_Source.FOREIGN]]] = {}


class _Source(Enum):
    FOREIGN = 0
    UNFINGERPRINTABLE = 1


_FOREIGN = _Source.FOREIGN
_NO_WRAPPED = object()
# The code objects each verified module loaded, by (path, module name), keyed
# by qualified name and first line: a factory's function must be one of them.
_CodeIndex = dict[tuple[str, int], list[CodeType]]
_loaded_code: dict[tuple[str, str], _CodeIndex] = {}


def _code_index(module_code: CodeType) -> _CodeIndex:
    """Every code object nested in a module's code, by (qualified name, first
    line)."""
    index: _CodeIndex = {}
    stack = [module_code]
    while stack:
        code = stack.pop()
        for const in code.co_consts:
            if isinstance(const, type(module_code)):
                index.setdefault(
                    (
                        getattr(const, "co_qualname", const.co_name),
                        const.co_firstlineno,
                    ),
                    [],
                ).append(const)
                stack.append(const)
    return index


def _loaded_by_module(path: str, name: str, code: CodeType) -> bool:
    """Whether `code` is a function the module `name` loaded from `path`."""
    index = _loaded_code.get((path, name))
    if index is None:
        return False
    key = (getattr(code, "co_qualname", code.co_name), code.co_firstlineno)
    return any(candidate == code for candidate in index.get(key, ()))


def _digest(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def _environment_paths() -> tuple:
    import sysconfig

    paths = sysconfig.get_paths()
    found = {
        _path_key(paths[key]) + os.sep
        for key in ("stdlib", "platstdlib", "purelib", "platlib")
        if key in paths
    }
    return tuple(sorted(found))


_ENVIRONMENT = _environment_paths()


def _project_file(path: str) -> bool:
    """Whether the import hook records `path`: a source file outside the
    interpreter's own libraries and installed packages, which are taken as
    they are on disk."""
    if not path.endswith(".py"):
        return False
    normalized = _path_key(path)
    parts = normalized.split(os.sep)
    return (
        "site-packages" not in parts
        and "dist-packages" not in parts
        and not normalized.startswith(_ENVIRONMENT)
    )


_source_get_code = importlib.machinery.SourceFileLoader.get_code


def _get_code(
    self: importlib.machinery.SourceFileLoader, fullname: str
) -> CodeType | None:
    """`SourceFileLoader.get_code`, which also records the hash of the
    source a project module is loaded from. CPython loads it as usual, its
    `.pyc` included: a `.pyc` it keeps after a same-size, same-second edit is
    Python's limit, not checked here."""
    code = _source_get_code(self, fullname)
    path = os.path.abspath(self.get_filename(fullname))
    if code is not None and _project_file(path):
        try:
            _executed.setdefault(path, {})[fullname] = _digest(self.get_data(path))
        except OSError:
            _executed.setdefault(path, {})[fullname] = _FOREIGN
        _loaded_code[(path, fullname)] = _code_index(code)
    return code


importlib.machinery.SourceFileLoader.get_code = _get_code


_source_exec_module = importlib.machinery.SourceFileLoader.exec_module


def _exec_module(
    self: importlib.machinery.SourceFileLoader, module: ModuleType
) -> None:
    """`SourceFileLoader.exec_module`, wrapping a project module's import in
    one build: the outermost
    project-module import on this thread opens a build and publishes it when
    the import returns, so the factory calls a module makes at import time
    (its default arguments, such as `cross_section=strip()`) commit once
    rather than one commit each. An import a body makes while a build runs
    joins that build, and a failing import still publishes what completed."""
    session = _gdsf.current_session()
    path = os.path.abspath(self.get_filename(module.__name__))
    if session is None or not _project_file(path):
        return _source_exec_module(self, module)
    depth = getattr(_local, "import_depth", 0)
    _local.import_depth = depth + 1
    if depth == 0:
        session.enter()
    try:
        return _source_exec_module(self, module)
    finally:
        _local.import_depth = depth
        if depth == 0:
            session.exit()


importlib.machinery.SourceFileLoader.exec_module = _exec_module


def _compiled(path: str) -> tuple[bytes, CodeType] | None:
    """The file's bytes and their compile, as a loader compiles them, or
    `None` when it cannot be read or compiled."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
        return data, compile(data, path, "exec", dont_inherit=True)
    except (OSError, SyntaxError, ValueError):
        return None


def _pytest_loaded(name: str) -> bool:
    """Whether pytest's assertion rewriter loaded module `name`: its code is
    the file's rewritten, never equal to a plain compile, and is taken as the
    file (pytest's bytecode cache is Python's limit)."""
    loader = getattr(sys.modules.get(name), "__loader__", None)
    return type(loader).__name__ == "AssertionRewritingHook"


def _verify_frames() -> None:
    """Record what each module whose `<module>` frame is on the stack ran,
    when nothing recorded it yet: the file, if the frame's code equals a
    compile of it."""
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if code.co_name == "<module>":
            name = frame.f_globals.get("__name__")
            filename = code.co_filename
            if isinstance(name, str) and filename and not filename.startswith("<"):
                path = (
                    filename if os.path.isabs(filename) else os.path.abspath(filename)
                )
                if (
                    _project_file(path)
                    and name not in _executed.get(path, {})
                    and os.path.isfile(path)
                ):
                    compiled = _compiled(path)
                    same = compiled is not None and (
                        compiled[1] == code or _pytest_loaded(name)
                    )
                    _executed.setdefault(path, {})[name] = (
                        _digest(compiled[0]) if same else _FOREIGN
                    )
                    if same:
                        _loaded_code[(path, name)] = _code_index(code)
        frame = frame.f_back


def _same_definitions(
    module: ModuleType,
    name: str,
    path: str,
    compiled: CodeType,
) -> bool:
    """Whether every function and class `module` defines in `path` is the
    compile's: its code objects, by qualified name and first line, are equal."""
    index = {}
    stack = [compiled]
    while stack:
        code = stack.pop()
        for const in code.co_consts:
            if isinstance(const, type(compiled)):
                index[
                    (getattr(const, "co_qualname", const.co_name), const.co_firstlineno)
                ] = const
                stack.append(const)

    def same(function: FunctionType) -> bool:
        code = getattr(inspect.unwrap(function), "__code__", None)
        if code is None or os.path.abspath(code.co_filename) != path:
            return True
        return (
            index.get((getattr(code, "co_qualname", code.co_name), code.co_firstlineno))
            == code
        )

    for value in list(vars(module).values()):
        if getattr(value, "__module__", None) != name:
            continue
        if inspect.isclass(value):
            for member in vars(value).values():
                member = getattr(member, "__func__", member)
                if inspect.isfunction(member) and not same(member):
                    return False
        elif inspect.isfunction(value) and not same(value):
            return False
    return True


def _forked_child() -> bool:
    """Whether this is a `multiprocessing` child that did not start afresh:
    its modules are its parent's, loaded at an unknown time."""
    process = sys.modules.get("multiprocessing.process")
    if process is None or process.parent_process() is None:
        return False
    context = sys.modules.get("multiprocessing.context")
    method = (
        context._default_context.get_start_method(allow_none=True) if context else None
    )
    return method != "spawn"


def _process_started_ns() -> int | None:
    """A lower bound on when this process started, in ns since the epoch, or
    `None` when the platform does not say: Windows' process creation time,
    Linux's `/proc` (to tens of ms), else `ps -o lstart=` (to the second)."""
    if sys.platform == "win32":
        return _windows_process_started_ns()
    try:
        with open("/proc/self/stat") as handle:
            ticks = int(handle.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as handle:
            uptime = float(handle.read().split()[0])
        since = uptime - ticks / os.sysconf("SC_CLK_TCK")
        return time.time_ns() - int((since + 0.05) * 1e9)
    except (OSError, ValueError, IndexError):
        pass
    try:
        import subprocess

        started = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        return (
            int(time.mktime(time.strptime(started, "%a %b %d %H:%M:%S %Y")))
            * 1_000_000_000
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _windows_process_started_ns() -> int | None:
    """`_process_started_ns` on Windows, through `GetProcessTimes` (the
    creation time, to 100 ns)."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        arguments = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
            ctypes.POINTER(wintypes.FILETIME),
        ]
        kernel32.GetProcessTimes.argtypes = arguments
        kernel32.GetProcessTimes.restype = wintypes.BOOL
        creation = wintypes.FILETIME()
        exit_time = wintypes.FILETIME()
        kernel = wintypes.FILETIME()
        user = wintypes.FILETIME()
        if not kernel32.GetProcessTimes(
            kernel32.GetCurrentProcess(),
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel),
            ctypes.byref(user),
        ):
            return None
        filetime = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
        # FILETIME counts 100 ns ticks from 1601; the Unix epoch starts at
        # 116444736000000000 of them. The 50 ms matches the `/proc` branch.
        return (filetime - 116444736000000000) * 100 + 50_000_000
    except (OSError, AttributeError, ImportError, ValueError):
        return None


def _record_loaded() -> None:
    """Record what the modules loaded before the hook ran: those on the stack by their frame's code; the others as their
    file when it is older than the process (so unchanged since they loaded),
    the process was not forked from another, and each function and class
    they define equals the file's compile. Anything else is `_FOREIGN`: its
    factories get revisions of this process only, never a refusal."""
    _verify_frames()
    started = None
    forked = _forked_child()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file or not file.endswith(".py"):
            continue
        path = os.path.abspath(file)
        if not _project_file(path) or name in _executed.get(path, {}):
            continue
        if started is None:
            started = _process_started_ns() or 0
        compiled = _compiled(path)
        try:
            old = os.stat(path).st_mtime_ns < started
        except OSError:
            old = False
        known = (
            compiled is not None
            and old
            and not forked
            and _same_definitions(module, name, path, compiled[1])
        )
        _executed.setdefault(path, {})[name] = (
            _digest(compiled[0]) if known else _FOREIGN
        )
        if known:
            _loaded_code[(path, name)] = _code_index(compiled[1])


def _live_runs(path: str) -> tuple:
    """What the modules loaded from `path` ran: one entry per module name
    still loaded from it (`-1` for `_FOREIGN`), sorted."""
    executed = _executed.get(path)
    if executed is None:
        wanted = _path_key(path)
        key = next(
            (candidate for candidate in _executed if _path_key(candidate) == wanted),
            path,
        )
        executed = _executed.get(key, {})
    if not executed:
        return ()
    modules = sys.modules
    runs = []
    append = runs.append
    for name, ran in executed.items():
        file = getattr(modules.get(name), "__file__", None)
        if file != path and (not file or _path_key(file) != _path_key(path)):
            continue
        append(-1 if ran is _FOREIGN else ran)
    return tuple(sorted(runs))


def _snapshot(
    absolute: str, fingerprint: int | Literal[_Source.FOREIGN] | None = _FOREIGN
) -> _Snapshot | None:
    """A project file's code as this process holds it: its fingerprint, and
    for each file of its closure the fingerprinted hash and what the modules
    loaded from it ran. `None` outside a project. `fingerprint`, when given,
    is the file's, just computed."""
    if fingerprint is _FOREIGN:
        fingerprint = _fingerprint(absolute) if os.path.isfile(absolute) else None
    if fingerprint is None:
        return None
    return fingerprint, tuple(
        (path, digest, _live_runs(path))
        for path, digest in _gdsf.closure_digests(absolute) or ()
    )


def _ran_the_files(
    absolute: str, fingerprint: int | Literal[_Source.FOREIGN] | None = _FOREIGN
) -> bool:
    """Whether every loaded module of the file's closure ran exactly the
    fingerprinted bytes. `fingerprint`, when given, is the file's, just
    computed."""
    if (_fingerprint(absolute) if fingerprint is _FOREIGN else fingerprint) is None:
        return False
    return all(
        all(ran == digest for ran in _live_runs(path))
        for path, digest in _gdsf.closure_digests(absolute) or ()
    )


def _code_changes(state: _SourceState, func: FunctionType) -> str | None:
    """Why a factory cannot run against the store now, or `None`: its function's code was replaced in place, or a file its
    revision depends on — its own module's closure, a module it captures or
    (declared without a file) reads from its globals — changed on disk or was
    loaded again since it was declared."""
    code, snapshots = state
    if getattr(func, "__wrapped__", _NO_WRAPPED) is _NO_WRAPPED:
        current_code = func.__code__
    else:
        current_code = inspect.unwrap(func).__code__
    if current_code is not code:
        return "its code was replaced in place (an autoreload); reload its module with importlib.reload or restart"
    if not snapshots:
        return None
    for absolute, (fingerprint, files) in snapshots:
        if _fingerprint(absolute) != fingerprint:
            return (
                f"{os.path.basename(absolute)}, or a module it imports, changed on disk since it was declared; "
                "reload it (or restart) so the code that runs is the code on disk"
            )
        for path, digest, runs in files:
            # A module loaded since (a lazy import) must have run the
            # fingerprinted bytes, and only if everything loaded at the
            # declaration had; one no longer loaded changes nothing.
            allowed = set(runs)
            if runs.count(digest) == len(runs):
                allowed.add(digest)
            for ran in _live_runs(path):
                if ran not in allowed:
                    return (
                        f"{os.path.basename(path)} was loaded again, from other content, since it was declared; "
                        "reload its importers too (or restart) so the code that runs is the code on disk"
                    )
    return None


def _refuse_if_stale(
    wrapper: Callable[..., object], func: FunctionType, name: str
) -> None:
    """Refuse a wrapper that cannot run against the store: one from before a
    reload (`_refuse_if_reloaded`, for its message), and above all one whose
    code is not the code its revision names (`_code_changes`)."""
    _refuse_if_reloaded(wrapper, func, name)
    stale = _code_changes(getattr(wrapper, "_gdsf_code"), func)
    if stale:
        raise RuntimeError(f"{name} cannot run against the store: {stale}")


def _refuse_if_reloaded(
    wrapper: Callable[..., object], func: FunctionType, name: str
) -> None:
    """Refuse a wrapper whose module has been re-executed since it was made: after a reload the module has a new import spec
    (or its global names another wrapper of the same factory), and this one
    would run old code against the new module globals, which no revision
    describes."""
    module = sys.modules.get(func.__module__)
    spec = getattr(wrapper, "_gdsf_spec", None)
    if module is not None:
        if spec is not None and getattr(module, "__spec__", None) is not spec:
            raise RuntimeError(
                f"{name} was declared before its module was reloaded; call the reloaded "
                f"function ({func.__module__}.{func.__name__}) instead of a reference kept from before"
            )
        current = module.__dict__.get(func.__name__)
        if current is wrapper or "<locals>" in func.__qualname__:
            return
    else:
        if getattr(wrapper, "_gdsf_generation", 0) <= _purged.get(func.__module__, -1):
            raise RuntimeError(
                f"{name} comes from {func.__module__}, which was re-imported for changed files; "
                "import it again and call the new function"
            )
        return
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current is wrapper:
            return
        same = (
            getattr(current, "cell_name", None) == name
            or getattr(current, "cross_section_name", None) == name
        )
        if same and getattr(current, "_gdsf_generation", 0) > getattr(
            wrapper, "_gdsf_generation", 0
        ):
            raise RuntimeError(
                f"{name} was declared before its module was reloaded; call the reloaded "
                f"function ({func.__module__}.{func.__name__}) instead of a reference kept from before"
            )
        current = getattr(current, "__wrapped__", None)


def _refresh_project(root: str) -> bool:
    """Forget the project's modules when any file a factory was declared from
    has a moved fingerprint (it, or anything in its import closure, changed,
    moved or was shadowed): a long-lived interpreter (Pyodide) would otherwise
    run the cached, old code. All project modules go, not only the changed
    ones — partial purges leave packages and imports inconsistent — but never
    `gdsfactory`, `__main__` or an installed package. The
    next import loads the files as they are. Returns whether anything was
    forgotten."""
    root = os.path.abspath(root)
    prefix = _path_key(root) + os.sep
    stale = [
        file
        for file, fingerprint in list(_declared_files.items())
        if _path_key(file).startswith(prefix)
        and (not os.path.isfile(file) or _fingerprint(file) != fingerprint)
    ]
    if not stale:
        return False
    forgotten = False
    for name, module in list(sys.modules.items()):
        if name in ("gdsfactory", "__main__") or name.startswith("gdsfactory."):
            continue
        file = getattr(module, "__file__", None)
        if file:
            file = os.path.abspath(file)
            inside = (
                _path_key(file).startswith(prefix)
                and _in_project(root, file)
                and not _is_environment(file, root)
            )
        else:
            # A namespace package (no `__init__.py`) has no file: it is the
            # project's when all its directories are, and it must go too, or
            # it would hand back its old submodules as attributes.
            paths = [
                os.path.abspath(path)
                for path in getattr(module, "__path__", None) or []
            ]
            inside = bool(paths) and all(
                (_path_key(path) + os.sep).startswith(prefix)
                and _in_project(root, path)
                for path in paths
            )
        if not inside:
            continue
        del sys.modules[name]
        _purged[name] = _generation
        forgotten = True
        if not file:
            continue
        # CPython would reuse the old bytecode if the edit kept the file's
        # size within the same second; the cache goes with the module.
        try:
            os.remove(importlib.util.cache_from_source(file))
        except (OSError, NotImplementedError, ValueError):
            pass
    for file in list(_declared_files):
        if _path_key(file).startswith(prefix):
            del _declared_files[file]
    return forgotten


def _is_environment(file: str, root: str) -> bool:
    """Whether a file belongs to an installed environment, not the project. A
    prefix that contains the project (a distro Python under `/usr` with the
    project below it) does not make the project environment."""
    parts = _path_key(file).split(os.sep)
    if "site-packages" in parts or "dist-packages" in parts:
        return True
    root_prefix = _path_key(root) + os.sep
    for prefix in {sys.prefix, sys.base_prefix}:
        if not prefix:
            continue
        prefix = _path_key(prefix)
        if root_prefix.startswith(prefix + os.sep):
            continue
        if _path_key(file).startswith(prefix + os.sep):
            return True
    return False


def _source_line(func: FunctionType) -> int:
    """The line a declaration starts on (its first decorator's, as
    `inspect.getsourcelines` gives), from its code object: no source is read
    or tokenized."""
    return inspect.unwrap(func).__code__.co_firstlineno


def _source_file(func: FunctionType) -> str:
    """The decorated function's own file, through `functools.wraps` layers."""
    unwrapped = inspect.unwrap(func)
    return inspect.getsourcefile(unwrapped) or getattr(
        unwrapped.__code__, "co_filename", ""
    )


def _declare_code(func: FunctionType, source_file: str) -> tuple[int, _SourceState]:
    """A factory's revision and the code state its calls
    check (`_code_changes`). The revision is its module's fingerprint — the
    module and the project modules it imports, transitively, the value the
    project scanner computes — when what this process ran is those files: the
    function is its module's, and every loaded module of the closure ran the
    fingerprinted bytes. Otherwise (a notebook,
    `exec`, an IDE running an unsaved buffer under the file's name, a module
    edited before it was loaded here) it is a revision of this declaration in
    this process only. A function with a closure folds in each captured value
    that fingerprints deterministically (`_closure_text`), so two closures
    over different values are different revisions; any other captured value
    is refused."""
    unwrapped = inspect.unwrap(func)
    absolute = (
        (source_file if os.path.isabs(source_file) else os.path.abspath(source_file))
        if source_file and os.path.isfile(source_file)
        else None
    )
    if absolute is not None and _project_file(absolute):
        _verify_frames()
    module = sys.modules.get(unwrapped.__module__)
    mod_file = getattr(module, "__file__", None)
    own = (
        absolute is not None
        and bool(mod_file)
        and (mod_file == absolute or _path_key(mod_file) == _path_key(absolute))
    )
    texts = []
    # A function made inside another, or a lambda, is one of several pieces of
    # code in its module: its own code names it.
    qualname = unwrapped.__qualname__
    if "<locals>" in qualname or "<lambda>" in qualname:
        texts.append(f"code {qualname}:{_code_text(unwrapped.__code__)}\0")
    # The decorated function's own closure: a decorator's wrapper captures its
    # configuration, which is source in some module already.
    captured = []
    for name, cell in zip(unwrapped.__code__.co_freevars, unwrapped.__closure__ or ()):
        try:
            value = cell.cell_contents
        except ValueError:  # an empty cell: assigned after the definition
            raise TypeError(
                f"{unwrapped.__qualname__} captures {name!r} before it is assigned; "
                "pass it as a parameter instead"
            ) from None
        text = _closure_text(value)
        if text is _UNFINGERPRINTABLE:
            raise TypeError(
                f"{unwrapped.__qualname__} captures {name!r} ({type(value).__name__}), which "
                "cannot be fingerprinted; pass it as a parameter or define it at module level"
            )
        texts.append(f"{name}={text}\0")
        captured.append(value)
    # The files whose code it runs, checked at each call: its own module's,
    # each module it captures, and, declared without a verified file, each
    # module its code reads from its globals.
    if not own:
        captured.extend(_global_values(unwrapped))
    files = [absolute] if own else []
    for value in captured:
        file = _module_file(value)
        if file and file not in files:
            files.append(file)
    # The module's fingerprint, when what this process ran is the files: its
    # own closure's and each captured module's.
    fingerprint = None
    # The module's own fingerprint, validated once for this declaration.
    module_fingerprint = _fingerprint(absolute, unwrapped.__module__) if own else None
    if module_fingerprint is not None:
        ran = _executed.get(absolute, {}).get(unwrapped.__module__)
        # The function must be code its module loaded: a buffer executed into
        # the module's namespace (a run cell) is not.
        verified = not _project_file(absolute) or (
            ran is not None
            and _ran_the_files(absolute, module_fingerprint)
            and _loaded_by_module(absolute, unwrapped.__module__, unwrapped.__code__)
        )
        if verified and all(
            not _project_file(file) or _ran_the_files(file) for file in files[1:]
        ):
            fingerprint = module_fingerprint
            _declared_files[absolute] = fingerprint
    if fingerprint is None:
        # No verified project file describes it: a revision of this
        # declaration in this process only.
        fingerprint = _digest(_PROCESS + _next_generation().to_bytes(8, "little"))
    # Non-project installed files (`site-packages`, `dist-packages`, stdlib)
    # are excluded from `_get_code` / `_executed` and taken as they are on disk; skip per-call closure snapshots for them (reload and
    # code-object swaps are still caught by `_refuse_if_reloaded` and
    # `_code_changes`).
    snapshots = tuple(
        (file, snapshot)
        for file in files
        if _project_file(file)
        and (
            snapshot := _snapshot(file, module_fingerprint)
            if own and file == absolute
            else _snapshot(file)
        )
        is not None
    )
    state = (unwrapped.__code__, snapshots)
    if not texts:
        return fingerprint, state
    hasher = hashlib.blake2b(fingerprint.to_bytes(8, "little"), digest_size=8)
    for text in texts:
        hasher.update(text.encode("utf-8"))
    return int.from_bytes(hasher.digest(), "little"), state


def _module_file(value: object) -> str | None:
    """The source file of a module, or of the module defining a module-level
    function or class; `None` for anything else."""
    if inspect.ismodule(value):
        module = value
    elif inspect.isfunction(value) or inspect.isclass(value):
        if "<locals>" in getattr(value, "__qualname__", ""):
            return None
        module = sys.modules.get(getattr(value, "__module__", None) or "")
    else:
        return None
    file = getattr(module, "__file__", None)
    return (
        os.path.abspath(file)
        if file and file.endswith(".py") and os.path.isfile(file)
        else None
    )


def _global_values(function: FunctionType) -> list:
    """The values the function's code (nested code included) reads from its
    globals by name."""
    names = set()
    stack = [function.__code__]
    while stack:
        code = stack.pop()
        names.update(code.co_names)
        stack.extend(const for const in code.co_consts if isinstance(const, type(code)))
    scope = function.__globals__
    return [scope[name] for name in sorted(names) if name in scope]


_UNFINGERPRINTABLE = _Source.UNFINGERPRINTABLE
# This process, for the revisions of factories no project file describes.
_PROCESS = os.urandom(8)


def _code_text(code: CodeType) -> str:
    """A code object as deterministic text: its bytecode, names and
    constants, nested code objects included."""
    consts = []
    for const in code.co_consts:
        if isinstance(const, type(code)):
            consts.append(_code_text(const))
        elif isinstance(const, frozenset):
            consts.append(f"frozenset({sorted(repr(item) for item in const)})")
        else:
            consts.append(repr(const))
    text = f"{code.co_code.hex()}|{code.co_names}|{code.co_varnames}|{code.co_freevars}|{consts}"
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def _closure_text(value: object) -> str | Literal[_Source.UNFINGERPRINTABLE]:
    """A captured value as deterministic fingerprint text: a
    gdsfactory10 factory by name and revision; `None`, `bool`, `int`, `float`, `str`,
    `bytes` by `repr`; tuples and (sorted) frozensets of those — not a list or
    a set, which could change after it was folded. A module, or a
    module-level function or class, by its qualified name and its module's
    fingerprint (it may live in a module the factory's own does not import).
    Anything
    else is `_UNFINGERPRINTABLE` — its `repr` may carry an address or a
    hash-seeded order, or omit what matters."""
    code_hash = getattr(value, "code_hash", None)
    name = getattr(value, "cell_name", None) or getattr(
        value, "cross_section_name", None
    )
    if isinstance(name, str) and isinstance(code_hash, int):
        return f"factory {name} {code_hash}"
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return repr(value)
    if isinstance(value, (tuple, frozenset)):
        items: list[str] = []
        for item in value:
            text = _closure_text(item)
            if text is _UNFINGERPRINTABLE:
                return _UNFINGERPRINTABLE
            items.append(text)
        if isinstance(value, frozenset):
            items = sorted(items)
        return f"{type(value).__name__}({', '.join(items)})"
    if inspect.ismodule(value):
        return f"module {value.__name__} {_file_fingerprint(getattr(value, '__file__', None))}"
    qualname = getattr(value, "__qualname__", None)
    if (
        inspect.isfunction(value) or inspect.isclass(value) or inspect.isbuiltin(value)
    ) and (isinstance(qualname, str) and "<locals>" not in qualname):
        module = sys.modules.get(getattr(value, "__module__", None) or "")
        file = getattr(module, "__file__", None)
        return f"callable {getattr(value, '__module__', '')}.{qualname} {_file_fingerprint(file)}"
    return _UNFINGERPRINTABLE


def _callback_revision(
    func: FunctionType, sources: dict[str, int] | None
) -> int | None:
    """Track a callback's module even if the caller doesn't import it."""
    module = sys.modules.get(func.__module__)
    file = _module_file(module)
    if file is None:
        return None
    fingerprint = _fingerprint(file, func.__module__)
    if (
        fingerprint is not None
        and _project_file(file)
        and not _ran_the_files(file, fingerprint)
    ):
        raise RuntimeError(
            f"{func.__qualname__} callback source or an import changed on disk; "
            "reload it or restart before building"
        )
    if sources is not None and fingerprint is not None and _project_file(file):
        # A store reader only has the saved argument, not a live callback
        # from which to recompute its revision. Validate the same bytes as
        # ordinary file dependencies, including imports of the callback.
        sources.update(_gdsf.closure_digests(file) or ())
    return fingerprint


def _file_fingerprint(file: str | None) -> int:
    """A module file's fingerprint, or 0 outside a project (or with no file)."""
    if not file or not os.path.isfile(file):
        return 0
    return _fingerprint(os.path.abspath(file)) or 0


# Directories the scanner does not read; a module inside one is not in the
# project.
_IGNORED_DIRS = {"__pycache__", "build", "dist", "node_modules", "venv", "target"}
_IGNORED_DIRS_CASED = {os.path.normcase(name) for name in _IGNORED_DIRS}
# Each module file a factory was declared from, with its fingerprint then: a
# long-lived interpreter re-imports the project when one has moved.
_declared_files: dict[str, int] = {}


def _in_project(root: str, absolute: str) -> bool:
    try:
        relative = os.path.relpath(absolute, root)
    except ValueError:
        return False
    if relative.startswith(".."):
        return False
    return all(
        not part.startswith(".") and os.path.normcase(part) not in _IGNORED_DIRS_CASED
        for part in relative.split(os.sep)
    )


def _fingerprint_root(absolute: str) -> str:
    """The project root a fingerprint resolves imports against: the nearest directory holding a `pyproject.toml`, else the
    directory the file is imported from — never the store's directory, so
    every process agrees."""
    return _fingerprint_root_of(absolute)[0]


# Each file's import directory once known from its module's name, so the
# root does not move when the module is later forgotten.
_import_roots: dict[str, str] = {}


def _fingerprint_root_of(absolute: str) -> tuple[str, bool]:
    """`_fingerprint_root`, and whether it holds a `pyproject.toml`: the
    nearest one, unless the file is in a hidden or ignored directory under it
    (the SDK's rule), else `_import_root`."""
    root = _gdsf.pyproject_root(absolute)
    if root is not None:
        return root, True
    return _import_root(absolute), False


def _root_from_module(absolute: str, name: str, module: ModuleType) -> str | None:
    if name == "__main__":
        return None
    file = getattr(module, "__file__", None)
    if not file or (file != absolute and _path_key(file) != _path_key(absolute)):
        return None
    parts = name.split(".")
    root = os.path.dirname(absolute)
    expected = parts if os.path.basename(absolute) == "__init__.py" else parts[:-1]
    for part in reversed(expected):
        if os.path.basename(root) != part:
            return None
        root = os.path.dirname(root)
    return root


def _import_root(absolute: str, module_name: str | None = None) -> str:
    """The directory a file is imported from: its path minus its loaded
    module's dotted name (the `sys.path` entry it came from), remembered per
    file, else the deepest `sys.path` entry above it, else its own
    directory."""
    known = _import_roots.get(absolute)
    if known is not None:
        return known
    if module_name is not None:
        module = sys.modules.get(module_name)
        if module is not None:
            root = _root_from_module(absolute, module_name, module)
            if root is not None:
                _import_roots[absolute] = root
                return root
    for name, module in list(sys.modules.items()):
        root = _root_from_module(absolute, name, module)
        if root is not None:
            _import_roots[absolute] = root
            return root
    entries = [
        os.path.abspath(entry or os.getcwd())
        for entry in sys.path
        if isinstance(entry, str)
    ]
    above = [
        entry
        for entry in entries
        if (_path_key(os.path.dirname(absolute)) + os.sep).startswith(
            _path_key(entry) + os.sep
        )
    ]
    root = max(above, key=len) if above else os.path.dirname(absolute)
    _import_roots[absolute] = root
    return root


def _fingerprint(absolute: str, module_name: str | None = None) -> int | None:
    """The fingerprint of the module at `absolute`, or `None` when it is not
    under its project root. The SDK computes it with the
    scanner's code and keeps it while its closure is current — every file of
    it unchanged, and every directory its imports probed in vain unchanged (a
    module may have appeared there; Python's own import cache is invalidated
    the same way). Only a file no `pyproject.toml` roots
    asks Python where it is imported from."""
    known = _import_roots.get(absolute)
    if known is None and not _project_file(absolute):
        known = _import_root(absolute, module_name)
    if known is not None:
        _, value = _gdsf.module_fingerprint(absolute, known)
        return value
    needs_root, value = _gdsf.module_fingerprint(absolute)
    if needs_root:
        _, value = _gdsf.module_fingerprint(
            absolute, _import_root(absolute, module_name)
        )
    return value


def _forget_fingerprints() -> None:
    """Forgets every cached fingerprint (the SDK's), so the next one reads the
    disk: for an edit that kept a file's size within its mtime's tick."""
    _gdsf.forget_fingerprints()


# What was loaded before gdsfactory10, and so before its import hook.
_record_loaded()
