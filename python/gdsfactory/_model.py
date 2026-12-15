"""Immutable model authoring declarations, defaulting to Circulox.

The decorator records identity, settings, cell/port links and optional source
capability. Missing stored artifacts are authored once by the optional Python
binding; numerical execution consumes the stored native descriptor in Rust.
The decorated function and its signature remain unchanged.
"""

from __future__ import annotations

import inspect
import threading
import typing
from collections.abc import Callable
from dataclasses import dataclass
from types import FunctionType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Sequence


# The sole native numerical contract used by a bare declaration.
_DEFAULT_ENGINE = "circulox"


_T = typing.TypeVar("_T")


@dataclass(frozen=True)
class ModelDecl:
    """One `@gdsfactory.model` declaration, as recorded in this process."""

    #: The qualified name (`module.qualname`), the definition a binding names.
    name: str
    #: The engine whose model convention the function follows.
    engine: str
    #: The decorated function.
    func: Callable[..., object]
    #: The function's parameter names, in order.
    parameters: tuple[str, ...]
    #: The file the declaration was made in, when it is a source file.
    source_file: str | None
    #: The line the declaration starts on.
    source_line: int
    #: The function's docstring, if any.
    doc: str | None
    #: Cells the model links itself to, from `cells=[...]`.
    cells: tuple[str, ...] = ()
    #: Ports the model declares, from `ports={name: stub}`.
    ports: tuple[tuple[str, object], ...] = ()
    #: The embedded SVG symbol the model draws, from `symbol=...`.
    symbol: str | None = None
    #: Explicit placed source quantity, independent of the function name.
    source: str | None = None


_models: dict[str, ModelDecl] = {}
_lock = threading.Lock()


def model(
    func: Callable[..., _T] | None = None,
    *,
    engine: str = _DEFAULT_ENGINE,
    name: str | None = None,
    cells: Sequence[str] | None = None,
    ports: dict[str, object] | None = None,
    symbol: str | None = None,
    source: str | None = None,
) -> Callable[..., object]:
    """Declare a model for an engine.

    Use `@gdsfactory.model(engine="circulox")` or, bare, `@gdsfactory.model`. `engine` names the
    engine whose model convention the function follows; `name` overrides the
    qualified name (by default `module.qualname`). `cells=[...]` links the model
    to cells and `ports={name: stub}` declares the model's ports (a promise gdsfactory10
    records but does not check); both are part of the declaration the scanner
    reads, and neither changes what the engine does with the body. `source=`
    declares a placed source quantity (voltage/current/optical_field) for settings
    discovery; the stored descriptor still determines its physical law.
    """
    if func is None:
        return lambda inner: model(
            inner,
            engine=engine,
            name=name,
            cells=cells,
            ports=ports,
            symbol=symbol,
            source=source,
        )
    if not callable(func):
        raise TypeError(
            f"@gdsfactory.model expects a function, got {type(func).__name__}"
        )
    if source not in (None, "voltage", "current", "optical_field"):
        raise ValueError("model source must be voltage, current or optical_field")
    func = cast(FunctionType, func)
    qualified = name or f"{func.__module__}.{func.__qualname__}"
    try:
        parameters = tuple(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        parameters = ()
    try:
        source_file = inspect.getsourcefile(func)
        source_line = inspect.unwrap(func).__code__.co_firstlineno
    except (TypeError, AttributeError):
        source_file = None
        source_line = 0
    declaration = ModelDecl(
        name=qualified,
        engine=engine,
        func=func,
        parameters=parameters,
        source_file=source_file,
        source_line=source_line,
        doc=inspect.getdoc(func),
        cells=tuple(cells) if cells else (),
        ports=tuple((ports or {}).items()),
        symbol=symbol,
        source=source,
    )
    with _lock:
        _models[qualified] = declaration
    # The function is returned untouched (the engine must see its real
    # signature); the attributes name it for the engine and any host.
    func.model_name = qualified
    func.engine = engine
    return func


def models(engine: str | None = None) -> list[ModelDecl]:
    """The `@gdsfactory.model` declarations made in this process, by qualified name,
    optionally only those of one engine."""
    with _lock:
        declarations = list(_models.values())
    if engine is not None:
        declarations = [decl for decl in declarations if decl.engine == engine]
    return sorted(declarations, key=lambda decl: decl.name)


def lookup(definition: str, engine: str | None = None) -> Callable[..., object] | None:
    """The model function declared for `definition`, or `None`.

    `definition` is matched by its exact qualified name first, then, when that
    finds nothing, by its leaf: one declaration whose leaf matches (more than
    one, or none, is no match). When `engine` is given, only a declaration for
    that engine matches.
    """
    with _lock:
        declarations = list(_models.values())
    exact = [decl for decl in declarations if decl.name == definition]
    if not exact:
        leaf = definition.rsplit(".", 1)[-1]
        exact = [decl for decl in declarations if decl.name.rsplit(".", 1)[-1] == leaf]
    if engine is not None:
        exact = [decl for decl in exact if decl.engine == engine]
    if len(exact) != 1:
        return None
    return exact[0].func
