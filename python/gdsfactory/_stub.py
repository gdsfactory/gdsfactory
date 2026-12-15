"""Explicit stubs for gdsfactory9 names gdsfactory10 has not built yet.

A stub is a marker, not a bare ``raise``: one decorator covers functions and
classes, it guarantees a call raises, it carries a free-string reason tag and
optional outcome/divergence notes, and it registers itself so the whole set is
a queryable **decision queue** rather than a list of anonymous failures.

    from gdsfactory._stub import stub

    @stub(reason="needs: routing op", outcome="port")
    def select_ports(ports, *args, **kwargs):
        \"\"\"gdsfactory9's ``select_ports``; gdsfactory10 has no port selector yet.\"\"\"

On a class the decorator mutates and returns the *same* class, so subclassing
and ``issubclass(mine, Stub)`` keep working; on a function it wraps and keeps
the signature (``functools.wraps``).
"""

from __future__ import annotations

import abc
import functools
import inspect
import typing
from dataclasses import dataclass
from typing import Callable

__all__ = ["Stub", "StubError", "StubRecord", "registry", "stub", "stub_value"]


_T = typing.TypeVar("_T")
_F = typing.TypeVar("_F", bound=Callable[..., object])


class StubError(NotImplementedError):
    """Raised by every stub, so ``except NotImplementedError`` still catches it."""


@dataclass(frozen=True)
class StubRecord:
    """One stub, as the decision queue records it."""

    name: str  # the gdsfactory10 qualified name, e.g. "gdsfactory.snap.assert_on_grid"
    kind: str  # "function" or "class"
    reason: str = ""  # a free-string reason tag, e.g. "needs: routing op"
    outcome: str = ""  # "port" | "re-model" | "migrate" | ""
    diverges: str = ""  # how the real thing will differ from gdsfactory
    doc: str = ""  # the first docstring line


_REGISTRY: dict[str, StubRecord] = {}


def registry() -> dict[str, StubRecord]:
    """Every stub declared so far, keyed by qualified name."""
    return dict(_REGISTRY)


def _qualified(obj: object) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"


def _record(obj: object, kind: str, reason: str, outcome: str, diverges: str) -> None:
    doc = (getattr(obj, "__doc__", None) or "").strip().splitlines()
    _REGISTRY[_qualified(obj)] = StubRecord(
        _qualified(obj), kind, reason, outcome, diverges, doc[0] if doc else ""
    )


def _message(name: str) -> str:
    record = _REGISTRY.get(name)
    notes = []
    if record is not None:
        if record.reason:
            notes.append(f"reason: {record.reason}")
        if record.diverges:
            notes.append(f"diverges: {record.diverges}")
    where = name
    tail = f" ({'; '.join(notes)})" if notes else ""
    return f"{name} is a gdsfactory10 stub and is not implemented yet (mirrors {where}){tail}"


class Stub(metaclass=abc.ABCMeta):
    """Virtual base for stubbed classes so ``issubclass(mine, Stub)`` holds.

    A stubbed class is ``register``ed here rather than made to derive from it:
    ``__bases__`` cannot be extended on the common ``class X: ...`` (the
    deallocator differs from ``object``), whereas a virtual subclass gives the
    same ``issubclass``/``isinstance`` answer without changing the real bases.
    """

    __gdsf_stub__ = True

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise StubError(_message(_qualified(type(self))))


def _raising_init(self: object, *args: object, **kwargs: object) -> None:
    raise StubError(_message(_qualified(type(self))))


def _mark_class(cls: type, reason: str, outcome: str, diverges: str) -> type:
    cls.__gdsf_stub__ = True  # type: ignore[attr-defined]
    _record(cls, "class", reason, outcome, diverges)
    try:
        cls.__init__ = _raising_init  # type: ignore[method-assign]
    except (AttributeError, TypeError):
        pass
    if not issubclass(cls, Stub):
        try:
            Stub.register(cls)
        except TypeError:
            pass
    return cls


def _mark_function(
    fn: Callable[..., _T], reason: str, outcome: str, diverges: str
) -> Callable[..., _T]:
    name = _qualified(fn)
    _record(fn, "function", reason, outcome, diverges)

    @functools.wraps(fn)
    def wrapper(*args: object, **kwargs: object) -> typing.Never:
        raise StubError(_message(name))

    wrapper.__gdsf_stub__ = True  # type: ignore[attr-defined]
    return wrapper


@typing.overload
def stub(
    arg: _F, /, *, reason: str = "", outcome: str = "", diverges: str = ""
) -> _F: ...


@typing.overload
def stub(
    arg: None = None, /, *, reason: str = "", outcome: str = "", diverges: str = ""
) -> Callable[[_F], _F]: ...


def stub(
    arg: _F | None = None, /, *, reason: str = "", outcome: str = "", diverges: str = ""
) -> _F | Callable[[_F], _F]:
    """Mark a function or class as a stub.

    Bare (``@stub``) or called (``@stub(reason="needs: pdk")``). A class is
    mutated in place and returned, so subclassing and ``issubclass`` keep
    working.
    """

    def apply(obj: _F) -> _F:
        if inspect.isclass(obj):
            return typing.cast(_F, _mark_class(obj, reason, outcome, diverges))
        return typing.cast(_F, _mark_function(obj, reason, outcome, diverges))

    return apply if arg is None else apply(arg)


class _StubValue:
    """A stubbed module-level value: any attribute access or call raises."""

    __gdsf_stub__ = True

    def __init__(self, name: str) -> None:
        object.__setattr__(self, "_gdsf_name", name)

    def __getattr__(self, item: str) -> typing.Never:
        raise StubError(_message(self._gdsf_name))

    def __call__(self, *args: object, **kwargs: object) -> typing.Never:
        raise StubError(_message(self._gdsf_name))

    def __repr__(self) -> str:
        return f"<gdsfactory10 stub {self._gdsf_name}>"


def stub_value(name: str) -> _StubValue:
    """A stub for a module-level value (a global, a logger), so that reading a
    member or calling it raises, not just instantiating."""
    _REGISTRY[name] = StubRecord(name, "value")
    return _StubValue(name)
