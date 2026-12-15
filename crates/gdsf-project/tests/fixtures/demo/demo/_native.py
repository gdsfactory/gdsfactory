"""Local stand-ins for the native model descriptors the demo's models return.

The open SDK records a `@gf.model` declaration and never runs its body; a
downstream extension's runtime interprets what the body returns. These
stand-ins return that as plain data, so the fixture needs nothing beyond the
open SDK.
"""

from collections.abc import Callable


class _Constructors(type):
    """Every attribute is a constructor returning the call as plain data."""

    def __getattr__(cls, kind: str) -> Callable[..., dict[str, object]]:
        def construct(*args: object, **kwargs: object) -> dict[str, object]:
            return {"model": cls.__name__, "kind": kind, "args": args, "kwargs": kwargs}

        return construct

    def __call__(cls, *args: object, **kwargs: object) -> dict[str, object]:
        return {"model": cls.__name__, "kind": "direct", "args": args, "kwargs": kwargs}


class NativeElectricalModel(metaclass=_Constructors):
    """An electrical model descriptor."""


class NativeOpticalModel(metaclass=_Constructors):
    """An optical model descriptor."""


class NativeOpticalSource(metaclass=_Constructors):
    """A placed optical source descriptor."""
