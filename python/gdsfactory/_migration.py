"""Argument divergence on mirrored callables.

gdsfactory10 mirrors gdsfactory9's import paths, but a
callable's arguments may differ. A mirrored callable that is actually
implemented carries :func:`mirrors`, so a gdsfactory9 keyword it does not
honor is reported instead of silently swallowed.

The argument dispositions speak the mirror ledger's words:

- ``alternative`` maps a gdsfactory9 spelling to a gdsfactory10 alternative (the
  argument-level ``removed-with-alternative``);
- ``pending`` names the gdsfactory9 arguments gdsfactory10 still means to build (the
  argument-level ``pending``);
- ``removed`` maps a gdsfactory9 argument to the reason gdsfactory10 will not carry it
  (the argument-level ``removed``);
- ``review`` maps or names the gdsfactory9 arguments whose disposition needs a
  maintainer's decision (the argument-level ``review``); a mapping attaches a
  recommendation and reason (``"<category>: <reason>"``);
- ``type_divergence`` maps a parameter name (or ``"return"``) to a note
  describing how gdsfactory10's type annotation diverges from gdsfactory9's
  (a review category for type divergences; accepted without runtime warning);
- ``adds`` names the gdsfactory10-only parameters.

Annotated-type markers (:class:`MirrorCategory`, :data:`MirrorAdded`,
:data:`MirrorPending`, :func:`MirrorRemoved`, :func:`MirrorAlternative`,
:func:`MirrorReview`, :func:`MirrorTypeDivergence`) let signatures declare the
same category inline via ``typing.Annotated[T, ...]``.

No gdsfactory10 callable takes a ``**kwargs`` pass-through, so the callable's own
signature is the list of keywords it accepts; decorating one that takes
``**kwargs`` raises ``TypeError``. The decorator warns for every keyword it
does not accept (dropping it before calling the body), and also warns whenever
an argument declared in ``removed`` is passed — even if the parameter is still
kept in the callable's own signature for compatibility.
"""

from __future__ import annotations

import functools
import inspect
import typing
import warnings
from dataclasses import dataclass
from types import FunctionType
from typing import Callable, Iterable, Mapping

__all__ = [
    "GdsfDeprecationWarning",
    "GdsfDivergenceWarning",
    "MirrorAdded",
    "MirrorAlternative",
    "MirrorCategory",
    "MirrorPending",
    "MirrorRemoved",
    "MirrorReview",
    "MirrorTypeDivergence",
    "mirrors",
]


# `GdsfDivergenceWarning` (a `UserWarning`) is defined in the extension, so the
# extension warns without importing the package.
#
from gdsfactory._gdsf import GdsfDivergenceWarning

_Result = typing.TypeVar("_Result")


class GdsfDeprecationWarning(UserWarning):
    """A gdsfactory9 argument gdsfactory10 still accepts, deprecated in favour of a gdsfactory10
    one (a component's `layer`/`width` toward `cross_section`)."""


@dataclass(frozen=True)
class MirrorCategory:
    """``typing.Annotated`` metadata marker declaring a parameter's mirror category."""

    category: str
    detail: str = ""
    recommendation: str = ""


MirrorAdded = MirrorCategory("adds")
MirrorPending = MirrorCategory("pending")


def MirrorRemoved(reason: str) -> MirrorCategory:
    """Mark a parameter as removed in gdsfactory10 (with its removal reason)."""
    return MirrorCategory("removed", detail=reason)


def MirrorAlternative(target: str) -> MirrorCategory:
    """Mark a parameter as replaced by ``target`` in gdsfactory10."""
    return MirrorCategory("alternative", detail=target)


def MirrorReview(recommendation: str = "", reason: str = "") -> MirrorCategory:
    """Mark a parameter as under review, optionally with recommendation & reason."""
    return MirrorCategory("review", detail=reason, recommendation=recommendation)


def MirrorTypeDivergence(detail: str) -> MirrorCategory:
    """Mark a parameter or return annotation whose type diverges from gdsfactory9."""
    return MirrorCategory("type_divergence", detail=detail)


def _normalize_review(
    review: Iterable[str] | Mapping[str, str],
) -> dict[str, str]:
    if isinstance(review, Mapping):
        return {str(k): str(v) for k, v in review.items()}
    return {str(k): "" for k in review}


def mirrors(
    gdsfactory_path: str,
    *,
    alternative: Mapping[str, str] | None = None,
    pending: Iterable[str] = (),
    removed: Mapping[str, str] | None = None,
    review: Iterable[str] | Mapping[str, str] = (),
    type_divergence: Mapping[str, str] | None = None,
    adds: Iterable[str] = (),
) -> Callable[[Callable[..., _Result]], Callable[..., _Result]]:
    """Mark an implemented callable that mirrors ``gdsfactory_path``.

    Any keyword argument the callable does not accept is reported with
    :class:`GdsfDivergenceWarning` and is not passed to the body. ``alternative``
    maps a gdsfactory9 spelling to a gdsfactory10 alternative (usually a parameter, e.g.
    a route's ``layer`` to a ``cross_section``); ``pending`` names the
    gdsfactory9 arguments gdsfactory10 does not implement yet; ``removed`` maps a
    gdsfactory9 argument to the reason gdsfactory10 will not carry it; ``review`` names
    or maps the gdsfactory9 arguments whose disposition awaits a maintainer
    (optionally mapping each argument to ``"<recommended_category>: <reason>"``);
    ``type_divergence`` maps parameter names (or ``"return"``) whose types
    diverge from gdsfactory9 to a short note for review; ``adds`` names the gdsfactory10
    parameters gdsfactory9 does not have. Together they classify every parameter
    of a mirrored callable, so ``gdsf-mirror`` can check nothing is unaccounted
    for. Positional mismatches stay a ``TypeError``.
    """
    alternatives = dict(alternative or {})
    owed = set(pending)
    refused = dict(removed or {})
    under_review = _normalize_review(review)
    type_divergences = dict(type_divergence or {})
    additions = set(adds)

    def decorate(function: Callable[..., _Result]) -> Callable[..., _Result]:
        code = getattr(function, "__code__", None)
        if (
            isinstance(function, FunctionType)
            and code is not None
            and "__signature__" not in function.__dict__
            and "__wrapped__" not in function.__dict__
        ):
            flags = code.co_flags
            if flags & inspect.CO_VARKEYWORDS:
                raise TypeError(
                    f"{function.__qualname__} mirrors {gdsfactory_path} and takes **kwargs; "
                    "name the keywords it accepts"
                )
            names = code.co_varnames
            positional = names[: code.co_argcount]
            accepted = set(positional)
            accepted.update(
                names[code.co_argcount : code.co_argcount + code.co_kwonlyargcount]
            )
            if flags & inspect.CO_VARARGS:
                accepted.add(names[code.co_argcount + code.co_kwonlyargcount])
            positional_refused = [
                (idx, name) for idx, name in enumerate(positional) if name in refused
            ]
        else:
            parameters = list(inspect.signature(function).parameters.values())
            if any(p.kind is p.VAR_KEYWORD for p in parameters):
                raise TypeError(
                    f"{function.__qualname__} mirrors {gdsfactory_path} and takes **kwargs; "
                    "name the keywords it accepts"
                )
            accepted = {p.name for p in parameters}
            positional_refused = [
                (idx, p.name)
                for idx, p in enumerate(parameters)
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                and p.name in refused
            ]

        safe_keys = accepted - set(refused)
        first_refused_position = (
            positional_refused[0][0] if positional_refused else None
        )

        @functools.wraps(function)
        def wrapper(*args: object, **kwargs: object) -> _Result:
            if (
                first_refused_position is None or len(args) <= first_refused_position
            ) and kwargs.keys() <= safe_keys:
                return function(*args, **kwargs)
            if positional_refused:
                for idx, name in positional_refused:
                    if idx < len(args):
                        warnings.warn(
                            f"{gdsfactory_path} argument `{name}` is not honored by "
                            f"gdsfactory10's {function.__qualname__}; gdsfactory10 has removed it: "
                            f"{refused[name]}",
                            GdsfDivergenceWarning,
                            stacklevel=2,
                        )
            if kwargs:
                for key in list(kwargs):
                    if key in accepted and key not in refused:
                        continue
                    if alternatives.get(key) in accepted:
                        hint = f"; try `{alternatives[key]}` instead"
                    elif key in alternatives:
                        hint = f"; gdsfactory10's alternative is `{alternatives[key]}`"
                    elif key in owed:
                        hint = "; not implemented by gdsfactory10 yet"
                    elif key in under_review:
                        note = under_review[key]
                        hint = (
                            f"; gdsfactory10 has not decided whether to carry it ({note})"
                            if note
                            else "; gdsfactory10 has not decided whether to carry it"
                        )
                    elif key in refused:
                        hint = f"; gdsfactory10 has removed it: {refused[key]}"
                    else:
                        hint = ""
                    warnings.warn(
                        f"{gdsfactory_path} argument `{key}` is not honored by "
                        f"gdsfactory10's {function.__qualname__}{hint}",
                        GdsfDivergenceWarning,
                        stacklevel=2,
                    )
                    if key not in accepted:
                        del kwargs[key]
            return function(*args, **kwargs)

        wrapper.__gdsf_mirrors__ = {
            "path": gdsfactory_path,
            "alternative": alternatives,
            "pending": sorted(owed),
            "removed": refused,
            "review": dict(sorted(under_review.items())),
            "type_divergence": dict(sorted(type_divergences.items())),
            "adds": sorted(additions),
        }
        return wrapper

    return decorate
