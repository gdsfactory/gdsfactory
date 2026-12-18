"""Compile the parameter graph once; resolve only omitted arguments per call."""

import inspect
import math
from collections.abc import Callable
from graphlib import CycleError, TopologicalSorter

from ._expr import _Expr
from ._gdsf import _DefaultExpression, _ScalarAnnotation
from ._validate import _metadata


def compile_defaults(
    signature: inspect.Signature, qualified: str
) -> tuple[inspect.Signature, Callable[[dict[str, object]], None]]:
    parameters = signature.parameters
    graph: TopologicalSorter[str] = TopologicalSorter()
    expressions: dict[str, tuple[_DefaultExpression, list[str], str]] = {}
    for name, param in parameters.items():
        if not isinstance(param.default, _Expr):
            continue
        source = param.default.source
        try:
            expression = _DefaultExpression(source)
        except ValueError as error:
            raise ValueError(f"{qualified}.{name}: {source!r}: {error}") from error
        names = expression.names()
        for dependency in names:
            if dependency in parameters:
                graph.add(name, dependency)
            elif dependency != "pi":
                raise ValueError(
                    f"{qualified}.{name}: unknown parameter {dependency!r} in {source!r}"
                )
        graph.add(name)
        expressions[name] = expression, names, source

    try:
        order = list(graph.static_order())
    except CycleError as error:
        cycle = " -> ".join(error.args[1])
        raise ValueError(
            f"{qualified}: circular expression defaults: {cycle}"
        ) from error

    # The store needs concrete defaults for the default realization. Keep the
    # original signature for binding so an override can change its dependents.
    units: dict[str, str | None] = {}
    plan = []
    for name in order:
        parameter = parameters[name]
        base, metadata = _metadata(parameter.annotation)
        if base is inspect.Parameter.empty:
            # An unannotated required input is checked when it is supplied.
            if name in expressions or parameter.default is inspect.Parameter.empty:
                base = float
            else:
                base = type(parameter.default)
        if base not in (int, float, "int", "float"):
            raise TypeError(
                f"{qualified}.{name}: expression parameters must be int or float"
            )
        unit = _ScalarAnnotation(metadata).unit() if metadata else None
        if name in expressions:
            expression, names, source = expressions[name]
            # No dimensional arithmetic yet. Carry known units through chains
            # so an intermediate without a declaration cannot hide mixed scales.
            for dependency in names:
                other = units.get(dependency)
                if unit and other and unit != other:
                    raise ValueError(
                        f"{qualified}.{name}: mixed units {unit} and {other} in {source!r}"
                    )
                unit = unit or other
            plan.append((name, expression, names, source, base in (int, "int")))
        units[name] = unit

    def resolve(arguments: dict[str, object]) -> None:
        for name, expression, names, source, integer in plan:
            if not isinstance(arguments[name], _Expr):
                continue
            if arguments[name] is not parameters[name].default:
                raise TypeError(
                    f"{qualified}.{name}: gf.expr is only valid as a default"
                )
            inputs = []
            for dependency in names:
                if dependency == "pi" and dependency not in parameters:
                    inputs.append(math.pi)
                    continue
                if dependency not in arguments or (
                    dependency in expressions
                    and isinstance(arguments[dependency], _Expr)
                ):
                    # Required inputs of ordinary functions have no default.
                    # Their dependents are checked on calls, not at decoration.
                    break
                value = arguments[dependency]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(
                        f"{qualified}.{name}: {dependency} must be a real scalar"
                    )
                if isinstance(value, int) and abs(value) > 2**53:
                    raise ValueError(
                        f"{qualified}.{dependency}: integer outside ±2**53"
                    )
                inputs.append(value)
            else:
                try:
                    result = expression.evaluate(inputs)
                except ValueError as error:
                    raise ValueError(
                        f"{qualified}.{name}: {source!r}: {error}"
                    ) from error
                if integer and (not result.is_integer() or abs(result) > 2**53):
                    raise ValueError(
                        f"{qualified}.{name}: {source!r} did not produce an exact integer"
                    )
                arguments[name] = int(result) if integer else result

    defaults = {
        p.name: p.default
        for p in parameters.values()
        if p.default is not inspect.Parameter.empty
    }
    resolve(defaults)
    concrete = signature.replace(
        parameters=[
            p.replace(default=defaults[p.name]) if p.name in expressions else p
            for p in parameters.values()
        ]
    )
    return concrete, resolve
