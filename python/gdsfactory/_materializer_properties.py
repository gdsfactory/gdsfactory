"""Explicit materializer metadata, evaluated against the configuration only."""

import inspect
import math
from collections.abc import Callable

from ._defaults import compile_defaults
from ._expr import _Expr


def _map_properties(
    properties: dict[str, object], expression: Callable[[_Expr], object]
) -> dict[str, object]:
    def visit(value: object) -> object:
        if isinstance(value, _Expr):
            return expression(value)
        if isinstance(value, (tuple, list)):
            return [visit(item) for item in value]
        if isinstance(value, dict):
            return _map_properties(value, expression)
        if value is None or isinstance(value, (str, bool, int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("materializer properties must be finite")
            return value
        raise TypeError(
            f"materializer properties must be JSON values or gf.expr, got {type(value).__name__}"
        )

    if not all(isinstance(key, str) for key in properties):
        raise TypeError("materializer property keys must be strings")
    return {key: visit(value) for key, value in properties.items()}


def compile_properties(
    properties: dict[str, object], signature: inspect.Signature, qualified: str
) -> Callable[[dict[str, object]], dict[str, object]]:
    """Compile property leaves as extra numeric outputs of the default resolver.

    Keep these private slots out of the factory signature, body and store key.
    A property can reference configuration parameters, never another property.
    """
    expressions: dict[_Expr, str] = {}

    def collect(expression: _Expr) -> _Expr:
        expressions[expression] = ""
        return expression

    template = _map_properties(properties, collect)
    if not expressions:
        return lambda arguments: _map_properties(template, collect)

    parameters = list(signature.parameters.values())
    sources = " ".join(expr.source for expr in expressions)
    for i, expr in enumerate(expressions):
        name = f"_property_{i}"
        while name in signature.parameters or name in sources:
            name += "_"
        expressions[expr] = name
        parameters.append(
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=expr)
        )
    _, resolve = compile_defaults(signature.replace(parameters=parameters), qualified)
    outputs = {name: expr for expr, name in expressions.items()}

    def evaluate(arguments: dict[str, object]) -> dict[str, object]:
        values = {**arguments, **outputs}
        resolve(values)
        return _map_properties(template, lambda expr: values[expressions[expr]])

    return evaluate
