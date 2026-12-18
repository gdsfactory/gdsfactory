"""Symbolic parameter defaults, resolved by the enclosing decorator."""

from dataclasses import dataclass


@dataclass(frozen=True)
class _Expr:
    source: str

    def __repr__(self) -> str:
        return f"gf.expr({self.source!r})"


def expr(source: str) -> _Expr:
    """Derive an omitted numeric argument from other parameters.

    Use `pitch: float = gf.expr("width + gap")` on `@gf.cell`, `@gf.xsection`,
    `@gf.materializer` or `@gf.validate`. An explicit argument overrides the
    formula. Arithmetic uses the declared numbers without unit conversion.
    """
    return _Expr(source)
