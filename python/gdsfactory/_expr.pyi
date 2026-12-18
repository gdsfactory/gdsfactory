class _Expr:
    source: str
    def __init__(self, source: str) -> None: ...

# Like dataclasses.field, this marker stands in for the parameter's annotated
# type only at the declaration site. Callers still see the declared type.
def expr[T: (int, float)](source: str) -> T: ...
