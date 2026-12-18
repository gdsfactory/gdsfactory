# Validate scalar parameters

*Generated from [`notebooks/validate.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/validate.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

Use `@gf.validate` on ordinary Python functions to catch invalid arguments before their bodies run. The base type is still `float` or `int`. The strings inside `Annotated` describe the unit and the conditions a value must satisfy.

Run these cells in order. Try changing a width, sample count or rotation, and compare the resulting error messages.

```gdsf
from typing import Annotated

import gdsfactory as gf
```

## 1. Bound a waveguide width

Each string is either a unit or a predicate. Write `"um", "> 0"`, not `"um > 0"`. The unit alone describes the number without validating it. A dot stands for the current value, so `> 0` is shorthand for `. > 0`.

Bare numbers are already in the declared unit. A unit declaration does **not** convert nanometres into micrometres.

```gdsf
Length = Annotated[float, "um"]
PositiveLength = Annotated[Length, "> 0"]
Width = Annotated[Length, "0.2 <= . <= 0.8"]


@gf.validate
def offset(x: Length) -> float:
    return x


assert offset(-2.0) == -2.0  # A length need not be positive.


@gf.validate
def strip_area(length: PositiveLength, width: Width = 0.5) -> float:
    """Return the area in square micrometres."""
    return length * width


assert strip_area(10) == 5.0
assert strip_area(length=10, width=0.2) == 2.0
print(strip_area(10, width=0.45), "µm²")
```

```gdsf
try:
    strip_area(10, width=450)  # 450 µm, not 450 nm
except ValueError as error:
    print(error)
else:
    raise AssertionError("Expected the width check to fail")
```

## 2. Combine independent checks

A reusable alias can carry more than one string. Every predicate must hold. This splitter needs an even number of outputs, and at least two. For the dimensionless power fraction we use a closed interval. The unit can come before or after the predicates.

```gdsf
EvenCount = Annotated[int, ">= 2", "% 2 == 0"]
Fraction = Annotated[float, "0 <= . <= 1"]


@gf.validate
def power_per_output(
    power: Annotated[float, "mW", ">= 0"],
    outputs: EvenCount,
    *,
    efficiency: Fraction = 1.0,
) -> float:
    """Return the power per output in milliwatts."""
    return power * efficiency / outputs


assert power_per_output(8, 4, efficiency=0.75) == 1.5
for count in (0, 3, 4):
    try:
        print(count, "outputs:", power_per_output(8, count), "mW each")
    except ValueError as error:
        print(error)
```

## 3. Restrict a rotation to right angles

Arithmetic predicates can use the dot explicitly or leave it out at the start. Remainder works well for integer-valued degrees. It is not a tolerance-based check for a decimal manufacturing grid.

```gdsf
@gf.validate
def quarter_turns(angle: Annotated[float, "deg", "% 90 == 0"]) -> int:
    """Return a rotation as a number of quarter turns modulo four."""
    return int(angle / 90) % 4


assert quarter_turns(-90) == 3
for angle in (0, 45, 90, 360):
    try:
        print(angle, "degrees:", quarter_turns(angle), "quarter turns")
    except ValueError as error:
        print(error)
```

## 4. Catch bad defaults immediately

The decorator parses the metadata and checks defaults when the function is defined. This example fails without ever calling the function.

```gdsf
try:

    @gf.validate
    def invalid_radius(radius: PositiveLength = 0.0) -> float:
        return radius

except ValueError as error:
    print(error)
else:
    raise AssertionError("Expected decoration to reject the default")
```

## Scope

String metadata on checked parameters is strict: an unknown unit or a malformed predicate is an error. Non-string metadata is ignored. Predicates require finite scalar arguments, not arrays or return values. Use ordinary Python inside the function for relationships between parameters, such as `inner_radius < outer_radius`. Existing factory decorators do not automatically enable these checks.
