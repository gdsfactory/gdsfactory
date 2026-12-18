# Validate scalar parameters

*Generated from [`notebooks/validate.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/validate.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

Use `typing.Annotated` to declare a unit and the conditions a number must satisfy. **`@gf.xsection`, `@gf.cell` and `@gf.materializer` check these conditions automatically.** No second decorator is needed.

We'll define a waveguide profile, draw a straight section, then route a span with the same profile. Run the cells in order.

```gdsf
from typing import Annotated

import gdsfactory as gf
from gdsfactory._materializers import place_extrude

Length = Annotated[float, "um"]
Width = Annotated[Length, "0.2 <= . <= 0.8"]
PositiveLength = Annotated[Length, "> 0"]
```

Each string is either a unit or a predicate. Write `"um", "> 0"`, not `"um > 0"`. A unit alone describes a value without checking or converting it. A dot stands for the input, so `> 0` means `. > 0`. The unit can come before or after the predicates.

## 1. Define a cross-section with `@gf.xsection`

Our strip supports widths from 0.2 to 0.8 µm, including both endpoints. Bare values are already in micrometres.

```gdsf
@gf.xsection
def strip_profile(width: Width = 0.5) -> gf.CrossSection:
    half = width / 2
    return gf.CrossSection("strip_profile", [((1, 0), -half, half)], domain="optical")


xs = strip_profile(width=0.45)
assert xs.width == 0.45

try:
    strip_profile(width=450)  # 450 µm, not 450 nm
except ValueError as error:
    print(error)
else:
    raise AssertionError("Expected a width error")
```

## 2. Draw a straight with `@gf.cell`

Reuse `Width` and require a positive length. Defaults are checked at decoration. Each call is checked before the cell cache is consulted, even if the body doesn't run.

```gdsf
@gf.cell
def strip_section(length: PositiveLength = 10.0, width: Width = 0.5) -> gf.Component:
    c = gf.Component()
    gf.extrude(c, strip_profile(width), [(0, 0), (length, 0)], ports=("o1", "o2"))
    return c


straight = strip_section(length=20, width=0.45)
print(straight.name)

try:
    strip_section(length=0)
except ValueError as error:
    print(error)
else:
    raise AssertionError("Expected a length error")
```

## 3. Configure a routing pass with `@gf.materializer`

A partial pass can draw a batch of spines and return the rest for another pass. Here the batch size must be at least two **and** even. Both `.configure()` and direct placement check the configuration, not the component or the spines.

```gdsf
EvenCount = Annotated[int, ">= 2", "% 2 == 0"]


@gf.materializer(domain="optical")
def draw_batch(
    c: gf.Component, spines: list[gf.Spine], batch_size: EvenCount = 2
) -> list[gf.Spine]:
    leftovers = place_extrude(c, spines[:batch_size])
    return leftovers + spines[batch_size:]


route = gf.Component()
spans = [gf.Spine([(0, y), (20, y)], xs, xs) for y in (0, 5, 10)]
configured = draw_batch.configure(batch_size=2)
remaining = configured.place(route, spans)
assert len(remaining) == 1
print(len(remaining), "span left for the next pass")

for count in (0, 3):
    try:
        draw_batch.configure(batch_size=count)
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("Expected a batch size error")
```

## Other functions

For an ordinary Python function, opt in with `@gf.validate`. It uses the same checks and passes the original numbers through. `@gf.model` only registers a model and does not impose scalar checks on numerical inputs such as arrays or JAX tracers.

```gdsf
@gf.validate
def strip_area(length: PositiveLength, width: Width) -> float:
    return length * width


assert strip_area(10, 0.45) == 4.5
```
