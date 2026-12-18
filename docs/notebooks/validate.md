# Validate scalars, containers and arrays

*Generated from [`notebooks/validate.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/validate.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

Use `typing.Annotated` to declare a unit and the conditions a number must satisfy. **`@gf.xsection`, `@gf.cell` and `@gf.materializer` check these conditions automatically.** No second decorator is needed.

We'll define a waveguide profile, draw a straight section, then route a span with the same profile. Run the cells in order.

```gdsf
from typing import Annotated

import gdsfactory as gf
```

## 1. Define a cross-section with `@gf.xsection`

Start with the constraint directly in the function signature. In `Annotated[float, "um", "0.2 <= . <= 0.8"]`, the base type is `float`, the unit is micrometres, and the dot stands for the width. Both endpoints are allowed.

Each string is either a unit or a predicate. A unit alone describes a value without checking or converting it. Passing `450` means 450 µm, not 450 nm.

```gdsf
@gf.xsection
def strip_profile(
    width: Annotated[float, "um", "0.2 <= . <= 0.8"] = 0.5,
) -> gf.CrossSection:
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

Repeat the width constraint and add a positive length. The shorthand `"> 0"` means `". > 0"`. Defaults are checked at decoration, and arguments are checked before cache lookup.

```gdsf
@gf.cell
def strip_section(
    length: Annotated[float, "um", "> 0"] = 10.0,
    width: Annotated[float, "um", "0.2 <= . <= 0.8"] = 0.5,
) -> gf.Component:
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

## 3. Give repeated annotations a name

The same width limits now appear in two signatures. Define them once as a type alias so the limits stay in sync. You can build on another alias: `Length` supplies the unit, and `Width` adds the bounds. The resulting annotation is identical to the inline version above.

```gdsf
Length = Annotated[float, "um"]
Width = Annotated[Length, "0.2 <= . <= 0.8"]
PositiveLength = Annotated[Length, "> 0"]

assert Width == Annotated[float, "um", "0.2 <= . <= 0.8"]
```

## 4. Validate a pair of widths

Reuse `Width` inside a tuple to draw two parallel waveguides. The signature requires exactly two widths. For any number of widths, use `tuple[Width, ...]`. Each position can also have a different annotation, for example `tuple[PositiveLength, Width]`.

```gdsf
@gf.cell
def strip_pair(widths: tuple[Width, Width] = (0.4, 0.5)) -> gf.Component:
    c = gf.Component()
    for i, width in enumerate(widths):
        ref = c << strip_section(width=width)
        ref.movey(i * 3.0)
    return c


pair = strip_pair(widths=(0.45, 0.6))
print(pair.name)

try:
    strip_pair(widths=(0.45, 1.2))
except ValueError as error:
    print(error)
    assert "widths[1]" in str(error)
else:
    raise AssertionError("Expected an invalid second width")
```

## 5. Configure a routing pass with `@gf.materializer`

A partial pass can draw a batch of spines and return the rest for another pass. Here the batch size must be at least two **and** even. Both `.configure()` and direct placement check the configuration, not the component or the spines.

```gdsf
from gdsfactory._materializers import place_extrude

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

Reuse `PositiveLength` and `Width` on an ordinary Python function with `@gf.validate`. It uses the same checks and passes the original numbers through. `@gf.model` only registers a model and does not impose scalar checks on numerical inputs such as arrays or JAX tracers.

```gdsf
@gf.validate
def strip_area(length: PositiveLength, width: Width) -> float:
    return length * width


assert strip_area(10, 0.45) == 4.5
```

## Derive a default with `gf.expr`

For two identical waveguides, the centre-to-centre pitch is usually the width plus the edge-to-edge gap. Unlike a predicate, a default is **overridable**. Passing an explicit pitch replaces that formula, and the span is then computed from the new pitch.

The same syntax works in `@gf.cell`, `@gf.xsection`, `@gf.materializer` and `@gf.validate`. Formulas use named scalar inputs, not the dot. They do not convert units.

```gdsf
@gf.validate
def pair_dimensions(
    width: Width = 0.5,
    gap: PositiveLength = 0.25,
    pitch: PositiveLength = gf.expr("width + gap"),
    span: PositiveLength = gf.expr("pitch + width"),
) -> tuple[float, float]:
    return pitch, span


assert pair_dimensions() == (0.75, 1.25)
assert pair_dimensions(gap=0.5) == (1.0, 1.5)
assert pair_dimensions(pitch=1.5) == (1.5, 2.0)
print(pair_dimensions(width=0.75))
```

## Check lists and mapping values

Suppose we want one total width per port group. In `dict[str, list[Width]]`, the rule applies to each width, not the group names. The error path tells us which group and which element failed.

For homogeneous data, `Annotated[list[float], "um", "0.2 <= . <= 0.8"]` means the same as `list[Width]`. Use `Sequence[Width]` or `Mapping[str, Width]` from `collections.abc` to accept multiple container implementations.

```gdsf
@gf.validate
def total_widths(widths: dict[str, list[Width]]) -> dict[str, float]:
    return {group: sum(values) for group, values in widths.items()}


print(total_widths({"input": [0.4], "output": [0.3, 0.5]}))

try:
    total_widths({"input": [0.4], "output": [0.3, -0.2]})
except ValueError as error:
    print(error)
    assert "widths['output'][1]" in str(error)
else:
    raise AssertionError("Expected an invalid output width")
```

## Check a wavelength sweep with NumPy

A numerical function often accepts either one wavelength or a whole sweep. Put the constraint around the union so it applies to both. The dot still means **one value**: every element must satisfy the same bounds.

Use `np.ndarray` for real arrays of any supported numeric dtype or `numpy.typing.NDArray[np.float64]` to require double precision. The function gets the original array, not a converted copy.

```gdsf
import numpy as np


@gf.validate
def frequency_thz(
    wavelength: Annotated[float | np.ndarray, "um", "1.2 <= . <= 1.7"],
) -> float | np.ndarray:
    """Convert vacuum wavelength in micrometres to frequency in THz."""
    return 299.792458 / wavelength


print(frequency_thz(1.55))
wavelengths = np.linspace(1.5, 1.6, 5)
print(frequency_thz(wavelengths))
```

If a sweep fails, the error identifies the first invalid element in row-major order. Here the second row contains a wavelength outside the supported range.

```gdsf
try:
    frequency_thz(np.array([[1.3, 1.4], [1.9, 1.5]]))
except ValueError as error:
    print(error)
    assert "wavelength[1, 0]" in str(error)
else:
    raise AssertionError("Expected a wavelength error")
```

Array checks are for ordinary functions decorated with `@gf.validate`. They don't add array parameters to stored factories, check shapes or convert JAX tracers to NumPy.

## Optional: choose where to validate JAX inputs

Use `jax.Array` explicitly, or `float | np.ndarray | jax.Array` for a function that accepts all three. Validation of a concrete JAX array may synchronize the device and copy values to the host. The function still receives the original array.

**Decorator order matters.** Put `@gf.validate` outside `@jax.jit` to check concrete inputs on every ordinary call. With `@jax.jit` outside, the validator sees tracers instead of values during compilation. It skips their value predicates without inserting checks into the compiled program. Concrete arguments in the same call are still checked.

The cell below runs if JAX is installed. Both functions square their inputs, but only the first rejects a negative input.

```gdsf
try:
    from importlib import import_module

    jax = import_module("jax")
    jnp = import_module("jax.numpy")
except ImportError:
    print("JAX is optional. Run this example in a kernel with JAX installed.")
else:

    @gf.validate
    @jax.jit
    def checked_square(x: Annotated[jax.Array, "> 0"]) -> jax.Array:
        return x**2

    @jax.jit
    @gf.validate
    def traced_square(x: Annotated[jax.Array, "> 0"]) -> jax.Array:
        return x**2

    x = jnp.array([-2.0])
    try:
        checked_square(x)
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("Expected the concrete input to be checked")

    assert traced_square(x).item() == 4.0
```
