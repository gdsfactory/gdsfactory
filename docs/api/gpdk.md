# gpdk

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

3 mirrored callable(s) · 0 with runnable examples.

## `gdsfactory.gpdk.simulation_settings.si`

```python
def si(wav: NDArray[np.float64], wavelengths: list[float] = wavelengths, refractive_index: list[float] = refractive_indices_silicon) -> npt.NDArray[np.float64]
```

*Source: [`python/gdsfactory/gpdk/simulation_settings.py:128`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/gpdk/simulation_settings.py#L128)*

Silicon's refractive index at `wav` (um), interpolated.

Raises ``ValueError`` when `wav` falls outside `wavelengths`, as gdsfactory9's.

Args:
    wav: wavelength (um) to interpolate.
    wavelengths: tabulated wavelengths (um); defaults to `wavelengths`.
    refractive_index: refractive index at each of `wavelengths`; defaults to
        `refractive_indices_silicon`.

Returns:
    Result of type `npt.NDArray[np.float64]`.

## `gdsfactory.gpdk.simulation_settings.sin`

```python
def sin(wav: NDArray[np.float64], wavelengths: list[float] = wavelengths, refractive_index: list[float] = refractive_indices_nitride) -> npt.NDArray[np.float64]
```

*Source: [`python/gdsfactory/gpdk/simulation_settings.py:172`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/gpdk/simulation_settings.py#L172)*

Nitride's refractive index at `wav` (um), interpolated.

Raises ``ValueError`` when `wav` falls outside `wavelengths`, as gdsfactory9's.

Args:
    wav: wavelength (um) to interpolate.
    wavelengths: tabulated wavelengths (um); defaults to `wavelengths`.
    refractive_index: refractive index at each of `wavelengths`; defaults to
        `refractive_indices_nitride`.

Returns:
    Result of type `npt.NDArray[np.float64]`.

## `gdsfactory.gpdk.simulation_settings.sio2`

```python
def sio2(wav: NDArray[np.float64], wavelengths: list[float] = wavelengths, refractive_index: list[float] = refractive_indices_oxide) -> npt.NDArray[np.float64]
```

*Source: [`python/gdsfactory/gpdk/simulation_settings.py:150`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/gpdk/simulation_settings.py#L150)*

Oxide's refractive index at `wav` (um), interpolated.

Raises ``ValueError`` when `wav` falls outside `wavelengths`, as gdsfactory9's.

Args:
    wav: wavelength (um) to interpolate.
    wavelengths: tabulated wavelengths (um); defaults to `wavelengths`.
    refractive_index: refractive index at each of `wavelengths`; defaults to
        `refractive_indices_oxide`.

Returns:
    Result of type `npt.NDArray[np.float64]`.
