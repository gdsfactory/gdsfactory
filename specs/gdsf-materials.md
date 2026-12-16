# `gdsf-materials` crate

Path: `crates/gdsf-materials`. A UI-free, pure-data Rust library.

The structure of simulation materials, ported from gsim's stack materials
(`gsim.common.stack.materials`). A `MaterialProperties` record is evaluated at a
wavelength or a frequency into a `ResolvedMaterial`, and a project or a PDK
declares its own materials in the format of `DeclaredMaterial` /
`ProjectMaterials`. gsim, in Python, is the oracle: the model tests compare
frozen gsim outputs, every number by its bits.

This crate holds the structure, not the database. The builtin material
database, name lookup, the resolution of a name at a wavelength or a
frequency, Palace materials resolution and `set_material` overrides live in
gsim (a fallback database there); each PDK ships its own material file in the
format below.

It is not `gdsf_types::tech::Material` (a tabulated refractive index for layout
and 3D views), which is unchanged and unrelated.

## Dependencies

`serde`, `serde_json` (features `float_roundtrip` and `preserve_order`, declared
by the crate itself) and `thiserror`. No `gdsf-types`, no PyO3, no filesystem:
it builds on every target, wasm included. There is no embedded data.

## Units

SI: frequency in Hz, conductivity in S/m, relative permittivity and
permeability, dimensionless loss tangent. Lengths are µm. Parameter names carry
the unit (`wavelength_um`, `frequency_hz`); serde names are gsim's (so a
Sellmeier term's `C` is in µm², already squared, and a Lorentzian's `frequency`
and `gamma` are in 1/µm, Meep units; the Rust fields are `c_um2`,
`frequency_per_um`, `gamma_per_um`). `C0 = 299_792_458.0`; a frequency is turned
into a wavelength as `C0 / f * 1e6`, left to right.

## Model (`model.rs`)

- **`MaterialProperties`** — `conductivity`, `permittivity`, `loss_tangent`,
  `permeability` (each `Option<Value3>`), `material_axes`
  (`Option<Vec<Vec<f64>>>`) and `dispersion_models`. It serializes exactly as
  gsim's `to_dict()`: key order kept, `None` and an empty model list left out.
  Unknown keys (a stack entry's `"type"`) are ignored on reading and are not
  part of the value, as in gsim's pydantic model.
- **`Value3`** — `Scalar(f64)` or `List(Vec<f64>)` of any length.
- **`DispersionModel`** — flat, with gsim's field names and its `null`s:
  `type` (`ModelType`: `constant`, `sellmeier`, `cauchy`, `lorentzian`), `axis`,
  the term lists, `permittivity`, `epsilon_inf`, `validity`
  (`ValidityRange`: a frequency or a wavelength range, or neither) and
  `source`. `kind()` gives a typed `ModelKind` view.
- **Validation** — `MaterialProperties::validate(&Value)` and
  `DispersionModel::validate` follow pydantic's lax mode as the oracle shows it:
  numbers may be given as numeric strings or bools, integers become floats,
  `null` is "not given", lists have any length, a model's `permittivity` and
  `epsilon_inf` are at least 1, a `cauchy` model has terms. `Deserialize` is the
  same path. The error (`ValidationError`) names the path and the reason.
- **Evaluation** — `MaterialProperties::evaluate_at_wavelength(wavelength_um)`
  and `evaluate_at_frequency(frequency_hz)` return an `Evaluation`
  (`material: ResolvedMaterial`, `warnings: Vec<MaterialWarning>`) or an
  `EvalError` where gsim raises (`python_class()` names the exception:
  `ValueError`, `ZeroDivisionError`, `OverflowError`, `IndexError`). The
  operation order is gsim's, since it is observable in the last bit: the
  Sellmeier sum starts at `epsilon_inf` and adds in list order, and a
  permittivity is `sqrt(n²)` squared again (the squaring is a multiplication,
  which reproduces the Windows fixture on every platform). Per-axis models are evaluated per
  tensor component; a tensor base permittivity wins over the selected model;
  a wavelength-domain model drops the base conductivity; the first covering
  model wins, then the first without a validity range.
- **`ResolvedMaterial`** — the evaluated values plus `model_type` (several
  types sorted and joined by `/` for per-axis models), `model_source`,
  `within_validity` and `note`. `behavior()` is `Conductive` when the
  conductivity is at least 1e4 S/m and the model type is not exactly an optical
  one. The note is a `NoteKind` enum (`token()` gives a stable spelling); gsim's
  prose is not ported. Warnings are returned as data (`MaterialWarning`, with
  `category()` and `kind()`); nothing prints.

## Declaration format (`project.rs`)

The format a project or a PDK declares its own materials in.
`DeclaredMaterial` has the fields and defaults of the Python `LibraryMaterial`
(`n` 1, `k` 0, `wavelength` 1.55 µm, `thermal_conductivity` 0,
`dielectric_constant` and `conductivity` absent, `aliases`, `note`); an unknown
field is an error, and a field a declaration omits takes its default.
`ProjectMaterials` holds the declared entries in order, read from
(`from_json`) and written to (`to_json`) the `{name: {field: value}}` body of
`gdsf tech`/`tech-write`; `entries()` and `is_empty()` read it back.

It has no database: it does not know what a name resolves to, and does not
merge a declaration over builtin materials. That, with the builtin database,
the name lookup rules, the resolution at a wavelength or a frequency, the
Palace materials map and the `set_material` overrides, is gsim's.

## Tests and fixtures

- `tests/fixtures/model_oracle.json` is cut from the output of a script that
  runs gsim at a pinned commit (gsim `3597a9a8`: `main` `17326e9` plus
  gsim#526); `provenance` records the commit, a clean-tree flag, package
  versions, Python, platform, time and the generator script's hash, and
  `derived` says what was cut. It holds the `validate`, `evaluate` and `sweep`
  sections; a case that used a builtin material carries that record inline. It
  is generated data; gsim is not needed to build or test the crate.
- `tests/model.rs` compares them: `validate` (230 cases), `evaluate` (806 cases)
  and dense sweeps, 0 ulp, and `C0`. Numbers are compared by `f64::to_bits`,
  with the JSON integer/float kind and object key order kept; errors by Python
  class; warnings and notes by kind.
- `project.rs` has unit tests of the declaration format.

## Named divergences

- Notes and warnings are compared by kind, not by text.
- When evaluation fails, the warnings emitted before the failure are not
  returned.
- Python's `**` is the platform C library's `pow`; the fixtures come from
  Windows. The index squaring is a multiplication rather than a `pow`, so it
  agrees with the fixture everywhere; any other one-ulp difference from a
  platform `pow` would be recorded for those cases only.
- Float strings follow pydantic's grammar as found from fixture cases; non-ASCII
  decimal digits and underflow to a subnormal (`OverflowError` in Python) are
  not covered.

## Not here

The builtin material database, name lookup, resolution at a wavelength or a
frequency, Palace materials resolution and `set_material` overrides (all in
gsim), the pdk-schema `MaterialCard` conversion, gsim's overlays, the Meep
helpers, the doped-material builders, `config.json` writing (`gdsf-palace`) and
the Python bindings.
