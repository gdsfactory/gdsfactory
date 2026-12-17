# Removed, with an alternative

These names are **not carried** by gdsfactory10, and the refusal names what to use
instead. They are almost all types from **kfactory** or **klayout**, which gdsfactory10
deliberately does not depend on: where gdsfactory9 exposes such a type, gdsfactory10
exposes its own model in its place.

## What to use instead

| gdsfactory9 (kfactory / klayout) | gdsfactory10 |
| --- | --- |
| `Pin`, `DPin`, `ProtoPin`, `Pins` | `Port` — gdsfactory10's ports are the interface |
| `AsymmetricCrossSection`, `SymmetricCrossSection` | `CrossSection` — a band list, symmetric or not |
| `LayerEnum` | the layer map / `technology.Layer` |
| `Constants` | the `Pdk` and `gpdk` layer map |
| `Schematic` | the recorded circuit (`Component.get_circuit()`) |
| `LoopPosition`, `LoopSide`, `PathLengthConfig` | no direct counterpart; gdsfactory10's routers take these as explicit arguments |

The common case — placing a child and reading its ports — is
`Component.add_ref`/`<<` returning an `Instance`.

## The list

<!-- gen:alternatives:start -->

*Generated from [`mirror.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/mirror.toml) by `just docs-gen`; do not edit by hand.*

### gdsfactory10 does not depend on kfactory/klayout

!!! abstract "Use instead"
    **The gdsfactory10 types.**

| name | kind |
| --- | --- |
| `gdsfactory.AsymmetricCrossSection` | class |
| `gdsfactory.Constants` | class |
| `gdsfactory.DPin` | class |
| `gdsfactory.LayerEnum` | class |
| `gdsfactory.Pin` | class |
| `gdsfactory.ProtoPin` | class |
| `gdsfactory.Schematic` | class |
| `gdsfactory.SymmetricCrossSection` | class |
| `gdsfactory.cross_section.AsymmetricCrossSection` | class |
| `gdsfactory.cross_section.SymmetricCrossSection` | class |
| `gdsfactory.routing.LoopPosition` | class |
| `gdsfactory.routing.LoopSide` | class |
| `gdsfactory.routing.PathLengthConfig` | class |
| `gdsfactory.typings.LayerEnum` | class |
| `gdsfactory.typings.Pin` | class |
| `gdsfactory.typings.Pins` | class |

### Use gf.Technology with a module-level TECH binding.

| name | kind |
| --- | --- |
| `gdsfactory.Pdk` | class |
| `gdsfactory.pdk.Pdk` | class |

### Use gf.get_technology() inside the build.

| name | kind |
| --- | --- |
| `gdsfactory.get_active_pdk` | function |
| `gdsfactory.pdk.get_active_pdk` | function |

### Use gf.gpdk.TECH.

| name | kind |
| --- | --- |
| `gdsfactory.gpdk.get_generic_pdk` | function |

<!-- gen:alternatives:end -->
