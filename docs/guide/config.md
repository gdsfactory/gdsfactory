# Configuration

gdsfactory9 configures itself through a **global**: `CONF`, a mutable
process-wide singleton you can seed from a `.env` file and then overwrite at
import time (`gf.CONF.max_cellname_length = 9`), together with a set of fixed
paths (`gf.config.PATH`, `GDSDIR_TEMP`, `diff_path`, …). Every part of the
library reads those globals.

gdsfactory10 has **no global config and no global paths**. Settings live where the work
lives: with the **project** and its **store**, and with the **build** that runs a
set of cells. `gf.CONF` survives only as a compatibility namespace that
gdsfactory10 never reads, and reaching for `gf.config.PATH` raises a
`MigrationError` (an `ImportError`) that names the replacement, so
gdsfactory-derived code fails loudly rather than quietly reading a stale
default.

What a caller can actually configure is therefore small and explicit: which
store the SDK uses, and the constants a `Pdk` declares. This page shows both.

The blocks below run in your browser: each one is executed by CPython in
WebAssembly with the gdsfactory10 Python extension, sharing one namespace top to bottom.
Press **Run** to replay any block.

## No global config

There is no `.env` file and no config singleton. `gf.CONF` still exists so that
gdsfactory9 code imports, but only as a compatibility namespace: it hands back
what you set on it, gdsfactory10 never reads it, and a name you never set reads
back as `None` with a `GdsfDivergenceWarning` (see
[gf.CONF namespace](../migration/divergences/conf-namespace.md)):

```gdsf
import warnings

import gdsfactory as gf

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print(gf.CONF.max_cellname_length)
print(caught[0].message)
```

The global **paths** are gone the same way. A project and its store own their
paths, so the SDK exposes no `PATH`, `GDSDIR_TEMP`, `diff_path` or `home`:

```gdsf
try:
    gf.config.PATH
except ImportError as error:
    print(error)
```

## The store is the project's configuration

The nearest thing gdsfactory10 has to a global setting is *which store a project reads
and writes*, and even that is reported, not configured in a singleton.
`gf.store_path()` says which store the SDK is using right now:

```gdsf
gf.store_path()
```

A caller who wants a different store — a throwaway one for an experiment, or a
specific project directory — opens it explicitly. Opening a store also fixes the
project root that cell definitions are recorded against:

```gdsf
import os
import tempfile

gf.open_store(os.path.join(tempfile.mkdtemp(), "store.gdsf"))
gf.store_path()
```

The store is a durable, content-addressed cache: cells, cross-sections and the
project's process are keyed by content and persisted between runs.
`gf.definitions()` lists what it holds and `gf.revision()` counts the write
transactions committed to it:

```gdsf
gf.definitions(), gf.revision()
```

## The build's context

A **build** is one pass that produces cells, and it has one context: the project
found by walking up from the file that starts the build to the nearest
`pyproject.toml` (falling back to gdsfactory10's own project). Names — a layer, a
cross-section, a cell — resolve in that project, never in a globally activated
PDK. `gf.build()` marks a group of calls as **one** build, so everything they
stage is published in a single write transaction:

```gdsf
@gf.cell
def config_demo(width=1.0):
    c = gf.Component()
    c.add_polygon([(0, 0), (width, 0), (width, width), (0, width)], layer=(1, 0))
    return c


before = gf.revision()
with gf.build():
    narrow = config_demo(width=1.0)
    wide = config_demo(width=2.0)
narrow.name, wide.name, gf.revision() - before
```

Layer names are resolved the same way — in the current context, not through a
registry you switch on:

```gdsf
gf.get_layer("WG"), gf.get_layer_name((1, 0))
```

`Pdk.activate()` survives for gdsfactory9 compatibility, but there is nothing to
activate and it only warns. A build is already in its project's context:

```gdsf
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    gf.gpdk.PDK.activate()
str(caught[0].message)
```

## The constants a `Pdk` declares

gdsfactory9's `CONF` also carried process-wide values. In gdsfactory10 those belong to the
PDK **value** a project holds, and you read one with `pdk.get_constant`. The
generic PDK declares a handful (spacings, pad geometry, the wavelength):

```gdsf
from gdsfactory import gpdk

gpdk.PDK.get_constant("wavelength"), gpdk.PDK.get_constant("pad_pitch")
```

A `Pdk` you build declares its own constants, and `get_constant` answers from
them. Nothing global changes when you make one — it is an object you hold:

```gdsf
from gdsfactory.pdk import Pdk

fab = Pdk(name="fab1", constants={"wavelength": 1.31, "pad_pitch": 90.0})
fab.get_constant("wavelength"), fab.get_constant("pad_pitch")
```

On the generic PDK an unknown constant is a `ValueError`, not a silent `None`:

```gdsf
try:
    gpdk.PDK.get_constant("does_not_exist")
except ValueError as error:
    print(error)
```

## Cell names are not a global setting

gdsfactory9 truncated long cell names at GDS-write time through the global
`CONF.max_cellname_length`. gdsfactory10 derives a name from the factory and its
arguments and keeps it, so there is no process-wide length knob to set. Where a
name must fit a limit, `gf.name.get_name_short` shortens it with a hash
suffix:

```gdsf
from gdsfactory.name import get_name_short

get_name_short("a" * 80, max_cellname_length=64)
```

## Next

- [PDKs](pdk.md) — layer maps, cross-sections and cells as an ordinary value.
- [Cells, naming and caching](cells.md) — how a name and a store entry are made.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's surface
  differs from gdsfactory9.
