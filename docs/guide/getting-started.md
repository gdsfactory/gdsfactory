# Getting started

`gdsfactory` is a toolchain for designing chip layouts (GDSII) in Python. A layout is
a set of **recipes** — ordinary Python functions that build a `Component` — and
the same recipes drive a desktop application, a browser front-end and a
command-line build. The Python package is a thin binding over a Rust core, so a
build is fast and results are shared across processes.

If you know gdsfactory9, the surface will look familiar: parametric cells are
decorated functions, `gf.components` is the library, and `gf.Path` /
`gf.CrossSection` describe waveguides. gdsfactory10 is a **re-implementation**, not a
fork: some names are gone (`gf.CONF`, the KLayout `Region`) and the caching
model is different — a result is remembered in the project's **store**, keyed by
the code and arguments that produced it.

This page takes you from installing gdsfactory10 to a first cell, then explains the
project/store model and how a layout lives in version control. The blocks run in
your browser: each one is executed by CPython in WebAssembly with the real
`gdsfactory` extension, sharing one namespace top to bottom.

## Installing gdsfactory10

Use Python 3.12 or newer. For a published v10 prerelease, install it into your
project's virtual environment with an explicit version requirement:

```sh
python -m pip install --upgrade "gdsfactory>=10.0.0rc2,<11"
```

Plain `pip install gdsfactory` can select stable v9 instead. If the prerelease
is not yet available on your package index, build a wheel from
[this repository](https://github.com/gdsfactory/gdsfactory) as described below.

The repository needs [Rust](https://rustup.rs) (the toolchain is pinned by
`rust-toolchain.toml`) and, for the Python SDK, [uv](https://docs.astral.sh/uv/).
From the repository root:

```sh
uv build --wheel   # build the native gdsfactory wheel into dist/
```

Then, from the repository root with your project's virtual environment
activated, install the built wheel:

```sh
python -m pip install --upgrade dist/gdsfactory-*.whl
```

The distribution is `gdsfactory` and the import is `gdsfactory`. The SDK is
`abi3-py312`, so one wheel serves any CPython 3.12 or newer.

If you just want to try it, the repository's own environment is enough:

```sh
just venv          # sync the root uv environment (the editable SDK)
```

The notebooks under `notebooks/` then run against the code you just built.

## A first cell

Import the package and check the version:

```gdsf
import gdsfactory as gf

gf.__version__
```

A `Component` is a layout canvas; `@gf.cell` turns a function that builds one
into a named, cached **parametric cell**. The name is derived from the function
and the arguments it was called with:

```gdsf
@gf.cell
def waveguide(length=10.0, width=1.0, layer=(1, 0)):
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, width), (0, width)], layer=layer)
    return c


waveguide().name
```

Place one cell inside another with `<<`, move it, and render the result:

```gdsf
top = gf.Component("top")
wg1 = top << waveguide(length=10)
wg2 = top << waveguide(length=6)
wg2.movex(10).movey(4)
top.plot()
```

Every distinct call gets its own name, so nothing collides when cells meet in
one file:

```gdsf
waveguide(length=10).name, waveguide(length=6).name
```

## Same recipe, one build

A decorated cell is **content-addressed**: it is keyed by the recipe's code and
the arguments it was called with. Call it twice with the same arguments and the
body runs **once** — the second call is a lookup:

```gdsf
builds = {"n": 0}


@gf.cell
def counted(length=10.0):
    builds["n"] += 1
    c = gf.Component()
    c.add_polygon([(0, 0), (length, 0), (length, 1.0), (0, 1.0)], layer=(1, 0))
    return c


counted()
counted()
counted(length=10.0)
print("times the body ran:", builds["n"])
```

That is the whole idea: a large layout is a graph of shared, already-built
cells instead of freshly rebuilt geometry.

## The project and its store

The place results are remembered in is the project's **store**. `gf.store_path()`
tells you which store the SDK is using right now:

```gdsf
gf.store_path()
```

A store is a durable, content-addressed **cache**: cells, cross-sections and the
project's process are keyed by content and persisted between runs. It is derived
entirely from the Python, so it can always be rebuilt. `gf.definitions()` lists
what it holds and `gf.revision()` counts the write transactions committed to
it:

```gdsf
gf.definitions(), gf.revision()
```

Where a store lives is the project's decision, not a global setting. A project
root is the directory that carries its `pyproject.toml`; names — a layer, a
cross-section, a cell — resolve in that project. Opening a store explicitly
fixes the root that cell definitions are recorded against, and is how a script
points the SDK at a specific project or a throwaway store:

```gdsf
import os
import tempfile

gf.open_store(os.path.join(tempfile.mkdtemp(), "store.gdsf"))
gf.store_path()
```

`gf.build()` groups calls into **one** write transaction, so everything they
stage is published together:

```gdsf
before = gf.revision()
with gf.build():
    narrow = counted(length=1.0)
    wide = counted(length=2.0)
gf.revision() - before
```

## A layout in version control

Because the store is derived, the thing you commit is **the Python**. The
`.gdsf/` store directory (LMDB's `data.mdb` / `lock.mdb`) is a cache, not a
source of truth: it is regenerated from the code, and it is gitignored so it
never enters a diff. `gdsf-git`'s initializer appends exactly those rules
(`.gdsf/`, `.venv/`, `__pycache__/`, compiled Python files and local `.env`
files) and leaves existing `.gitignore` content alone.

What makes this work is the **stable name**. A cell's name is derived from its
recipe and arguments, not from build order or a random seed, so two builds of
the same code agree — a file built today merges with one built yesterday:

```gdsf
a = waveguide(length=10)
b = waveguide(length=10)
a.name == b.name
```

GDS is an export, not the source. Write it when you need to hand a file to
another tool, and treat the Python as what you edit and review:

```gdsf
import pathlib

export = gf.Component("export")
export << waveguide(length=10)
out = pathlib.Path("first_cell.gds")
export.write_gds(out)
out.name, export.name
```

A useful rule: commit the recipes (`.py`), not the store (`.gdsf/`). When the
code changes, the affected cells simply miss and are rebuilt on the next run;
nothing is overwritten, so reverting an edit is a hit again.

## Next

- [Cells, naming and caching](cells.md) — how `@cell` derives a name and keys
  the store.
- [Component basics](geometry.md) — polygons, references, ports and booleans.
- [Configuration](config.md) — what the project and its store actually let you
  configure.
- [Migrating from gdsfactory9](../migration/index.md) — where gdsfactory10's surface
  differs from gdsfactory9.
