# GDSFactory

**gdsfactory10** is a re-implementation of gdsfactory9: parametric cells are plain
decorated functions and every result is cached in the project's store, so a
call that ran before (with the same code) is a lookup rather than a rebuild.
It keeps gdsfactory9's names and import paths as its compatibility target — you
`import gdsfactory as gf` where you imported `gdsfactory`, and most of the surface is the
same.

Using version 9? Its documentation remains available in the
[version 9 archive](https://gdsfactory.github.io/gdsfactory/9/), pinned to
v9.51.0. The pages here describe version 10.

<div class="grid cards" markdown>

-   **[Guide](guide/index.md)**

    ---

    Step-by-step tutorials covering components, paths, [routing](guide/routing.md), YAML, PDKs, and
    mask assembly — with code blocks that **run in your browser** against the
    real SDK compiled to WebAssembly.

-   **[Notebooks](notebooks/index.md)**

    ---

    Interactive SDK notebooks covering quickstarts, spine-materializer routing,
    cross-sections, dummy fill, and off-grid geometry — executable in WebAssembly
    or locally in Jupyter.

-   **[API reference](api/index.md)**

    ---

    All mirrored callables organized by domain, each with its signature, source
    link, argument dispositions, and a runnable browser example.

-   **[Migration](migration/index.md)**

    ---

    The mirror disposition ledger, deliberate divergences from gdsfactory9,
    partial ports, removed names, and the full searchable name index.

-   **[Benchmarks](https://gdsfactory.github.io/gdsfactory/benchmarks/)**

    ---

    The SDK's own timings per commit, and the cells that do not build with
    their defaults.

-   **[Parity status](https://gdsfactory.github.io/gdsfactory/status/)**

    ---

    Per-cell GDS, netlist, and randomized parity triage dashboard.

</div>

## The short version

Porting gdsfactory9 code? Read the one-page
[gdsfactory9 → gdsfactory10 migration guide](migration/gdsfactory9-to-gdsfactory10.md)
first; the [migration ledger](migration/index.md) has the current counts.

- **Most names are ported.** 1360 of 1628 are fully ported and API-compatible.
- **Some arguments are missing.** 153 names work but drop or rename a gdsfactory
  argument; the dropped keyword warns (`GdsfDivergenceWarning`) rather than
  failing silently. See [partial ports](migration/partial.md).
- **Some things behave differently on purpose.** A retrieved component is a
  fresh copy, `settings` is read-only, and every cell has a name. See
  [divergences](migration/divergences/index.md).
- **Some things are gone.** 87 names are removed outright (the CLI, the global
  config and paths, the KLayout and kfactory types); 16 more are removed with a
  named replacement. See [removed](migration/removed.md).

```python
# gdsfactory9
import gdsfactory as gf

c = gf.components.straight(length=10)

# gdsfactory10
import gdsfactory as gf

c = gf.components.straight(length=10)
```

The package structure is the same on purpose; the differences in this guide
are where the *behaviour* is not.
