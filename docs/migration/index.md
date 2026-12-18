# The mirror disposition ledger

gdsfactory10 mirrors the gdsfactory9 package name for name: every module and
every explicit name gdsfactory9 exposes has a gdsfactory10 counterpart, and the
`gdsf-mirror` checker fails if one is missing.
The **disposition ledger** ([`mirror.toml`][ledger],
`just ledger-mirror`) records, for each of those names, what gdsfactory10 did with it.
It is the source of truth this guide is built from.

!!! tip "Porting code?"
    Start with the one-page
    [gdsfactory9 → gdsfactory10 migration guide](gdsfactory9-to-gdsfactory10.md),
    which walks a port end to end; this ledger is the per-name reference behind it.

[ledger]: https://github.com/gdsfactory/gdsfactory/blob/main/mirror.toml

## The six dispositions

Every name carries exactly one, and none is ever skipped:

| disposition | meaning |
| --- | --- |
| **fully-ported** | implemented, every gdsfactory9 argument accepted under its own name |
| **semi-ported** | implemented, but some gdsfactory9 arguments are `pending`, `removed`, under `review`, or renamed by an `@mirrors` alternative |
| **pending** | a live `@stub`; gdsfactory10 means to build it, it is not built |
| **review** | a live `@stub` whose port needs a maintainer's decision |
| **removed-with-alternative** | gdsfactory10 does not carry it, and the refusal names a replacement |
| **removed** | gdsfactory10 does not carry it, and there is no replacement |

The status is **derived from the code**, not hand-kept: a callable that carries
`@stub` is `pending` or `review`; a callable that carries `@mirrors(...)` is
`semi-ported` when it declares `pending`, `removed`, `review` or `alternative`
arguments,
and `fully-ported` otherwise; a name registered with `removed(...)` is
`removed` (with an alternative if the message names one). So the ledger and the
checker cannot disagree about the surface — only the *reason* a note gives is
hand-written.

## The counts

<!-- gen:ledger-counts:start -->

*Generated from [`mirror.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/mirror.toml) by `just docs-gen`; do not edit by hand.*

**1628 names.** **1353 fully ported**, 155 semi-ported, 0 pending, 12 review, **21 removed with an alternative**, **87 removed**.

| status | names | |
| --- | ---: | --- |
| Fully ported | 1353 | implemented, every gdsfactory9 argument accepted under its own name |
| Semi-ported | 155 | implemented, with some gdsfactory9 arguments dropped or renamed — [see the list](partial.md) |
| Review | 12 | a live `@stub` waiting on a maintainer's decision |
| Removed with an alternative | 21 | not carried, a replacement named — [see the list](removed-with-alternatives.md) |
| Removed | 87 | not carried, no replacement — [see the list](removed.md) |

<!-- gen:ledger-counts:end -->

## How to read a note

- **`missing: a, b`** — the callable works, but these gdsfactory9 arguments are
  not implemented yet. Passing one warns (`GdsfDivergenceWarning`) and drops
  it. See [partial ports](partial.md).
- **`alternative: a->b`** — the gdsfactory9 argument `a` is not accepted; pass
  the gdsfactory10 argument `b` instead. The warning says `try `<b>` instead`.
- **prose** — a removed name's reason, with the decision that motivates it and,
  where one exists, the replacement to use.
- **an implementation note** on a fully-ported name — what the gdsfactory10 counterpart
  is (for example `` [`gdsf_sdk::Component`] ``), not a difference in behaviour.

## What to do with each disposition

- **fully-ported** — use it as you would in gdsfactory9.
- **semi-ported** — use it, but check the [partial-port list](partial.md)
  before passing an uncommon argument.
- **removed-with-alternative** — switch to the named replacement; see
  [the list](removed-with-alternatives.md).
- **removed** — there is no counterpart; rework the call; see
  [the list](removed.md).

## At a glance

- **Implemented** — the great majority of the surface, including `Component`,
  `Port`, `Path`, `CrossSection`, `Technology`, the packing/grid helpers and the
  routers.
- **Dropped arguments** — concentrated in the routers (`route_bundle`,
  `route_single`), the port selectors, `import_gds`, `get_netlist`, `pack`,
  `extrude` and the grid.
- **Gone** — gdsfactory9's global `config`/paths, its CLI and installers, its
  watcher, the KLayout and kfactory types (`Instance`, `Pin`, `Schematic`,
  `LayerEnum`, …), the KLayout DRC/LVS runners, and the Python YAML stack.

## Look a name up

The [name index](name-index.md) lists all 1628 names, each with its kind,
disposition and note. The site search (press `/`) indexes it too.
