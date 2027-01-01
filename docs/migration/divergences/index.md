# Divergences

Deliberate places where gdsfactory10 behaves differently from gdsfactory9. These
pages are the one record of them. Each states what gdsfactory9
does, what gdsfactory10 does, why, and what it means when porting. The list
holds the divergences noticed so far, added as they come up.

Every page here is a **chosen** divergence: gdsfactory10 differs on purpose and
will keep differing, so a port adopts its shape. A difference that is backlog
(gdsfactory10 intends to match later) is not a divergence: it is a `pending` or
`review` entry in [`mirror.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/mirror.toml),
or a failing case in the randomized parity sweep.

| divergence | in one line |
| --- | --- |
| [A cached component is a copy, not a shared object](copy-not-shared.md) | a retrieved component does not observe later mutation of the store entry |
| [`settings` is read-only; GDS metadata is a separate boundary](frozen-settings.md) | `settings` is read-only; `info` and ports round-trip, `settings` are written but not read back |
| [A cell name is encoded and capped, not echoed](cell-names.md) | generated names use the `m`/`p` encoding and stop at 32 characters; the `@` code fingerprint travels in metadata |
| [Every cell is a named, top-level factory](named-cells.md) | no anonymous or nested cells |
| [`get_component` resolves through the store, not a PDK](get-component-store.md) | no process-global PDK activation |
| [A PDK is a value, not a process-global registry](pdk-is-a-value.md) | `activate()` is a no-op; cells and cross-sections are views over the store |
| [A cross-section's slab can be a bbox, not a section](bbox-slab.md) | `bbox_layers`/`bbox_offsets` produce a rectangle; gdsfactory10 has sections only |
| [A cross-section carries a minimum bend radius, not a default one](min-bend-radius.md) | `radius_min` only; a bend owns its default radius |
| [`get_point_inside` picks an interior point](../../api/functions.md#gdsfactoryfunctionsget_point_inside) | gdsfactory9 returns a boundary vertex. To keep labels off shared edges, gdsfactory10 returns an interior point that can be off grid. Empty layers raise `ValueError`. |
| [Region sizing and corner modes](region-joins.md) | six corner modes; grid intersections can differ |
| [A PDK's models are declarations, not a dict](models-are-declarations.md) | a port decorates every model name it answers |
| [A port's kind is a domain from its cross-section, not a free string](port-domain.md) | `optical`/`electrical`/`unspecified` from the cross-section; `port_type` is a compatibility view |
| [`gf.CONF` is a compatibility namespace, not a config](conf-namespace.md) | gdsfactory10 never reads it; an unset name is `None`, so a `getattr` default is never used |
| [Every explicitly named reference carries an instance label](instance-labels.md) | `@gf.cell` labels each `name=`d reference on `LABEL_INSTANCE`; gdsfactory9 labels only `from_yaml`'s instances |
| [Netlists keep gdsfactory10's names and exact floats](netlist-defaults.md) | `get_netlist` defaults to store instance names, fully qualified factory names and noise-only float cleanup; gdsfactory9 renames, uses leaves and rounds to 3 digits |
| [Netlist nets come from recorded connections, not coincident ports](recorded-nets.md) | `get_netlist` lists only `connect`ed or routed pairs (`route_quad` included); gdsfactory9 also matches coincident ports |
| [show streams GDS to KLayout, not OASIS](show-format.md) | `show`/`klayout_sync` default to `file_format="gds"`; gdsfactory9's default is `"oas"` |
| [`add_pads_top` keeps the device upright](add-pads-top.md) | `add_pads_top` preserves the device's orientation instead of flipping it; select north-facing contacts (south-facing ports warn) |

## Per-cell divergences

A geometry or netlist difference in one cell is not a model decision. The
cells allowed to differ, the check that accepts each and the reason are one
list, [`divergences.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/divergences.toml),
shown as the [per-cell divergences](cells.md) page. The ported tests, the
status page and that page all read it. One cell has a page of its own:

- [`ring_single_pn` draws the undoped slab exact](ring-single-pn.md)

## Partial ports are a different kind of difference

A **semi-ported** name behaves differently only in that some gdsfactory9
arguments are dropped or renamed — the callable itself is the same. Those are
listed under [partial ports](../partial.md), not here.
