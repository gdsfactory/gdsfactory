# Off-grid references, ports and cells after flatten stops merging

*Generated from [`notebooks/offgrid.ipynb`](https://github.com/gdsfactory/gdsfactory/blob/main/notebooks/offgrid.ipynb) by `just docs-gen` — every code cell runs live in your browser via WebAssembly.*

```gdsf
import os
import tempfile

import gdsfactory as gf

# A throwaway store: the format version bumped (44 -> 45), so this is fresh.
gf.open_store(os.path.join(tempfile.mkdtemp(), "offgrid.gdsf"))
print("store:", gf.store_path())
```

## Off-grid references and ports

```gdsf
# A tile with a west and an east port.
tile = gf.Component("tile")
tile.add_rectangle((1, 0), 0.0, 0.0, 1.0, 0.5)
xs = gf.CrossSection("box", [((1, 0), -0.25, 0.25)])
tile.add_port("o1", 0.0, 0.0, 180, xs)
tile.add_port("o2", 1.0, 0.0, 0, xs)

c = gf.Component("off")
first = c.add_ref_off_grid(tile, 0.4, 0.0)
second = c.add_ref_off_grid(tile, 0.0, 0.0)
second.connect("o1", first["o2"])  # exact joint, unrounded

print("off_grid:      ", c.off_grid)
print("first o2:      ", first["o2"].center)  # unrounded, sub-dbu
print("second origin: ", second.origin)
print("second o1:     ", second["o1"].center)
```

## flatten bakes; it does not merge

```gdsf
import gdsfactory as gf


def two_tiles() -> "gf.Component":
    parent = gf.Component("two")
    a = parent.add_ref_off_grid(tile, 0.4, 0.0)
    b = parent.add_ref_off_grid(tile, 0.0, 0.0)
    b.connect("o1", a["o2"])
    return parent


# Default: bake only. The two abutting tiles stay two boundaries.
plain = two_tiles()
plain.flatten_to_grid()
print(
    "flatten_to_grid, boundaries:", plain.element_count(), "| off_grid:", plain.off_grid
)

# merge=True (or gf.merge) is the union: the touching tiles weld into one.
welded = two_tiles()
welded.flatten_to_grid()
welded.flatten(merge=True)
print("then merge=True, boundaries:", welded.element_count())
```

## A `@cell` returning an off-grid component still stages to the grid

```gdsf
import gdsfactory as gf


@gf.cell
def chain_cell() -> "gf.Component":
    c = gf.Component("chain_cell")
    a = c.add_ref_off_grid(tile, 0.4, 0.0)
    b = c.add_ref_off_grid(tile, 0.0, 0.0)
    b.connect("o1", a["o2"])
    return c


stored = chain_cell()
print("off_grid:", stored.off_grid, "| boundaries:", stored.element_count())
print("ports:   ", stored.ports.names())
```

## How kfactory does it (for comparison)

kfactory 3.5.0 keeps a virtual instance's placement as a `kdb.DCplxTrans`
(double). At the off-grid -> on-grid boundary it does **not** bake the whole
transform like gdsfactory10; it splits it — `VInstance.insert_into`
(`kfactory/instance.py:915`):

```python
trans_ = trans * self.trans                                  # kdb.DCplxTrans, double
base_trans = kdb.DCplxTrans(kdb.DCplxTrans(
    kdb.ICplxTrans(trans_, cell.kcl.dbu).s_trans().to_dtype(cell.kcl.dbu)))
trans_ = base_trans.inverted() * trans_                      # the residual

cell_name = self.cell.name
if trans_ != kdb.DCplxTrans():
    cell_name += f"_{trans_.hash():x}"                       # name/dedup by the residual
if cell.kcl.layout_cell(cell_name) is None:
    cell_ = KCell(...)                                       # a new *on-grid* cell
    for layer, shapes in self.cell.shapes().items():
        for shape in shapes.transform(trans_):               # apply the *residual*
            cell_.shapes(layer).insert(shape.to_itype(cell.kcl.dbu))   # snap once
    for inst in self.cell.insts:
        inst.insert_into(cell=cell_, trans=trans_)           # recurse in the residual frame
    for port in self.cell.ports:
        cell_.add_port(port=port.copy(trans_))
    for c_shapes in (...):
        r = kdb.Region(c_shapes); r.merge()                  # merge *within this cell*
        c_shapes.clear(); c_shapes.insert(r)
    ...
inst_ = cell.create_inst(cell=cell_, ...)
inst_.transform(base_trans)                                  # only the grid part on the reference
```

Only the **grid-representable** part of the placement stays on the reference;
everything else (arbitrary angle, sub-dbu offset) is baked into a synthesized
on-grid cell, snapped once, and named by the residual's hash so identical
residuals share one cell. Running the same arithmetic against `klayout.db`:

| placement (at 1 nm dbu) | `base_trans` (on the reference) | residual (baked into the new cell) |
|---|---|---|
| `(0.0004, 0.0002)` | identity | `(0.0004, 0.0002)` |
| `(0.4, 0.2)` | `(0.4, 0.2)` | identity (no new cell) |
| 37 deg + sub-dbu | identity (angle dropped) | 37 deg + sub-dbu |
| 90 deg + sub-dbu | 90 deg rotation | the sub-dbu part |

The merge is **per synthesized cell**, never across the parent's neighbours —
which is why virtual instances "work fine" without being unioned with each
other. Two paths exist: `insert_into` (hierarchy-preserving; `KCell.insert_vinsts`
and `KCell.write`) and `insert_into_flat` (`instance.py:1053`; `KCell.flatten`,
`VKCell.write`), which bakes directly with no residual split and no merge.

## How gdsfactory10 differs

gdsfactory10 deliberately declined `VKCell`/`VInstance`, so
`flatten_to_grid` is the **flat** path: it applies the full transform to each
vertex, rounds once (`on_grid`), straight into the parent — no `base_trans`
/ residual split, no synthesized cell, and no reference left.

The two agree on the resulting region (an integer translation and a multiple of
90 deg commute with `round`; the arbitrary-angle case also rounds once), but
they differ in structure: gdsfactory10 loses kfactory's per-residual cell dedup and
hierarchy, and the merge gdsfactory10 removed was **parent-wide**, i.e.
broader than kfactory's per-synthesized-cell merge.
