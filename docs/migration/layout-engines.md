# Moving off KLayout and kfactory objects

Start by identifying what the old code needs: a coordinate, a piece of
geometry, a placement, or access to the layout engine itself. gdsfactory10
has the first three. It does not expose a live KLayout database. A successful
import or constructor call does **not** imply that the returned value has
KLayout methods.

## Check units before translating a shape

Pass the compatibility value **intact** to the drawing method. `Box`,
`Polygon` and `Point` carry **database units** (DBU). Their `D` counterparts
carry **microns**. A 500 DBU edge on a 1 nm grid is 0.5 µm, not 500 µm.
The component uses the project grid; do not hard-code 1000.

```python
import gdsfactory as gf

c = gf.Component()
layer = (17, 2)
box = gf.kdb.Box(0, 0, 2400, 500)
c.add_rectangle(layer, box)
assert c.kcl.to_dbu(c.bbox().width()) == 2400

points = [gf.kdb.Point(0, 0), gf.kdb.Point(2400, 0), gf.kdb.Point(0, 500)]
c.add_polygon((18, 0), gf.kdb.Polygon(points))
c.add_polygon((19, 0), points)
assert c.area((18, 0)) == c.area((19, 0)) == c.area(layer) / 2
```

On the default grid, `c.add_rectangle(layer, gf.kdb.DBox(0, 0, 2.4, 0.5))`
draws the same rectangle. Don't use `*box` with an integer box: unpacking
discards the unit information. Four separate coordinates, plain point pairs
and NumPy arrays are always in microns, even when their numbers are integers.
If you have raw DBU coordinates, wrap them in `Box` or `Polygon`, or convert
them with `c.kcl.to_um` before drawing.

In a `@gf.cell`, take ordinary numbers as parameters and construct the DBU
values inside the factory. The store's sequence parameters don't retain DBU
tags, so passing those values as stored sequences is rejected.

| Old operation | What to use |
| --- | --- |
| `gf.kcl.dbu`, `c.kcl.dbu`, `gf.kcl.to_dbu(x)` | Still available. `dbu` is µm per DBU. Use `to_um` for the reverse direction. |
| `gf.kdb.Box`, `DBox`, then `.width()` or `.center()` | The constructors give four coordinates, not a box object. For ordered corners use `x1 - x0` and `((x0 + x1) / 2, (y0 + y1) / 2)`. Convert DBU if needed. |
| `gf.kdb.Point`, `DPoint` with `.x` or `.y`, `Vector` | Points expose `.x` and `.y`. Pass the intact point for port centers, labels and moves. An unpacked pair means microns. |
| `gf.kdb.Polygon`, `DPolygon`, then `.area()` | Pass the polygon directly to `c.add_polygon(layer, polygon)` or `c.add_polygon(polygon, layer=layer)`. For the area of one polygon draw it on an empty component and call `c.area(layer=layer)`; otherwise this measures the layer union, in µm². |
| `c.shapes(layer).insert(...)` | Use `add_rectangle`, `add_polygon` or `add_path` on the component. A shape query is not a mutable collection. |
| `gf.kdb.Text` | `c.add_label(text="in", position=(0, 0), layer=layer)` for a label, not etched lettering. |

## Read or combine geometry

| Old operation | What to use |
| --- | --- |
| `c.begin_shapes_rec(layer)`, `c.get_region(layer)` | `c.get_polygons(layer=layer, merge=True)` for the merged footprint through the hierarchy. `c.get_polygons()` groups by layer; `c.polygons(layer)` reads only the cell's own polygons and stroked paths. |
| `gf.kdb.Region` arithmetic | Use components as operands of `gf.boolean`. For sizing use `offset` or `over_under` on a builder. These are not a drop-in DRC engine; check [corner behavior](divergences/region-joins.md). |
| `c.dbbox()`, `c.dbbox().left`, `c.bbox().width()` | Still available in µm. For `ibbox()` convert each bound with `c.kcl.to_dbu`; converting rounds to the grid, not necessarily outwards. |
| `c.to_itype()`, `c.kdb_cell`, `gf.kcl.layout`, `gf.kdb.Layout()` | There is no second integer cell or shared layout handle. Convert specific coordinates, or write a layout file and open it in a separate application for database access, DRC or LVS. |

```python
import gdsfactory as gf

layer = (17, 2)
plate, cutout = gf.Component(), gf.Component()
plate.add_rectangle(layer, 0, 0, 6, 4)
cutout.add_rectangle(layer, 2, 1, 4, 3)
frame = gf.boolean(plate, cutout, operation="not", layer=layer)
assert frame.area(layer=layer) == 20
```

## Place cells and inspect ports

Both `gf.kdb.Trans` and `gf.kdb.DTrans` count quarter turns: 0, 1, 2 and 3
mean 0°, 90°, 180° and 270°. A mirror reflects across the x-axis before
rotation. Translation comes last, in **DBU** for `Trans` and **microns** for
`DTrans`. Use named coordinates when translating: `DTrans(2, 1)` rotates
and mirrors, while `DTrans(x=2, y=1)` translates by (2, 1) µm.

```python
import gdsfactory as gf

t = gf.kdb.Trans(1, False, 500, 0)
assert t.angle == 1 and t.disp.x == 500
assert t * gf.kdb.Point(100, 0) == (500, 100)
p = gf.Path([(0, 0), (1, 0)]).transform(t)
assert p.end_angle == 90
```

Native `add_ref` and `ref.dtrans` use degrees and microns. To place a
reference with the same rotation and displacement:

```python
import gdsfactory as gf

top = gf.Component()
child = gf.c.straight(length=8)
ref = top.add_ref(child, x=top.kcl.to_um(500), y=0, angle=90)
assert ref.ports["o2"].orientation == 90
```

| Old operation | What to use |
| --- | --- |
| `gf.kdb.DCplxTrans`, `instance.transform(...)` | Supply `x`, `y`, `angle`, `reflection` and `mag` to `add_ref`. For an existing instance, use `move`, `rotate` and `mirror`; check the pivot and order of operations. |
| `instance.trans`, `instance.dcplx_trans` | Read `ref.origin`, `ref.angle` and `ref.mirrored`. `ref.dtrans` describes displacement, angle and reflection, not magnification. |
| `port.trans`, `port.dcplx_trans`, `port.dcenter`, `port.dwidth` | Read `port.center`, `port.orientation`, `port.mirror` and `port.width`. For alignment, use `ref.connect("o1", destination)` rather than composing transforms. |
| `gf.kdb.CellInstArray` | For rectangular arrays pass `columns`, `rows`, `column_pitch` and `row_pitch` to `add_ref`. Use individual placements for arbitrary displacement vectors. |
| `gf.ComponentAllAngle`, `@gf.vcell`, `create_vinst` | Use `gf.Component`, `@gf.cell` and `add_ref`. There are no virtual instances. `add_ref_off_grid` retains an off-grid origin even at a right angle. `gf.c.bend_euler_all_angle` and `gf.routing.route_bundle_all_angle` remain available. |
| `c.flatten()` | Still available on builders. Flatten a copy when the original hierarchy is needed. |

## Look up layers, cells and routes

| Old operation | What to use |
| --- | --- |
| `gf.kcl.layer(...)`, `gf.kdb.LayerInfo` | Pass a pair `(layer, datatype)` directly. Use `gf.get_layer` to resolve a process name, or `gf.get_layer_info` for the descriptive record. Do not reuse an engine's layer index. |
| `gf.kcl.layers`, `gf.kcl.infos`, `gf.kf.LayerInfos` | Inspect the PDK's layer map, for example `gf.gpdk.TECH.layers.items()` in the generic PDK. This is different from `c.layers`, the layers of a component’s own boundaries and paths. |
| `gf.LayerEnum`, `gf.typings.LayerEnum` | Importable compatibility names, not a layer declaration API. Define layers with `gf.technology.LayerMap`; for a layer argument use `gf.typings.LayerSpec`. |
| `gf.kcl.factories` | Inspect `pdk.cells` for a particular PDK. Use `gf.get_cell` for a factory or `gf.get_component` for a realized component. |
| `gf.kf.kdb`, `gf.kf.routing` | Use plain values or the small `gf.kdb` value namespace above. Route with `gf.routing`, for example `route_single` or `route_bundle`. |

The migration tool can redirect imports to compatibility modules. Review
uses of the imported names inside factory bodies too: importing a package
does not exercise every cell.
