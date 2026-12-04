# %% [markdown]
# # Grid snapping
#
# GDS represents points as integers where each point corresponds to a database unit (DBU). Typically, in most foundries, the default DBU is set to 1 nanometer (1nm).
#
# GDSFactory snaps ports to the grid by default to avoid grid snapping errors which are common in layout designs.
#
# If you want to connect components off-grid you need to create a virtual cell, which operates in floats instead of DBUs.
#
#
# ![](images/grid_snapping_overview.png)
#
# Example of grid snapping errors.
#
# ![](images/grid_snapping_detail.png)

# %%
import gdsfactory as gf

gf.gpdk.PDK.activate()


# %%
nm = 1e-3
wg1 = gf.Component()
wg1.add_polygon(
    [(0, 0), (1.4 * nm, 0), (1.4 * nm, 1 * nm), (0, 1 * nm)], layer=(1, 0)
)  # rounds to 1 nm

wg1.add_polygon(
    [(0, 3 * nm), (1.6 * nm, 3 * nm), (1.6 * nm, 4 * nm), (0, 4 * nm)], layer=(1, 0)
)  # rounds to 2 nm

wg1.plot()

# %% [markdown]
# ## Changing DBU
#
# The default DBU (database unit) is set to 1 nm, but you can customize it to other values, such as 5 nm, depending on your design requirements.

# %%
gf.kcl.dbu = 5e-3 # set 1 DataBase Unit to 5 nm

# %% [markdown]
# This script highlights the effect of rounding when the dbu is set to 5 nm. The discrepancies occur because the coordinate values are snapped to the nearest grid point, which is a multiple of 5 nm in this case.
#
# This can lead to visual or functional differences when designing components with precise tolerances.

# %%
wg1 = gf.Component()
DBU = 5e-3
LAYER = (1, 0)

# Add polygons with intentional coordinates to show rounding errors.
# Coordinate values that do not align perfectly with 5 nm dbu.
polygon1_coords = [
    (0, 0),
    (1.7 * DBU, 0),  # 1.7 * 5 nm = 8.5 nm, which will round to 10 nm.
    (1.7 * DBU, 1.3 * DBU),  # 1.3 * 5 nm = 6.5 nm, which will round to 5 nm.
    (0, 1.3 * DBU)
]
wg1.add_polygon(polygon1_coords, layer=LAYER)

polygon2_coords = [
    (0, 2.1 * DBU),  # 2.1 * 5 nm = 10.5 nm, which will round to 10 nm.
    (2.4 * DBU, 2.1 * DBU),  # 2.4 * 5 nm = 12 nm (aligned, no rounding).
    (2.4 * DBU, 3.9 * DBU),  # 3.9 * 5 nm = 19.5 nm, which will round to 20 nm.
    (0, 3.9 * DBU)
]
wg1.add_polygon(polygon2_coords, layer=LAYER)
wg1

# %%
gf.kcl.dbu = 1e-3 # Change back 1 DataBase Unit to 1 nm.

# %% [markdown]
# ## ⚠️ Warning: Manhattan Orientations
#
# It's crucial to always maintain ports with Manhattan orientations (0, 90, 180, 270 degrees). Non-Manhattan ports can lead to ports snapping off the grid, resulting in 1nm gaps in your layouts, which can be detrimental to the design's integrity.
#
# **gdsfactory** can still connect and route ports that are off-grid or have non-Manhattan orientations, but you need to build them as all-angle cells (see [Fix Non manhattan connections](#fix-non-manhattan-connections) below).
#
# What happens when a regular instance ends up at an angle that is not a multiple of 90 degrees depends on where you build it:
#
# | Where | Behaviour |
# | --- | --- |
# | Inside a `@gf.cell` function | Error. You can opt out with `@gf.cell(check_instances=...)` |
# | In a component built outside a `@gf.cell` function | Allowed. `write_gds(on_non_manhattan="warn")` or `gf.CONF.on_non_manhattan_instance` reports it |
# | All-angle cells (`@gf.vcell`) placed with `add_ref_off_grid` | Always allowed |
#
# > **Note:** The `flatten` and `vinstances` options of `check_instances` silence the error, but they do not remove the notch when the instantiated cell is a regular `Component`, because its ports and vertices are already snapped to the grid. Only all-angle cells give a clean connection.

# %%
c = gf.Component()
w1 = c << gf.c.straight(length=4 * nm, width=4 * nm)
w1.rotate(45)

w2 = c << gf.c.straight(length=4 * nm, width=4 * nm)
w2.connect("o1", w1["o2"])
c  # In this case ports overlap by an extra nm because of the rotation, instead of connecting them with no overlap.

# %%
c = gf.Component()
w1 = c << gf.components.straight(length=4 * nm, width=4 * nm)
w1.rotate(30)

w2 = c << gf.components.straight(length=4 * nm, width=4 * nm)
w2.connect("o1", w1["o2"])
c  # In this case ports have a 1nm gap error because of the rotation.

# %% [markdown]
#
# ## Fix Non manhattan connections
#
# The GDS format often has issues with non-manhattan shapes, due to the rounding of vertices to a unit grid and to downstream tools (i.e. DRC) which often tend to assume cell references only have rotations at 90 degree intervals.
#
# To fix it, you can insert them as virtual instances.
#
# For example:

# %%
import gdsfactory as gf

nm = 1e-3
c = gf.Component()
w = gf.components.straight(length=4 * nm, width=4 * nm)

# An instance of component w1 is added to the main component c and then rotated by 30 degrees.
w1 = c.add_ref_off_grid(w)
w1.rotate(30)

# A second instance of w is added.
# The connect function then automatically moves and rotates this second instance (w2),
# so that its input port (o1) is perfectly aligned with the output port (o2) of the first, rotated instance (w1).
w2 = c.add_ref_off_grid(w)
w2.connect("o1", w1["o2"])
c

# %%
import gdsfactory as gf


def demo_non_manhattan():
    c = gf.Component()
    b = c << gf.components.bend_circular(angle=30)
    s = c << gf.components.straight(length=5)
    s.connect("o1", b.ports["o2"])
    return c


c1 = demo_non_manhattan()
c1

# %% [markdown]
# if you zoom in between the bends you will see a notch between waveguides due to non-manhattan connection between the bends.
#
# ![gap](images/grid_snapping_gap.png)
#
#
# ## Solution

# %%
import gdsfactory as gf


@gf.vcell
def snap_bends() -> gf.ComponentAllAngle:

    # Instead of a standard gf.Component, a ComponentAllAngle is created.
    # This special container is necessary for managing shapes that are not restricted to 90-degree angles.
    c = gf.ComponentAllAngle()

    # A 37-degree Euler bend, designed for low-loss arbitrary angle turns, is created.
    # Two instances are placed in the component, and the second (b2) is connected to the end of the first (b1) to create a continuous, smooth curve.
    b = gf.c.bend_euler_all_angle(angle=37)
    b1 = c << b
    b2 = c << b
    b2.connect("o1", b1.ports["o2"])
    c.add_port("o1", port=b1.ports["o1"])
    c.add_port("o2", port=b2.ports["o2"])
    return c

# The final component c consists of the two 37-degree bends connected end-to-end, forming a single waveguide path that turns by a total of 74 degrees.
c = snap_bends()
c.show()
c

# %% [markdown]
# If you zoom into the connection you will now see a perfect connection:
#
# ![no gap](images/grid_snapping_no_gap.png)

# %% [markdown]
# ## Example: an S-bend made of two arcs
#
# An S-bend built from two circular arcs is a good example, because it hides the problem: both ports of the S-bend are Manhattan, and the non-Manhattan connection is in the middle.
#
# It is also intermittent. With a 10 um radius, arcs of 15, 30, 37 and 60 degrees leave notches, while 10, 20, 22.5 and 45 degrees do not.

# %%
from gdsfactory.non_manhattan import find_non_manhattan_instances


def sbend_two_arcs(angle: float = 30, radius: float = 10) -> gf.Component:
    """S-bend made of two regular arcs. Do not build it like this."""
    c = gf.Component()
    bend = gf.components.bend_circular(angle=angle, radius=radius)
    b1 = c << bend
    b2 = c << bend
    b2.connect("o1", b1.ports["o2"], mirror=True)
    c.add_port("o1", port=b1.ports["o1"])
    c.add_port("o2", port=b2.ports["o2"])
    return c


c = sbend_two_arcs()
for inst in find_non_manhattan_instances(c):
    print(inst)
c

# %% [markdown]
# The second arc is placed at 30 degrees, and there are notches at the connection. The output port is also off its exact position.
#
# The same function decorated with `@gf.cell` raises an error instead, because of the non-Manhattan instance.
#
# ### Fix 1: join the paths, then extrude
#
# When the pieces are the same waveguide, join them as a `gf.Path` and extrude once. You get a single polygon, with no connection in the middle.

# %%
path = gf.path.arc(radius=10, angle=30) + gf.path.arc(radius=10, angle=-30)
c = path.extrude(cross_section="strip")
print(find_non_manhattan_instances(c))
c

# %% [markdown]
# For an S-bend you can also use `gf.components.bend_s`, where you define the size, so both ports are on grid.
#
# ### Fix 2: an all-angle cell
#
# When the pieces are different cells, build them in an all-angle cell.


# %%
@gf.vcell
def sbend_all_angle(angle: float = 30, radius: float = 10) -> gf.ComponentAllAngle:
    c = gf.ComponentAllAngle()
    bend = gf.c.bend_circular_all_angle(angle=angle, radius=radius)
    b1 = c << bend
    b2 = c << bend
    b2.connect("o1", b1.ports["o2"], mirror=True)
    c.add_port("o1", port=b1.ports["o1"])
    c.add_port("o2", port=b2.ports["o2"])
    return c


c = gf.Component()
c.add_ref_off_grid(sbend_all_angle())
c.insert_vinsts()
print(find_non_manhattan_instances(c))
c

# %% [markdown]
# ## Example: a tilted device
#
# You cannot join the paths when you connect different devices, for example an MMI at the end of a tilted waveguide.

# %%
c = gf.Component()
s = c << gf.components.straight(length=10)
s.rotate(7)
m = c << gf.components.mmi1x2()
m.connect("o1", s.ports["o2"])

for inst in find_non_manhattan_instances(c):
    print(inst)
c

# %% [markdown]
# Here the all-angle cell is the fix. It can also hold regular cells, such as the MMI.


# %%
@gf.vcell
def tilted_mmi(angle: float = 7) -> gf.ComponentAllAngle:
    c = gf.ComponentAllAngle()
    s = c << gf.c.straight_all_angle(length=10)
    s.rotate(angle)
    m = c << gf.components.mmi1x2()
    m.connect("o1", s.ports["o2"])
    return c


c = gf.Component()
c.add_ref_off_grid(tilted_mmi())
c.insert_vinsts()
print(find_non_manhattan_instances(c))
c

# %% [markdown]
# ## Sampled curves: check the angle at the ends
#
# A path has a `start_angle` and an `end_angle`. The extrusion uses them for the end faces and for the port orientations.
#
# The curves in `gf.path` (`arc`, `euler`, `smooth`, ...) set these angles exactly. When you create a path from your own points, the angles are inferred from the first and the last segment, which is only an approximation of the tangent of a sampled curve.
#
# For example, this cosine S-bend is meant to start and end at 0 degrees:

# %%
import numpy as np

t = np.linspace(0, 1, 101)
points = np.column_stack((20 * t, 5 * (1 - np.cos(np.pi * t)) / 2))

path = gf.Path(points)
print(path.start_angle, path.end_angle)

# %% [markdown]
# Both angles are 0.35 degrees off. With 21 points the error is 1.76 degrees. The end faces of the extrusion are tilted (4 nm over a 500 nm width with 101 points, 16 nm with 21 points) and the ports are not Manhattan, so anything you connect to them becomes a non-Manhattan instance.
#
# More points make the tilt smaller than the grid, but the ports are still off (0.035 degrees with 1001 points).
#
# `extrude` warns when an inferred angle is less than 5 degrees off a Manhattan angle:

# %%
import warnings

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    c = path.extrude(cross_section="strip")

for warning in caught:
    print(warning.message)

print([port.orientation for port in c.ports])

# %% [markdown]
# To fix it, define the angles:

# %%
path = gf.Path(points, start_angle=0, end_angle=0)
c = path.extrude(cross_section="strip")
print([port.orientation for port in c.ports])
c

# %% [markdown]
# The warning only applies to the ends of a sampled curve, where the last vertices keep turning the same way. A straight end is exact, so a path that really ends at 2 degrees does not warn, and neither does a single corner of a polyline. If you want to keep an inferred angle, pass it as `start_angle` or `end_angle`.

# %% [markdown]
# ## Find non manhattan instances
#
# `find_non_manhattan_instances` lists the regular instances that are not placed at a multiple of 90 degrees, in the component and in the cells below it. It also counts the notches and gaps narrower than `notch_threshold` (20 nm by default) around the ports of each instance.

# %%
for inst in find_non_manhattan_instances(c1):
    print(inst)

# %% [markdown]
# The all-angle version has none:

# %%
c2 = gf.Component()
c2.add_ref_off_grid(snap_bends())
c2.insert_vinsts()
find_non_manhattan_instances(c2)

# %% [markdown]
# Writing a component can run the same search. It is off by default. Turn it on for one call, or for all calls (for example in your tests):
#
# ```python
# c.write_gds("chip.gds", on_non_manhattan="warn")  # "ignore", "warn" or "error"
# gf.CONF.on_non_manhattan_instance = "error"  # default "ignore"
# ```
#
# It runs in `write_gds`, `write` and `gf.write_cells` (`gf write-cells --on-non-manhattan error` from the command line).
#
# It skips the instances that were already checked when their cell was created. A `@gf.cell` function raises on a non-Manhattan instance among its direct instances, so those are skipped. The cells below it, such as an imported GDS, are still checked. If the function turned the check off with `@gf.cell(check_instances=False)`, everything below it is skipped too.
#
# The warning is a `gf.non_manhattan.NonManhattanInstanceWarning`, and the warning for inferred path angles is a `gf.path.InferredAngleWarning`. Both point at your code, so filter them by category:
#
# ```python
# warnings.filterwarnings("ignore", category=gf.path.InferredAngleWarning)
# ```
#
# You can also run the check yourself on any component with `gf.non_manhattan.check_non_manhattan_instances(c, on_non_manhattan="error")`.
