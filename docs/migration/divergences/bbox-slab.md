# A cross-section's slab can be a bbox, not a section

!!! abstract "In one line"
    gdsfactory9's `bbox_layers`/`bbox_offsets` produce a rectangle around the
    component; gdsfactory10 has sections only, so a cell whose slab is a bbox draws the
    rectangle itself.

## gdsfactory9

A cross-section carries `bbox_layers`/`bbox_offsets`; a cell that extrudes the
profile directly (a straight, a coupler) gets a rectangle around the whole
component, grown by the offset on every side — past the path's ends. A bend
turns the bbox into a section of its own first, so it follows the core at a
constant offset.

## gdsfactory10

A `CrossSection` has sections only; a PDK port models a rib's slab as a second
section, which is swept with the profile.
It is right for the bends and stops where the path does for a straight or a
coupler, where gdsfactory9's rectangle continues.

## Why

gdsfactory10's profile carries no bbox,
and a swept section is what a rib is on a bend; the straight's end caps are a
drawing question, not a profile one.

## Porting impact

A cell whose slab is a bbox draws it the way gdsfactory9 does — a rectangle from
the core's own extent, grown by the offset (`cspdk.si220.tech.add_bbox_slab`).
Where gdsfactory9 composes the extrusion (its `coupler` applies the bbox at two
levels) the rectangle grows by twice the offset; that is measured on the
reference, not assumed. A cell that draws its slab as polygons (a taper, an MMI)
transcribes exactly and needs none of this.
