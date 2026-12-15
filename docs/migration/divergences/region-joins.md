# Region arithmetic uses a miter join, matching KLayout's default

!!! abstract "In one line"
    `offset`/`over_under` are `geo`, not KLayout, but they miter as KLayout's
    default does: orthogonal geometry is identical, an acute corner may differ.

## gdsfactory9

`Component.offset`/`over_under`/`fix_width` are KLayout `Region.size`/boolean
ops with a `corner_mode`; its default, mode 2, is a **miter** (a square offset
by `d` stays a square).

## gdsfactory10

The region ops are built on `geo`'s `Buffer`
with a **miter** join (`Miter(π/3)`, a miter limit of 2), and the result is
snapped to database units. Orthogonal geometry and `over_under` are identical
to gdsfactory9's; a corner sharper than 60° is cut at that limit, which need not
match KLayout's by a small area (measured: an acute triangle offsets to a
≈0.95 µm² XOR). `corner_mode` is accepted, but only the default is honoured: a
non-default mode warns rather than silently drawing a miter.

## Why

gdsfactory10 has no KLayout.
The miter join is the closest `geo` offers to gdsfactory9's default, so it is
chosen over `geo`'s rounded default.

## Porting impact

A cell whose slab is a region **offset** of an arbitrary shape (a crossing grown
by the offset and clipped to its bbox) may still differ at an acute corner; the
difference is named and measured. A cell whose slab is a **drawn** outline that
is only unioned and clipped (an MMI, a taper) is exact, because no offset of an
arbitrary region is involved. A port that passes a non-default `corner_mode`
gets a warning and the miter.
