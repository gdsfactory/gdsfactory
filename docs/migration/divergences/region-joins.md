# Region sizing and corner modes

`Component.offset` and `Component.over_under` support the same six
`corner_mode` choices as gdsfactory9. They use native grid geometry,
not KLayout. The mode controls how far each shifted edge can extend
along its tangent past the original corner. If the two edges would meet
farther away, a straight cut connects their capped ends.

| Mode | Maximum extension as a multiple of the absolute offset |
| --- | ---: |
| 0 | 0 (bevel) |
| 1 | √2 − 1 |
| 2 (default) | 1 |
| 3 | √2 + 1 |
| 4 | 10 |
| 5 | 100 |

For example, growing a 4 × 3 µm rectangle by 1 µm produces a 6 × 5 µm
rectangle in mode 2. Mode 0 cuts a 1 × 1 µm right triangle off each
corner. When shrinking, the same choice applies to reentrant corners.
`over_under` uses the requested mode on both passes.

Like gdsfactory9, both read through placed cells. Pass `recursive=False` to
edit the component's own shapes only. gdsfactory9 removes the old shapes from
the placed cells themselves. gdsfactory10 places copies without them instead,
so other users of those cells are not affected.

## Porting impact

The offset runs on merged contours. Intersections, clipping and snapping
to database units can still differ between engines, particularly where
slanted edges overlap or very short edges collapse. Compare the final
regions, not just their bounding boxes, when qualifying a mask.

`fix_width` is a separate morphological opening using a limited miter.
It does not take a corner mode.
