# `ring_single_pn` draws the undoped slab exact

!!! abstract "In one line"
    The undoped slab keeps a different set of vertices, so the two slabs XOR
    to 0.033 µm².

## gdsfactory9

`ring_single_pn` extrudes the undoped `rib` arc with
`simplify={SLAB90 band: 0.05}`, so shapely's `LineString.simplify`
(Douglas-Peucker) drops the slab's near-collinear points.

## gdsfactory10

`demo.rings.ring_single_pn` simplifies the same slab with `gf.simplify` at the
same tolerance,
but keeps a different set of vertices, because gdsfactory9's simplify is
knife-edge on its input floats: gdsfactory9's numpy path and cross-section band
arithmetic differ from the demo's by ~1 ULP, which flips the Douglas-Peucker
decision. The two slabs XOR to 0.033 µm².

## Why

Reproducing those vertices would mean replicating gdsfactory9's whole float
pipeline bit for bit, which is more fragile than the cosmetic slab difference is
worth.

## Porting impact

`ring_single_pn` is `ported` and an accepted divergence in
[`divergences.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/divergences.toml)
for the `gds` and `parity` checks, rather than being held to an exact match.
