# `add_pads_top` keeps the device upright

!!! abstract "In one line"
    `gf.routing.add_pads_top` preserves the device's orientation and places
    pads above it; select north-facing contacts. Selecting south-facing
    contacts emits a `GdsfDivergenceWarning`.

## gdsfactory9

`add_pads_top` delegates to `add_pads_bot` and mirrors the entire result
vertically. That flips the device upside down as well, so callers pass
south-facing contacts (`e4`) to route to the top pad row, and north-facing
contacts wrap back across the device.

## gdsfactory10

`add_pads_top` selects ports on the original device, mirrors the device into
the south-facing routing frame, routes to the pad row, and mirrors the
completed assembly back. The device keeps its original orientation and the
pads sit above it.

If any selected port faces south (`270` degrees), `add_pads_top` emits a
`GdsfDivergenceWarning` noting that those contacts face away from the top
pads.

## Why

Flipping an asymmetric component (such as an MZI with a heater on the upper
arm) moves its features to the wrong arm and causes north-facing heater
contacts to route across the waveguides (#4956).

## Porting impact

Calls to `add_pads_top` that explicitly selected south-facing ports
(for example `port_names=("l_e4", "r_e4")`) to compensate for gdsfactory9's
vertical flip should switch to the corresponding north-facing ports
(`("l_e2", "r_e2")`).
