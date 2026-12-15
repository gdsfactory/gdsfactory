# Netlist nets come from recorded connections, not coincident ports

!!! abstract "In one line"
    `get_netlist` lists a net only for a connection the cell recorded
    (`connect`, a router); gdsfactory9 also matches coincident ports by
    position, width and type.

## gdsfactory9

`get_netlist` has no record of how references were joined. It infers nets
by matching ports: two instance ports at the same centre, with opposite
orientation, the same width and the same port type are one net
(`port_matcher`). Ports that touch without being connected still form a net,
and a deliberate `connect` between ports of different widths does not.
`route_quad` draws a polygon and leaves no trace in the netlist, so a
quad-routed pair is a net only if its ports also happen to coincide.

## gdsfactory10

Connectivity is recorded when it is made and never inferred from geometry. `connect` records the pair, including one made with
`allow_width_mismatch=True`, and every router records the ports it joins,
`route_quad` included. Two ports that coincide without a recorded connection
are not a net.

## Why

Coincident geometry is a guess at intent: stacked shapes whose ports share a
centre are not wired together, and a width-mismatched `connect` is exactly
what the designer asked for. Recording the connection keeps the netlist equal
to what the cell's code says, and leaves shorts and opens to LVS.

## Porting impact

In every affected cell gdsfactory10's netlist is the correct one, so these stay
divergences rather than being changed to match gdsfactory9:

| Cell | gdsfactory9 | gdsfactory10 |
|---|---|---|
| `inductor` | 2 nets from stacked rectangles whose ports share a centre | none: nothing connects them |
| `rectangles` | 4 nets from concentric rectangles whose ports share a centre | none: nothing connects them |
| `pad_gsg_open`, `pad_gsg_short` | no net for the `route_quad` ground-to-pad routes | both routed connections |
| `resonator_lumped` | drops the width-mismatched capacitor-to-lead `connect` | keeps it |

Matching gdsfactory9 would mean adding connects no one asked for, dropping
recorded ones, or inferring nets from geometry again, which gdsfactory10
rules out. The cells are also listed in the [per-cell divergences](cells.md).
A port that needs a net calls `connect` or a router; one that must not have
one leaves the ports unconnected.
