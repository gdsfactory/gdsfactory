# A port's kind is a domain from its cross-section, not a free string

!!! abstract "In one line"
    A port is `optical`, `electrical` or `unspecified`, taken from its
    cross-section's `domain`. gdsfactory9's `port_type` string is kept as a
    compatibility view.

## gdsfactory9

A `Port` carries a free-form `port_type` string (`optical`, `electrical`,
`vertical_te`, `placement`, ...). It defaults to `optical` and is set per port.
A cross-section's `Section` can name the `port_types` its extruded ports get.
Routing picks its default bend from the string: an `electrical` port gets a
square corner.

## gdsfactory10

A `CrossSection` has a **`domain`**: `optical`, `electrical` or `unspecified`.
Both `gf.CrossSection(...)` and `gf.cross_section(...)` derive `domain` from
`port_type`, `port_types`, or a primary `Section.port_types` when `domain=` is
omitted; if none is given, they default to `unspecified` and emit a warning
(passing `domain="unspecified"` explicitly stays silent). Every port has a
domain too. It comes from the port's cross-section unless the port overrides it
with `domain=` or `port_type=`. The domain is part of the cell's content
address.

A port also has an `info` dict. Its values are not part of the content address.

`port_type` stays as a compatibility surface:

- Setting `electrical` or `optical` sets the domain.
- Setting any other value also stores it in `info["port_type"]`.
  `vertical_*` and `edge_coupler` set the domain to optical, and `placement`
  sets it to unspecified.
  The generic grating couplers give their fibre port `vertical_te` or
  `vertical_tm`, and `add_fiber_array` does not route to such a port.
- Reading `port.port_type` returns `info["port_type"]` if it is set, otherwise
  the domain's name. That name can be `unspecified`.

The generic PDK's metal cross-sections are electrical: `metal_routing`,
`metal1`-`metal3`, `heater_metal`, `cpw`, `gs` and `gsg`. Its other
cross-sections are optical.

## Why

A PDK states once what kind of port a cross-section produces, and that
statement travels with the cross-section. Before this, the PDK kept a map from
cross-section names to port types. A project could not override that map,
because its `cpw` and the generic `cpw` shared a name (gdsfactory10 issue 434).

## Porting impact

- A PDK that sets `port_types` on a `Section` keeps working on the primary
  section (`Section(..., port_types=("electrical", "electrical"))` transfers
  into `domain="electrical"`), or can declare the domain directly on the
  cross-section: `gf.CrossSection(name, bands, domain="electrical")`,
  or `cross_section(..., domain="electrical")`.
- Code that compares `port.port_type` to `"optical"` should also accept
  `"unspecified"` when it means "not electrical". Foreign (GDS-imported) ports
  and gdsfactory10's built-in cross-sections are unspecified.
- `Pdk.port_types` and `gf.port_type_of` no longer exist. Read
  `cross_section.domain` or `port.domain` instead.
