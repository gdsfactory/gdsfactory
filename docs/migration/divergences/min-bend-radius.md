# A cross-section carries a minimum bend radius, not a default one

!!! abstract "In one line"
    `CrossSection` has `radius_min` only. A bend has its own default radius and
    never reads one from the cross-section.

## gdsfactory9

`CrossSection` carries `radius` (the default a bend falls back to for
`radius=None`) **and** `radius_min` (the smallest bend radius the profile
supports); a bend validates its radius against `radius_min`, and
`allow_min_radius_violation` overrides the check.

## gdsfactory10

A `CrossSection` carries only **`radius_min`**, the process's minimum. A bend
has its own non-null default `radius` and never reads a bend radius from the
cross-section; a router or materializer chooses a route's radius,
and a bend accepts `allow_min_radius_violation`.

## Why

A minimum is a property of the process, a default radius is a property of a
bend, and a route's radius belongs to the router. gdsfactory9 put the default on
the cross-section because the materializer did not exist yet.

## Porting impact

A caller that reads `cross_section.radius`, or relies on `bend(radius=None)`
defaulting to the cross-section, must pass a radius explicitly. gdsfactory9's
`CrossSection(..., radius=)` is accepted, and the `radius` is dropped with a
warning. The same goes for the presets, such as
`gf.cross_section.strip(radius=)`.
`gf.CrossSection(name, bands, radius_min=…)` is the new spelling.
