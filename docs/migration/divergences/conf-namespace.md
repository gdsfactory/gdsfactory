# `gf.CONF` is a compatibility namespace, not a config

!!! abstract "In one line"
    `gf.CONF` stores what you set and hands it back, but gdsfactory10 never reads
    it, and a name you never set reads back as `None`, so
    `getattr(gf.CONF, name, default)` returns `None`, not `default`.

## gdsfactory9

`gf.CONF` is a process-wide, mutable settings object. Code reads optional
settings from it with a fallback, `getattr(gf.CONF, "metal_stack", 2)`, and
gets the fallback when the name is not defined.

## gdsfactory10

gdsfactory10 has no global config.
`gf.CONF` exists only so that code written for gdsfactory9 imports without
failing. A value set on it is stored and read back, with a
`GdsfDivergenceWarning` once per name, and gdsfactory10's own behaviour does not
depend on it.

A name that was never set does not raise `AttributeError`: it reads back as
`None` and warns once per name. `getattr` uses its default only when the
attribute raises, so `getattr(gf.CONF, name, default)` returns `None` for an
unset name, never `default`.

## Why

Reading back `None` keeps gdsfactory9 code that touches `CONF` importing instead
of crashing at import, while making no promise that a setting does anything.

## Porting impact

Do not rely on a `getattr(gf.CONF, name, default)` fallback: the PDK gets
`None` where it expected the default and fails later, or builds something
different, far from the line that read it. Read such a setting from the PDK's
own configuration instead (a module constant, or a parameter of the function
that needs it), and treat a `CONF` read warning in a port as a bug to fix.
