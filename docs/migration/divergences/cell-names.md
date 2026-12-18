# A cell name is encoded and capped, not echoed

!!! abstract "In one line"
    A generated name is built from structure-name-safe parts and at most 32
    characters long. gdsfactory9 echoed a value's punctuation into the name and
    capped it at `CONF.max_cellname_length` (64 by default).

## gdsfactory9

`kfactory.serialization.get_cell_name` assembled a name from the factory and its
settings, with two properties:

- `dict2name` made each **value** structure-name-safe, through `clean_name`'s
  map: `-` became `m`, `.` became `p`, `@` became `_`, other punctuation became
  `_` or was dropped. `port_orientations=(180, 90, 0, -90)` read
  `PO180_90_0_m90`, and a negative size read `S2_m10`.
- a name longer than `max_cellname_length` (gdsfactory9's `CONF` value, 64 by
  default) was cut to `max_cellname_length - 9` and suffixed with `_` and eight
  hex digits of a hash of the whole name, so two long names that share a prefix
  stayed distinct.

## gdsfactory10

A realization is named `<leaf>_<P><value>…` — the definition's leaf, then each
setting as the first letter of every `_`-separated word plus the value — and
exported as `<project>.<leaf>_<P><value>…`. The same two properties hold, and
differ in three places:

- Every part of a generated name is encoded with `clean_name`'s map again, so a
  negative setting reads `M100`, not `-100`, and a string parameter's
  punctuation reads `m`/`p`/`_`.
- The `@<16 hex>` **code fingerprint** a fingerprinted callback's name carries
  (a lambda, a closure, or a function passed as a factory argument) is dropped
  from the name. The definition keeps it, and the writer records that identity
  in the cell's metadata as `kfactory:definition`, next to `kfactory:settings`:
  it is the cache's identity, not layout information.
- The cap is **32 characters**, the GDSII structure-name limit, and it applies
  to the in-memory `.name` as well as to the exported structure name. A name
  over the cap keeps a prefix and eight hex digits of a hash over the whole
  name. A `Component.write`/`gf.write_gds` call changes the cap with
  `max_name_length=` (at least 10); there is no global setting to change, as
  `gf.CONF` is never read (see [the `gf.CONF` divergence](conf-namespace.md)).

The project prefix keeps its separating dot as long as the whole name fits; a
project name that leaves no room for the cell's own name is dropped.

## Why

A GDSII structure name is limited to 32 characters. A writer accepts more, but a
reader need not, and a name one tool truncates stops matching the same cell in
another file, in a netlist, or in a DRC deck. `[A-Za-z][A-Za-z0-9_]*` is the set
dataprep, DRC decks, netlisters and mask-shop flows assume, which
`-` and `@` are outside of.

gdsfactory9's 64 left names over the format limit, and shipped a 16-hex
`@` fingerprint that was neither readable nor a structure-name character.
gdsfactory10 keeps names inside the limit, keeps them readable for as long as
the budget allows, and keeps them unique through the hash suffix.

## Porting impact

- Generated names change shape: shorter, and with no `-`, no `@` and no
  fingerprint. A test that hard-codes an expected name needs the new one; the
  factory call it came from is the sturdier assertion.
- Golden files that record names (netlists, settings, GDS reference data) change
  once. The store name `factory$key` does not change, so caches and
  `parse_cell_name` keep working.
- Setting `gf.CONF.max_cellname_length` no longer does anything. Pass
  `max_name_length=` to the write instead, when a budget other than the default
  is needed.
- A cell named by hand (`gf.Component("name")`) is not renamed in memory; an
  export bounds it only when the caller asks with `max_name_length=`.
