# `upstream/` — the pinned gdsfactory9 reference

This directory is the **reference oracle**. It holds one
uv project whose only dependency is the pinned gdsfactory9
(`v9.51.0`, `d3b218d916fe8d8601c46ff49edf9e32bca65cef`, the last
gdsfactory 9 release), in its own
`upstream/.venv`.

It exists because the local SDK now imports as `gdsfactory` too: two packages
of the same top-level name cannot live in one site-packages, so gdsfactory9 is
never co-imported. Instead:

- `just upstream-venv` syncs this environment;
- `upstream/upstream.py` (running in the SDK environment) launches `worker.py`
  (running here) as a subprocess, one build per request, and returns a bundle:
  GDS bytes, ports, bbox, netlist and info;
- the SDK builds the same factory from its own package and the caller compares
  the two bundles (GDS by XOR, ports/netlists as data).

Source-only tooling (the mirror disposition, the package-surface ledger, the
component docstrings) reads the gdsfactory9 package **tree** by path
(`upstream/.venv/.../gdsfactory`) rather than importing it.

## Moving the pin

Edit `rev` in `pyproject.toml`, then `just upstream-venv` to rewrite `uv.lock`. Keep
the comment's version/date in step, and `UPSTREAM_GF9_TAG` in
`scripts/triage.py` (the source the triage API view links to). Moving it is a
deliberate one-line change; the ported suite is re-merged from the new tag's
tests by hand.

The pin is the last gdsfactory 9 release, not a gdsfactory 10 pre-release:
this SDK becomes gdsfactory 10, so 9 is the released contract it is compared
against.
