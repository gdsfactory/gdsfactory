"""The demo cell library: gdsfactory9's basic cells, rebuilt with the `gdsfactory10` SDK.

A project is a Python package. Each `@gdsfactory.cell` / `@gdsfactory.xsection` is
registered under its dotted module path, so `demo.xsections.strip` is the
cross-section in this package's `xsections` module and
`demo.bends.bend_euler.bend_euler` the Euler bend in `bends/bend_euler.py`.

The category packages and implementation files follow the pinned
gdsfactory's `component_functions` structure. Related variants
share their base cell's file, and each category re-exports its factories,
so `from demo.bends import bend_euler` remains convenient. Implementation
files import siblings from their defining files, not category re-exports.
Each cell reproduces its
gdsfactory namesake's geometry and port names and positions. The cell modules
are a **verbatim copy of `gdsfactory.components`** (`just demo-gen`):
they import `gdsfactory.component_functions` absolutely, so the same source resolves
under `demo.` and the demo cannot drift from the SDK. Composite cells are
assembled as gdsfactory's are: references moved and connected by their ports
(`c << child`, `connect`, `mirror`), and the children's ports re-exported.

Importing the package imports every one of its modules, so `import demo`
declares and builds the whole library in one build: the submodule imports nest
inside this package's import rather than each being a top-level import with a
write of its own.
"""

import importlib
import pkgutil

for _info in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_info.name}")
del _info
