"""gdsfactory10's mirror of gdsfactory9's ``read/__init__.py``."""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

from .from_gdspaths import (
    from_gdsdir,
    from_gdspaths,
)
from .from_np import (
    from_image,
    from_np,
)
from .from_yaml import from_yaml
from .import_gds import (
    import_gds,
    import_gds_multiple_top_cells,
    import_oas,
)

# The uPDK and YAML-template importers are not carried: gdsfactory10's importer is the
# Rust `.pic.yml` path.
removed(
    "gdsfactory.read",
    "from_updk",
    "gdsfactory10's importer is the Rust `.pic.yml` path (gdsfactory.read.from_yaml); the "
    "uPDK (OpenEPDA) importer is not carried",
)
removed(
    "gdsfactory.read",
    "cell_from_yaml_template",
    "YAML templates need PyYAML/jinja2, which gdsfactory10 does not carry; use the Rust "
    "`.pic.yml` importer",
)

__all__ = [
    "cell_from_yaml_template",
    "from_gdsdir",
    "from_gdspaths",
    "from_image",
    "from_np",
    "from_updk",
    "from_yaml",
    "import_gds",
    "import_gds_multiple_top_cells",
    "import_oas",
]


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)
