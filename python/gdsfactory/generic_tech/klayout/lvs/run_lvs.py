"""gdsfactory10's mirror of the KLayout DRC/LVS runner in ``generic_tech.klayout.lvs.run_lvs``.

gdsfactory10 does not depend on KLayout, so these names are removed: reaching one raises
``MigrationError``. Run DRC/LVS in KLayout itself.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "build_switches_string",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "check_klayout_version",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "check_layout_type",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "check_lvs_results",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "generate_klayout_switches",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "get_run_top_cell_name",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "get_top_cell_names",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "main",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.run_lvs",
    "run_check",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)


__all__ = []
