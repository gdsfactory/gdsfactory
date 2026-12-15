"""gdsfactory10's mirror of the KLayout DRC/LVS runner in ``generic_tech.klayout.lvs.drc_malformed.run_drc``.

gdsfactory10 does not depend on KLayout, so these names are removed: reaching one raises
``MigrationError``. Run DRC/LVS in KLayout itself.
"""

from __future__ import annotations

import typing

from gdsfactory._removed import module_getattr, removed

removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "build_switches_string",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "check_drc_results",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "check_klayout_version",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "check_layout_path",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "generate_klayout_switches",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "get_rules_with_violations",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "get_run_top_cell_name",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "get_top_cell_names",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "main",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "run_check",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)
removed(
    "gdsfactory.generic_tech.klayout.lvs.drc_malformed.run_drc",
    "run_single_processor",
    "gdsfactory10 does not run KLayout DRC/LVS; run it in KLayout itself",
)


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)


__all__ = []
