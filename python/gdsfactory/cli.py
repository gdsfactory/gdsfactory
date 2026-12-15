"""The mirror surface for gdsfactory's ``cli.py``.

gdsfactory10's own command line ships in a separate distribution, so this
package has no `gdsfactory.cli` app; this module exists only so the mirror has a
`cli.py` at gdsfactory's path, and gdsfactory's click commands are removed
names.
"""

from __future__ import annotations

from gdsfactory._removed import module_getattr, removed

_CLI_GONE = "The `gdsf` command line for gdsfactory10 ships in a separate distribution"

removed("gdsfactory.cli", "Migration", _CLI_GONE)
removed("gdsfactory.cli", "app", _CLI_GONE)
removed("gdsfactory.cli", "diff", _CLI_GONE)
removed("gdsfactory.cli", "from_updk_command", _CLI_GONE)
removed("gdsfactory.cli", "gds_diff", _CLI_GONE)
removed("gdsfactory.cli", "install_git_diff", _CLI_GONE)
removed("gdsfactory.cli", "install_klayout_genericpdk", _CLI_GONE)
removed("gdsfactory.cli", "layermap_to_dataclass", _CLI_GONE)
removed("gdsfactory.cli", "merge_gds", _CLI_GONE)
removed("gdsfactory.cli", "show", _CLI_GONE)
removed("gdsfactory.cli", "version", _CLI_GONE)
removed("gdsfactory.cli", "watch", _CLI_GONE)
removed("gdsfactory.cli", "write_cells", _CLI_GONE)


def __getattr__(name: str) -> object:
    return module_getattr("gdsfactory.cli", name)


__all__ = []
