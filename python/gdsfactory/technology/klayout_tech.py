"""gdsfactory10's mirror of gdsfactory9's ``technology/klayout_tech.py``.

gdsfactory9's ``KLayoutTechnology`` needs the KLayout Python package; gdsfactory10 does
not depend on KLayout, so it stays a stub in review. The two D25 macro string
constants are ported.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import module_getattr, removed

__all__ = ["KLayoutTechnology", "prefix_d25", "suffix_d25"]

prefix_d25 = """<?xml version="1.0" encoding="utf-8"?>
<klayout-macro>
 <description/>
 <version/>
 <category>d25</category>
 <prolog/>
 <epilog/>
 <doc/>
 <autorun>false</autorun>
 <autorun-early>false</autorun-early>
 <priority>0</priority>
 <shortcut/>
 <show-in-menu>true</show-in-menu>
 <group-name>d25_scripts</group-name>
 <menu-path>tools_menu.d25.end</menu-path>
 <interpreter>dsl</interpreter>
 <dsl-interpreter-name>d25-dsl-xml</dsl-interpreter-name>
 <text>

"""
"""The D25 macro prologue, as gdsfactory's."""

suffix_d25 = """
</text>
</klayout-macro>
"""
"""The D25 macro epilogue, as gdsfactory's."""


removed(
    "gdsfactory.technology.klayout_tech",
    "KLayoutTechnology",
    "gdsfactory10 does not depend on klayout; there is no KLayoutTechnology",
)


def __getattr__(name: str) -> Any:
    return module_getattr(__name__, name)
