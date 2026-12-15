"""gdsfactory10's mirror of gdsfactory9's ``difftest_git.py``.

gdsfactory9 installs a git diff driver that renders GDS diffs. gdsfactory10's own diff
tooling owns that, so the name is removed and raises ``MigrationError``.
"""

from __future__ import annotations

import typing

from gdsfactory._removed import module_getattr, removed

removed(
    "gdsfactory.difftest_git",
    "gdsdiff_git",
    "gdsfactory10's diff tooling owns GDS comparison; gdsfactory9's git diff driver is "
    "not mirrored",
)


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)


__all__ = []
