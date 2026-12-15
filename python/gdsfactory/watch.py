"""gdsfactory10's mirror of gdsfactory9's ``watch.py``.

gdsfactory9's watcher reloads cells while a script runs. In gdsfactory10 a host
application owns the project watcher,
so gdsfactory9's names are removed: reaching one raises ``MigrationError``.
"""

from __future__ import annotations

import typing

from gdsfactory._removed import module_getattr, removed

removed(
    "gdsfactory.watch",
    "FileWatcher",
    "a host application watches the project; gdsfactory9's script "
    "watcher is not mirrored",
)
removed(
    "gdsfactory.watch",
    "show",
    "a host application watches the project; gdsfactory9's script "
    "watcher is not mirrored",
)
removed(
    "gdsfactory.watch",
    "watch",
    "a host application watches the project; gdsfactory9's script "
    "watcher is not mirrored",
)


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)


__all__ = []
