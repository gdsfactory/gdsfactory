"""gdsfactory10's mirror of gdsfactory9's ``config.py``.

gdsfactory9's global configuration is a mutable, process-wide singleton:
``CONF`` is kfactory's ``config`` patched in place, over pydantic-settings, and
the module also fixes a set of machine-specific paths at import. gdsfactory10 has no
global config — a store is opened explicitly and its settings live with the
project — so the fixed paths and path types are *removed* names
that raise ``MigrationError`` on access.

``CONF`` is the one exception: existing gdsfactory9 code (PDKs, projects) sets
and reads it, and after the rename gdsfactory10 *is* the ``gdsfactory`` package, so a
permissive namespace keeps that code importing. It stores what it is given and
hands it back, warning once per name, while gdsfactory10 itself never reads it.

``ErrorType`` and ``get_number_of_cores`` stay implemented.
"""

from __future__ import annotations

import os
import typing
import warnings
from enum import Enum, auto

from gdsfactory._migration import GdsfDivergenceWarning, mirrors
from gdsfactory._removed import module_getattr, removed

__all__ = ["CONF", "ErrorType", "get_number_of_cores"]

removed(
    "gdsfactory.config",
    "Config",
    "gdsfactory10 has no global config; open a store with gdsfactory.open_store / "
    "gdsfactory.build and keep settings with the project",
)
removed(
    "gdsfactory.config",
    "GDSDIR_TEMP",
    "gdsfactory10 has no fixed temp directory; the store chooses its own",
)
removed(
    "gdsfactory.config",
    "PATH",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)
removed(
    "gdsfactory.config",
    "PathType",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)
removed(
    "gdsfactory.config",
    "Paths",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)
removed(
    "gdsfactory.config",
    "cwd",
    "gdsfactory10 does not expose the process working directory; paths are "
    "project-relative",
)
removed(
    "gdsfactory.config",
    "diff_path",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)
removed(
    "gdsfactory.config",
    "home",
    "gdsfactory10 does not expose the process home directory",
)
removed(
    "gdsfactory.config",
    "home_path",
    "gdsfactory10 does not expose the process home directory",
)
removed(
    "gdsfactory.config",
    "logpath",
    "gdsfactory10 has no global log file; it logs through the host application",
)
removed(
    "gdsfactory.config",
    "module_path",
    "gdsfactory10 does not expose its install path",
)
removed(
    "gdsfactory.config",
    "plugins",
    "gdsfactory10 has no plugin registry; import a package to read its version",
)
removed(
    "gdsfactory.config",
    "print_version_plugins",
    "gdsfactory10 has no plugin registry; import a package to read its version",
)
removed(
    "gdsfactory.config",
    "print_version_plugins_raw",
    "gdsfactory10 has no plugin registry; import a package to read its version",
)
removed(
    "gdsfactory.config",
    "repo_path",
    "gdsfactory10 does not expose its source path",
)
removed(
    "gdsfactory.config",
    "rich_output",
    "gdsfactory10 does not configure rich output; it does not depend on rich ",
)
removed(
    "gdsfactory.config",
    "sparameters_path",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)
removed(
    "gdsfactory.config",
    "valid_port_orientations",
    "gdsfactory10's ports are read-only and carry their own orientation",
)


class _Conf:
    """gdsfactory9's global ``CONF`` as a permissive namespace gdsfactory10 never reads.

    gdsfactory9's ``CONF`` is a process-wide mutable singleton; gdsfactory10 has no
    global config, so its own behaviour must not depend on this
    object. It exists for *compatibility*: a PDK or project written for
    gdsfactory9 sets values on ``gf.CONF`` and reads them back, and importing
    that code as-is should not fail. A value set here is stored and handed back;
    gdsfactory10 never acts on it, so each set warns once per name.

    A name that was never set reads back as ``None`` — so a reader sees a value
    instead of a crash — and warns once per name. Because nothing raises
    ``AttributeError``, ``getattr(gf.CONF, name, default)`` returns ``None`` for
    an unset name, never ``default``. A project setting that should reach a PDK
    is applied by the host *before* the PDK imports, never read from here.
    """

    _values: dict[str, object]
    _warned: set[str]

    def __init__(self) -> None:
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_warned", set())

    def __setattr__(self, name: str, value: object) -> None:
        self._values[name] = value
        self._warn(name, "set")

    def __getattr__(self, name: str) -> object:
        # `__getattr__` runs only for a name not found normally. A dunder must
        # raise (pickling, `copy`, the REPL), never read back as `None`.
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        self._warn(name, "read")
        return None

    def _warn(self, name: str, action: str) -> None:
        warned = object.__getattribute__(self, "_warned")
        if (action, name) in warned:
            return
        warned.add((action, name))
        if action == "set":
            message = (
                f"gdsfactory.CONF.{name} was set but gdsfactory10 ignores it: gdsfactory10 has "
                "no global config, so the setting does not change its behaviour "
                ". It is stored so gdsfactory code that reads it "
                "back keeps working."
            )
        else:
            message = (
                f"gdsfactory.CONF.{name} was never set; gdsfactory10 returns None for it "
                "because it has no global config. "
                f"getattr(gf.CONF, {name!r}, default) returns None here, not "
                "default; read the setting from the PDK's own configuration "
                "instead."
            )
        warnings.warn(message, GdsfDivergenceWarning, stacklevel=3)

    def as_dict(self) -> dict[str, object]:
        """The values that were set, as a plain dict."""
        return dict(object.__getattribute__(self, "_values"))

    def __contains__(self, name: str) -> bool:
        return name in object.__getattribute__(self, "_values")

    def __repr__(self) -> str:
        values = object.__getattribute__(self, "_values")
        return f"<gdsfactory.CONF (gdsfactory10 compatibility namespace): {values!r}>"


CONF = _Conf()
"""gdsfactory9's global config, as a compatibility namespace gdsfactory10 never reads."""


class ErrorType(Enum):
    """Whether a bend-radius violation raises, warns or is ignored (gdsfactory9's)."""

    ERROR = auto()
    WARNING = auto()
    IGNORE = auto()


@mirrors("gdsfactory.config.get_number_of_cores")
def get_number_of_cores() -> int:
    """The number of cores/threads available, as gdsfactory9's.

    Returns:
        Computed integer value.

    Example:
        ```gdsf
        from gdsfactory.config import get_number_of_cores

        n = get_number_of_cores()
        assert n >= 1
        n
        ```
    """
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return len(affinity(0))
    return os.cpu_count() or 1


def __getattr__(name: str) -> typing.Never:
    return module_getattr(__name__, name)
