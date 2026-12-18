"""A project's own material constants.

gdsfactory10-only, with no gdsfactory9 counterpart. A project binds a `MaterialLibrary`,
conventionally `MATERIALS` in its `tech.py`, to override or extend the
builtin material table: an entry replaces the builtin entry it names (by name
or alias) outright, and an entry no builtin names is added. An entry is taken
whole: every field carries a value, so an entry that sets only `n` also sets
the rest to their defaults.

Plain dataclasses, so `technology.source.literal` writes one back as the call
that builds it.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from typing import TypedDict, cast


class _MaterialFields(TypedDict, total=False):
    n: float
    k: float
    wavelength: float
    thermal_conductivity: float
    dielectric_constant: float | None
    conductivity: float | None
    aliases: list[str]
    note: str


__all__ = ["LibraryMaterial", "MaterialLibrary"]


@dataclass(kw_only=True)
class LibraryMaterial:
    """One material's first-simulation constants.

    Args:
        n: real refractive index at `wavelength`.
        k: extinction coefficient at `wavelength`.
        wavelength: the wavelength `n` and `k` are quoted at, in µm.
        thermal_conductivity: in W/(m·K).
        dielectric_constant: static relative permittivity; None for a conductor.
        conductivity: electrical conductivity in S/m; None for an insulator.
        aliases: other names the material is looked up by, case-insensitively.
        note: where the numbers come from.
    """

    n: float = 1.0
    k: float = 0.0
    wavelength: float = 1.55
    thermal_conductivity: float = 0.0
    dielectric_constant: float | None = None
    conductivity: float | None = None
    aliases: list[str] = field(default_factory=list)
    note: str = ""


@dataclass(kw_only=True)
class MaterialLibrary:
    """A project's materials, keyed by name."""

    materials: dict[str, LibraryMaterial] = field(default_factory=dict)

    def get(self, name: str) -> LibraryMaterial | None:
        """The entry `name` names, by name or alias, case-insensitively."""
        wanted = name.strip().lower()
        for key, material in self.materials.items():
            if key.strip().lower() == wanted or any(
                alias.strip().lower() == wanted for alias in material.aliases
            ):
                return material
        return None

    def to_dict(self) -> dict[str, _MaterialFields]:
        """Each entry as a plain dict, keyed by name."""
        return {
            name: cast(_MaterialFields, asdict(material))
            for name, material in self.materials.items()
        }

    @classmethod
    def from_dict(cls, materials: Mapping[str, object]) -> MaterialLibrary:
        """The library `to_dict` describes; an unknown field or a malformed
        entry is a `ValueError`."""
        known = {f.name for f in fields(LibraryMaterial)}
        out: dict[str, LibraryMaterial] = {}
        for name, entry in materials.items():
            if not isinstance(entry, dict):
                raise ValueError(
                    f"material {name!r}: expected a mapping of fields, "
                    f"got {type(entry).__name__}"
                )
            unknown = set(entry) - known
            if unknown:
                raise ValueError(
                    f"material {name!r}: unknown field(s) {', '.join(sorted(unknown))}"
                )
            aliases = entry.get("aliases")
            if aliases is not None and (
                not isinstance(aliases, list)
                or not all(isinstance(alias, str) for alias in aliases)
            ):
                raise ValueError(
                    f"material {name!r}: aliases must be a list of strings"
                )
            out[name] = LibraryMaterial(**cast(_MaterialFields, entry))
        return cls(materials=out)

    @classmethod
    def from_json(cls, source: str | pathlib.Path) -> MaterialLibrary:
        """From JSON text `{"materials": {...}}`, or a path to a file holding it."""
        text = source
        if isinstance(source, pathlib.Path) or (
            isinstance(source, str) and not source.lstrip().startswith("{")
        ):
            text = pathlib.Path(source).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text).get("materials", {}))

    def to_json(self, path: str | pathlib.Path) -> None:
        """Write the library as `{"materials": {...}}` to `path`."""
        file = pathlib.Path(path)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(
            json.dumps({"materials": self.to_dict()}, indent=2), encoding="utf-8"
        )

    def to_source(self) -> str:
        """The Python call that builds this library.

        A dataclass is rendered through its fields, so `source.write` emits the
        same text without calling this method.
        """
        from gdsfactory.technology.source import literal

        return literal(self)
