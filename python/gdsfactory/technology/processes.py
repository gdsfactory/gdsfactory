"""gdsfactory10's mirror of gdsfactory9's ``technology/processes.py``.

gdsfactory9's process steps are pydantic dataclasses; gdsfactory10 re-models them as
plain dataclasses (no pydantic dependency) with the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gdsfactory.technology.layer_views import Layer

__all__ = [
    "Anneal",
    "ArbitraryStep",
    "DopingConstant",
    "Etch",
    "Grow",
    "ImplantGaussian",
    "ImplantPhysical",
    "Lithography",
    "Planarize",
    "ProcessStep",
]


@dataclass(kw_only=True)
class ProcessStep:
    """Generic process step."""

    name: str | None = None


@dataclass(kw_only=True)
class Lithography(ProcessStep):
    """A lithography step: a logical mask from one or many layers."""

    layer: Layer | None = None
    layers_or: list[Layer] | None = None
    layers_diff: list[Layer] | None = None
    layers_and: list[Layer] | None = None
    layers_xor: list[Layer] | None = None
    resist_thickness: float | None = 0
    positive_tone: bool = True
    planarization_height: float | None = None


@dataclass(kw_only=True)
class Grow(Lithography):
    """Masking plus addition of material plus liftoff."""

    thickness: float = 0.0
    material: str = ""
    type: str = ""
    rate: float | None = None


@dataclass(kw_only=True)
class Etch(Lithography):
    """Masking plus removal of material plus strip."""

    material: str = ""
    depth: float = 0.0
    type: str = "anisotropic"
    rate: float | None = None


@dataclass(kw_only=True)
class ImplantPhysical(Lithography):
    """Masking plus physical ion implantation plus strip."""

    ion: str = ""
    energy: float = 0.0
    dose: float = 0.0
    tilt: float | None = None
    twist: float | None = None
    rotation: float | None = None


@dataclass(kw_only=True)
class ImplantGaussian(Lithography):
    """Masking plus Gaussian ion implantation plus strip."""

    ion: str = ""
    peak_conc: float = 0.0
    range: float = 0.0
    vertical_straggle: float | None = None
    lateral_straggle: float | None = None


@dataclass(kw_only=True)
class DopingConstant(Lithography):
    """Constant doping for simplified processes."""

    ion: str = ""
    peak_conc: float = 0.0
    zmin: float = 0.0
    zmax: float | None = None
    into_materials: list[str] = field(default_factory=list)


@dataclass(kw_only=True)
class Anneal(ProcessStep):
    """Thermal diffusion of impurities and healing of defects."""

    time: float = 0.0
    temperature: float = 0.0


@dataclass(kw_only=True)
class Planarize(ProcessStep):
    """Chip planarization, clipping the structure above some height."""

    height: float = 0


@dataclass(kw_only=True)
class ArbitraryStep(ProcessStep):
    """An arbitrary process step."""

    info: str = ""
