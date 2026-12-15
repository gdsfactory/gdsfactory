"""gdsfactory10's mirror of gdsfactory9's ``technology/variation.py``.

gdsfactory9's variations are pydantic models; gdsfactory10 re-models them as dataclasses
(no pydantic dependency) with the same fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Union

__all__ = [
    "AsymmetricVariation",
    "NormalVariation",
    "UniformVariation",
    "Variation",
]

SigmaBasis = Literal["one_sigma", "three_sigma_norm"]
Scope = Literal["process", "mismatch"]


@dataclass
class _VariationBase:
    """Fields shared by every variation distribution."""

    sigma_basis: SigmaBasis = "one_sigma"
    lower_spec_limit: float | None = None
    upper_spec_limit: float | None = None
    scope: Scope = "process"
    random_var: str | None = None


@dataclass
class NormalVariation(_VariationBase):
    """Gaussian spread around an attached nominal value."""

    sigma: float = 0.0
    percent: bool = False
    truncate_sigma: float | None = None
    distribution: Literal["normal"] = "normal"


@dataclass
class UniformVariation(_VariationBase):
    """Bounded uniform spread around an attached nominal value."""

    half_range: float = 0.0
    distribution: Literal["uniform"] = "uniform"


@dataclass
class AsymmetricVariation(_VariationBase):
    """Two-sided spread with explicit best, nominal, and worst values."""

    best: float = 0.0
    nominal: float = 0.0
    worst: float = 0.0
    distribution: Literal["asymmetric"] = "asymmetric"


Variation = Union[NormalVariation, UniformVariation, AsymmetricVariation]
"""A process variation, discriminated by its `distribution` field."""
