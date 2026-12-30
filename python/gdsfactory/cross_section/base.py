"""gdsfactory10's mirror of gdsfactory9's ``cross_section/base.py``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from gdsfactory._gdsf import CrossSection, LayerValue
from gdsfactory.kf import AsymmetricCrossSection, SymmetricCrossSection

if TYPE_CHECKING:
    import numpy as np

    import gdsfactory.typings as gt


__all__ = [
    "AsymmetricCrossSection",
    "ComponentAlongPath",
    "CrossSection",
    "CrossSectionFactory",
    "CrossSectionSpec",
    "Section",
    "SectionSpec",
    "Sections",
    "SymmetricCrossSection",
    "Transition",
    "TransitionAsymmetric",
    "cladding_layers_optical",
    "cladding_offsets_optical",
    "cladding_simplify_optical",
    "deprecated",
    "deprecated_pins",
    "deprecated_routing",
    "nm",
    "port_names_electrical",
    "port_types_electrical",
]

# A gdsfactory10 cross-section band is `((layer, datatype), min, max)` in micrometers;
# gdsfactory's `SectionSpec` admits a kfactory `DCrossSectionLayer` or a
# `(LayerSpec, min, max)` tuple, where the layer is a PDK name.
# A band accepts a layer spec on input and stores a resolved pair.
SectionSpec = tuple[tuple[int, int] | str | int | LayerValue, float, float]
CrossSectionFactory = Callable[..., CrossSection]
CrossSectionSpec = CrossSection | str | dict[str, object] | CrossSectionFactory


@dataclass(frozen=True)
class Section:
    """gdsfactory9's ``Section``, kept as a compatibility carrier.

    gdsfactory10's profile is a fixed stack of ``((layer, datatype), min, max)`` bands;
    a `Section` is reduced to one band by
    :func:`gdsfactory.cross_section.utils._reduce_sections`. ``simplify``
    stays on the profile when `cross_section()` builds it; the other
    extrusion-only fields (``port_names``/``port_types``, ``insets``)
    relocate to `extrude()` there, and the rest
    (``hidden``, ``width_function``/``offset_function``, ``skip_transition``)
    have no gdsfactory10 home and warn.

    """

    width: float = 0.0
    offset: float = 0.0
    insets: tuple[float, float] | None = None
    layer: gt.LayerSpec = "WG"
    port_names: tuple[str | None, str | None] = (None, None)
    port_types: tuple[str, str] | None = None
    name: str | None = None
    hidden: bool = False
    simplify: float | None = None
    skip_transition: bool = False
    width_function: Callable[[float], float] | None = None
    offset_function: Callable[[float], float] | None = None


Sections = Sequence[Section | SectionSpec]


@dataclass(frozen=True)
class ComponentAlongPath:
    """gdsfactory9's ``ComponentAlongPath``, kept for compatibility.

    gdsfactory10 places a component along a route through its **materializer**, so a
    profile ignores this and warns; see
    :func:`gdsfactory.cross_section.utils._warn_ignored`.

    """

    component: gt.ComponentSpecOrComponent
    spacing: float
    padding: float = 0.0
    offset: float = 0.0


@dataclass
class Transition:
    """Waveguide information to extrude a path between two cross-sections."""

    cross_section1: gt.CrossSectionSpec | None = None
    cross_section2: gt.CrossSectionSpec | None = None
    width_type: str | Callable[[np.ndarray, float, float], np.ndarray] = "sine"
    offset_type: str | Callable[[np.ndarray, float, float], np.ndarray] = "sine"
    unpaired: Literal["drop", "tip", "error"] | None = None
    tip_width: float | Mapping[str, float] | Mapping[gt.LayerSpec, float] | None = None


@dataclass
class TransitionAsymmetric:
    """A transition with independent lower/upper edge width and offset types."""

    cross_section1: gt.CrossSectionSpec | None = None
    cross_section2: gt.CrossSectionSpec | None = None
    width_type1: str | Callable[[np.ndarray, float, float], np.ndarray] = "sine"
    width_type2: str | Callable[[np.ndarray, float, float], np.ndarray] = "sine"
    offset_type1: str | Callable[[np.ndarray, float, float], np.ndarray] = "sine"
    offset_type2: str | Callable[[np.ndarray, float, float], np.ndarray] = "sine"
    unpaired: Literal["drop", "tip", "error"] | None = None
    tip_width: float | Mapping[str, float] | Mapping[gt.LayerSpec, float] | None = None


# gdsfactory's extrusion-time cladding defaults: none at the cross-section
# level (they are set per profile).
cladding_layers_optical = None
cladding_offsets_optical = None
cladding_simplify_optical = None

# gdsfactory 9's port defaults for electrical profiles.
port_names_electrical = ("e1", "e2")
port_types_electrical = ("electrical", "electrical")

# gdsfactory 9's retired cross-section settings, by the part that dropped them.
deprecated_pins = {
    "add_pins_function_name",
    "add_pins_function_module",
}
deprecated_routing = {
    "min_length",
    "width_wide",
    "auto_widen",
    "auto_widen_minimum_length",
    "start_straight_length",
    "taper_length",
    "end_straight_length",
    "gap",
}
deprecated = {"info", *deprecated_pins, *deprecated_routing}

# One nanometer, in the micron units gdsfactory10 geometry uses.
nm = 1e-3
