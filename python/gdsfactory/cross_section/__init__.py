"""gdsfactory10's mirror of gdsfactory9's ``cross_section/__init__.py``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import (
        AsymmetricCrossSection,
        ComponentAlongPath,
        CrossSection,
        CrossSectionFactory,
        CrossSectionSpec,
        Section,
        Sections,
        SectionSpec,
        SymmetricCrossSection,
        Transition,
        TransitionAsymmetric,
        cladding_layers_optical,
        cladding_offsets_optical,
        cladding_simplify_optical,
        deprecated,
        deprecated_pins,
        deprecated_routing,
        nm,
        port_names_electrical,
        port_types_electrical,
    )
    from .heater import (
        rib_heater_doped,
        rib_heater_doped_via_stack,
        strip_heater_doped,
        strip_heater_metal,
        strip_heater_metal_undercut,
    )
    from .pn_junction import (
        l_wg_doped_with_trenches,
        pin,
        pn,
        pn_ge_detector_si_contacts,
        pn_with_trenches,
        pn_with_trenches_asymmetric,
    )
    from .presets import (
        gs,
        gsg,
        heater_metal,
        l_with_trenches,
        metal1,
        metal2,
        metal3,
        metal_routing,
        nitride,
        npp,
        radius_nitride,
        radius_rib,
        rib,
        rib2,
        rib_bbox,
        rib_with_trenches,
        slot,
        strip,
        strip_nitride_tip,
        strip_no_ports,
        strip_rib_tip,
    )
    from .utils import (
        CrossSectionCallable,
        P,
        cross_section,
        cross_sections,
        get_cross_sections,
        is_cross_section,
        section_cross_section,
        validate_radius,
        with_width,
        xsection,
    )

_MODULES = ("base", "heater", "pn_junction", "presets", "utils")

#: Every public name, and the module that defines or re-exports it.
_EXPORTS = {
    # base
    "AsymmetricCrossSection": "base",
    "ComponentAlongPath": "base",
    "CrossSection": "base",
    "CrossSectionFactory": "base",
    "CrossSectionSpec": "base",
    "Section": "base",
    "Sections": "base",
    "SectionSpec": "base",
    "SymmetricCrossSection": "base",
    "Transition": "base",
    "TransitionAsymmetric": "base",
    "cladding_layers_optical": "base",
    "cladding_offsets_optical": "base",
    "cladding_simplify_optical": "base",
    "deprecated": "base",
    "deprecated_pins": "base",
    "deprecated_routing": "base",
    "nm": "base",
    "port_names_electrical": "base",
    "port_types_electrical": "base",
    # heater
    "rib_heater_doped": "heater",
    "rib_heater_doped_via_stack": "heater",
    "strip_heater_doped": "heater",
    "strip_heater_metal": "heater",
    "strip_heater_metal_undercut": "heater",
    # pn_junction
    "l_wg_doped_with_trenches": "pn_junction",
    "pin": "pn_junction",
    "pn": "pn_junction",
    "pn_ge_detector_si_contacts": "pn_junction",
    "pn_with_trenches": "pn_junction",
    "pn_with_trenches_asymmetric": "pn_junction",
    # presets
    "gs": "presets",
    "gsg": "presets",
    "heater_metal": "presets",
    "l_with_trenches": "presets",
    "metal1": "presets",
    "metal2": "presets",
    "metal3": "presets",
    "metal_routing": "presets",
    "nitride": "presets",
    "npp": "presets",
    "radius_nitride": "presets",
    "radius_rib": "presets",
    "rib": "presets",
    "rib2": "presets",
    "rib_bbox": "presets",
    "rib_with_trenches": "presets",
    "slot": "presets",
    "strip": "presets",
    "strip_nitride_tip": "presets",
    "strip_no_ports": "presets",
    "strip_rib_tip": "presets",
    # utils
    "CrossSectionCallable": "utils",
    "P": "utils",
    "cross_section": "utils",
    "cross_sections": "utils",
    "get_cross_sections": "utils",
    "is_cross_section": "utils",
    "section_cross_section": "utils",
    "validate_radius": "utils",
    "with_width": "utils",
    "xsection": "utils",
}

__all__ = [
    "AsymmetricCrossSection",
    "ComponentAlongPath",
    "CrossSection",
    "CrossSectionCallable",
    "CrossSectionFactory",
    "CrossSectionSpec",
    "P",
    "Section",
    "SectionSpec",
    "Sections",
    "SymmetricCrossSection",
    "Transition",
    "TransitionAsymmetric",
    "cladding_layers_optical",
    "cladding_offsets_optical",
    "cladding_simplify_optical",
    "cross_section",
    "cross_sections",
    "deprecated",
    "deprecated_pins",
    "deprecated_routing",
    "get_cross_sections",
    "gs",
    "gsg",
    "heater_metal",
    "is_cross_section",
    "l_wg_doped_with_trenches",
    "l_with_trenches",
    "metal1",
    "metal2",
    "metal3",
    "metal_routing",
    "nitride",
    "nm",
    "npp",
    "pin",
    "pn",
    "pn_ge_detector_si_contacts",
    "pn_with_trenches",
    "pn_with_trenches_asymmetric",
    "port_names_electrical",
    "port_types_electrical",
    "radius_nitride",
    "radius_rib",
    "rib",
    "rib2",
    "rib_bbox",
    "rib_heater_doped",
    "rib_heater_doped_via_stack",
    "rib_with_trenches",
    "section_cross_section",
    "slot",
    "strip",
    "strip_heater_doped",
    "strip_heater_metal",
    "strip_heater_metal_undercut",
    "strip_nitride_tip",
    "strip_no_ports",
    "strip_rib_tip",
    "validate_radius",
    "with_width",
    "xsection",
]


def __getattr__(name: str) -> object:
    """Import the submodule that declares `name`, as an eager import would have."""
    import importlib

    if name in _MODULES:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES))
