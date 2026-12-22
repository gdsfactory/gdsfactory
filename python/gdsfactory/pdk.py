"""Technology data and build-scoped factory and layer lookups."""

from __future__ import annotations

import functools
import importlib
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeGuard

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors
from gdsfactory._removed import module_getattr, removed

if TYPE_CHECKING:
    import gdsfactory as gf
    import gdsfactory.typings as gt
    from gdsfactory.technology.layer_map import LayerMap


__all__ = [
    "GenericConstants",
    "LayerInfo",
    "Technology",
    "component_settings",
    "cross_section_settings",
    "evanescent_coupler_sample",
    "extract_args_from_docstring",
    "get_technology",
    "get_cell",
    "get_component",
    "get_constant",
    "get_cross_section",
    "get_layer",
    "get_layer_info",
    "get_layer_name",
    "get_layer_stack",
    "get_layer_tuple",
    "get_layer_views",
    "get_material_index",
    "get_routing_strategies",
    "nm",
]

removed("gdsfactory.pdk", "Pdk", "declare TECH = gf.Technology(layers=...) instead")
removed("gdsfactory.pdk", "get_active_pdk", "use gf.get_technology() inside a build")


def __getattr__(name: str) -> object:
    return module_getattr(__name__, name)


_RESOLVE_HELPERS = None
_LIBRARY_CROSS_SECTIONS_FACTORY = None
_CURRENT_TECHNOLOGY = None


def _resolve_helpers():
    global _RESOLVE_HELPERS
    if _RESOLVE_HELPERS is None:
        from gdsfactory._resolve import (
            _rehydrate,
            _resolve_cell_name,
            _resolve_cross_section,
            _resolve_cross_section_name,
            _spec_settings,
        )
        from gdsfactory.cross_section import CrossSection, with_width

        _RESOLVE_HELPERS = (
            _spec_settings,
            _rehydrate,
            _resolve_cross_section,
            _resolve_cross_section_name,
            _resolve_cell_name,
            CrossSection,
            with_width,
        )
    return _RESOLVE_HELPERS


component_settings = ["function", "component", "settings"]
"""gdsfactory's component-name settings keys."""

cross_section_settings = ["cross_section", "settings"]
"""gdsfactory's cross-section-name settings keys."""


def _is_cross_section_spec(value: object) -> TypeGuard[gt.CrossSectionSpec]:
    return isinstance(value, (str, dict, _gdsf.CrossSection)) or callable(value)


def _check_spec_keys(spec: dict, allowed: list[str]) -> None:
    """Reject a spec key gdsfactory9 does not know, as it does ([pdk.py]).

    gdsfactory9 checks a component/cell dict spec's keys against
    `component_settings` and raises for anything else ([gdsfactory/pdk.py]); a
    cross-section dict is *not* checked there, so neither is it here.
    """
    for key in spec:
        if key not in allowed:
            raise ValueError(f"Invalid setting {key!r} not in {allowed}")


def _resolve_factory(name: str) -> Callable[..., gf.Component]:
    """A cell factory by name: the full path, else its leaf.

    gdsfactory9 keeps only the last part of a dotted path ([gdsfactory/pdk.py]);
    gdsfactory10 resolves the full path first — a store cell factory, with no PDK
    activation — and falls back to the leaf, so a
    `gdsfactory.`-namespaced name still resolves.

    """
    helpers = _resolve_helpers()
    resolve_cell_name = helpers[4]

    try:
        qualified = resolve_cell_name(name)
    except ValueError:
        qualified = resolve_cell_name(name.rsplit(".", 1)[-1])
    module_name, _, attr = qualified.rpartition(".")
    if not module_name:
        raise ValueError(f"cell {qualified!r} has no module path")
    module = importlib.import_module(module_name)
    factory = getattr(module, attr, None)
    if factory is None:
        raise ValueError(f"{module_name!r} has no {attr!r}")
    return factory


nm = 1e-3
"""One nanometer, in the micron units gdsfactory10 geometry uses."""


@dataclass
class LayerInfo:
    """A resolved layer: its number, datatype and (optional) name.

    gdsfactory9 returns a ``kf.kdb.LayerInfo``; gdsfactory10 has no klayout, so this is
    the stand-in with the same `layer`/`datatype`/`name` fields.
    """

    layer: int
    datatype: int
    name: str = ""


@dataclass(frozen=True, slots=True)
class GenericConstants:
    """The generic PDK's constants, as gdsfactory9's ``GenericConstants``."""

    fiber_input_to_output_spacing: float = 200.0
    metal_spacing: float = 10.0
    pad_pitch: float = 100.0
    pad_size: tuple[float, float] = (80.0, 80.0)
    wavelength: float = 1.55

    def get(self, name: str) -> float | tuple[float, float]:
        """A constant by name."""
        if not hasattr(self, name):
            raise ValueError(f"constant {name!r} not in {type(self).__name__}")
        return getattr(self, name)


def evanescent_coupler_sample() -> None:
    """Evanescent coupler example.

    Args:
      coupler_length: length of coupling (min: 0.0, max: 200.0, um).
    """


@mirrors("gdsfactory.pdk.extract_args_from_docstring")
def extract_args_from_docstring(docstring: str) -> dict[str, object]:
    """Settings from a uPDK-style function docstring, as gdsfactory9's.

    Args:
        docstring: The function from which to extract YAML in the docstring.

    Returns:
        settings (dict): The extracted YAML data as a dictionary.

    Example:
        ```gdsf
        from gdsfactory.pdk import evanescent_coupler_sample, extract_args_from_docstring

        extract_args_from_docstring(evanescent_coupler_sample.__doc__)
        ```
    """
    args_dict = {}
    for line in docstring.split("\n"):
        line = line.strip()
        if not line or line.startswith("Args:") or ":" not in line:
            continue
        name, description = line.split(":", 1)
        name = name.strip()
        description_parts = description.split("(")
        doc = description_parts[0].strip()
        try:
            min_max_unit = description_parts[1].strip(")").split(",")
            min_val = float(min_max_unit[0].split(":")[1].strip())
            max_val = float(min_max_unit[1].split(":")[1].strip())
            unit = min_max_unit[2].strip()
        except IndexError:
            min_val = max_val = 0
            unit = None
        args_dict[name] = {
            "doc": doc,
            "min": min_val,
            "max": max_val,
            "type": "float",
            "unit": unit,
            "value": (min_val + max_val) / 2,
        }
    return args_dict


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(map(_freeze, value))
    if callable(value) and not isinstance(value, _gdsf.Material):
        raise TypeError(
            "name a factory in technology policy instead of storing a callable"
        )
    if isinstance(
        value, (str, int, float, bool, type(None), GenericConstants, _gdsf.Material)
    ):
        return value
    raise TypeError(f"unsupported technology data: {type(value).__name__}")


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class Technology:
    """Immutable process data. Declare a library's value as module-level TECH.

    The display name is optional. Ownership follows the declaration, never
    the name. The grid is expressed in micrometres per database unit.
    """

    layers: _gdsf.LayerMap | type[LayerMap]
    name: str = ""
    dbu: float = 0.001
    layer_stack: gf.technology.LayerStack | None = None
    layer_views: gf.technology.LayerViews | None = None
    material_library: gf.technology.MaterialLibrary | None = None
    constants: GenericConstants | Mapping[str, float | tuple[float, float]] | None = (
        None
    )
    materials: Mapping[str, _gdsf.Material] = field(default_factory=dict)
    routing_strategies: Mapping[str, str] = field(default_factory=dict)
    port_cross_sections: Mapping[tuple[int, int], str] = field(default_factory=dict)
    layer_transitions: Mapping[
        gt.LayerSpec | tuple[gt.LayerValue | gt.Layer, gt.LayerValue | gt.Layer], str
    ] = field(default_factory=dict)
    connectivity: Sequence[tuple[str, str, str]] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.layers, _gdsf.LayerMap):
            raise TypeError("layers must be a LayerMap")
        if (
            isinstance(self.dbu, bool)
            or not isinstance(self.dbu, (float, int))
            or not math.isfinite(self.dbu)
            or self.dbu <= 0
        ):
            raise ValueError("dbu must be a finite positive number")
        if not isinstance(self.name, str):
            raise TypeError("technology name must be a string")
        if not isinstance(self.materials, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, _gdsf.Material)
            for k, v in self.materials.items()
        ):
            raise TypeError("materials must map names to Material data")
        from gdsfactory.technology.materials import MaterialLibrary

        for attr, cls in (
            ("layer_stack", _gdsf.LayerStack),
            ("layer_views", _gdsf.LayerViews),
            ("material_library", MaterialLibrary),
        ):
            value = getattr(self, attr)
            if value is not None and not isinstance(value, cls):
                raise TypeError(f"{attr} must be a {cls.__name__}")
            object.__setattr__(self, attr, value)
        for attr in (
            "constants",
            "materials",
            "connectivity",
            "layer_transitions",
            "port_cross_sections",
            "routing_strategies",
        ):
            object.__setattr__(self, attr, _freeze(getattr(self, attr)))

    def __getattribute__(self, name: str) -> object:
        value = object.__getattribute__(self, name)
        # The native editors expose live mappings. Neither the constructor's
        # input nor any returned editor may mutate this declaration's snapshot.
        if name in ("layer_stack", "layer_views", "material_library"):
            return deepcopy(value)
        return value

    def copy(self, **changes: object) -> Technology:
        """Derive an independent technology; unchanged fields are retained."""
        return replace(self, **changes)

    def _layer_map(self) -> _gdsf.LayerMap:
        # A LayerMap subclass declaration evaluates to a native map.
        if not isinstance(self.layers, _gdsf.LayerMap):
            raise TypeError("expected a layer map")
        return self.layers

    def get_layer(self, layer: gt.LayerSpec | int) -> tuple[int, int]:
        """A layer spec as a `(layer, datatype)` pair."""
        return self._layer_map().get_layer(layer)

    def get_layer_tuple(self, layer: gt.LayerSpec | int) -> tuple[int, int]:
        """A layer spec as a `(layer, datatype)` pair."""
        return self._layer_map().get_layer_tuple(layer)

    def get_layer_name(self, layer: gt.LayerSpec | int) -> str:
        """The name bound to a layer spec."""
        return self._layer_map().get_layer_name(layer)

    def get_layer_info(self, layer: gt.LayerSpec | int) -> LayerInfo:
        """A layer spec as a `LayerInfo`."""
        number, datatype = self._layer_map().get_layer(layer)
        return LayerInfo(number, datatype, self._layer_map().get_layer_name(layer))

    def get_constant(
        self, constant_name: str | float | tuple[float, float]
    ) -> float | tuple[float, float] | None:
        """A constant by name, from this PDK's constants."""
        if not isinstance(constant_name, str):
            return constant_name
        if self.constants is None:
            raise ValueError(f"PDK {self.name!r} has no constants")
        if hasattr(self.constants, "get"):
            return self.constants.get(constant_name)
        return getattr(self.constants, constant_name)

    def get_material_index(
        self, material: str, *args: object, **kwargs: object
    ) -> gt.MaterialSpec:
        """A material's refractive index, when the PDK has index data."""
        index = self.materials
        if not index:
            raise NotImplementedError(
                f"PDK {self.name!r} does not implement 'get_material_index'"
            )
        return index[material]


def get_technology() -> Technology:
    """Process selected for this build, or the caller's resolved technology."""
    global _CURRENT_TECHNOLOGY
    if _CURRENT_TECHNOLOGY is None:
        from gdsfactory._context import current_technology

        _CURRENT_TECHNOLOGY = current_technology
    return _CURRENT_TECHNOLOGY()


def cross_section_factory(
    name: str, *, prefix: str | None = None
) -> gf.cross_section.CrossSectionFactory | None:
    """Resolve a factory from the build scope, independent of process data."""
    resolve_cross_section_name = _resolve_helpers()[3]

    qualified = resolve_cross_section_name(name, prefix)
    live = _gdsf.factory(qualified, "xsection")
    if live is not None:
        return live
    module, _, leaf = qualified.rpartition(".")
    if module:
        try:
            importlib.import_module(module)
        except ImportError:
            pass
        owner = sys.modules.get(module)
        factory = getattr(owner, leaf, None) if owner is not None else None
        if factory is not None:
            return factory
    return _library_cross_sections().get(name)


def get_cross_section(
    cross_section: gt.CrossSectionSpec | Mapping[str, object],
    **kwargs: object,
) -> gf.CrossSection:
    """A cross-section spec as a `CrossSection`, as gdsfactory9's.

    A name resolves in the build's factory scope and then in the generic
    library. A dict is gdsfactory9's `CrossSectionSpec`:
    the name under `cross_section` and its own settings nested under
    `settings`, or gdsfactory10's own serialized reference
    `{kind: cross_section, definition, params}` that a cell setting or a
    port records. `function` is **not** an alias here - gdsfactory9 requires
    `cross_section` - and `kwargs` override the spec's settings. A profile
    replaces its `width` and nothing else.

    """
    (
        _spec_settings,
        _rehydrate,
        _resolve_cross_section,
        _,
        _,
        CrossSection,
        with_width,
    ) = _resolve_helpers()

    if isinstance(cross_section, Mapping):
        cross_section = dict(cross_section)
        if cross_section.get("kind") == "literal":
            return get_cross_section(_rehydrate(cross_section), **kwargs)
        if "cross_section" not in cross_section:
            if "definition" in cross_section:
                reference = dict(cross_section)
                # A recorded reference's parameters are boundary-form too: a
                # profile that carries another profile nests a kind-tagged
                # reference, which `_param` wrote and only `_rehydrate`
                # inverts.
                params = {
                    name: _rehydrate(value)
                    for name, value in _spec_settings(reference, "params").items()
                }
                params.update(kwargs)
                reference["params"] = params
                return _resolve_cross_section(reference)
            raise ValueError("cross_section name is required")
        settings = _spec_settings(cross_section)
        settings.update(kwargs)
        spec = cross_section["cross_section"]
        if not _is_cross_section_spec(spec):
            raise ValueError("invalid cross-section spec")
        return get_cross_section(spec, **settings)
    if isinstance(cross_section, str):
        registered = cross_section_factory(cross_section)
        if registered is None:
            raise ValueError(f"cross-section {cross_section!r} not found")
        profile = registered(**kwargs)
        if isinstance(profile, CrossSection):
            return profile
        return get_cross_section(profile)
    if callable(cross_section):
        profile = cross_section(**kwargs)
        if isinstance(profile, CrossSection):
            return profile
        return get_cross_section(profile)
    if isinstance(cross_section, CrossSection):
        if not kwargs:
            return cross_section
        factory = (
            cross_section_factory(cross_section.name)
            if cross_section.reference is not None
            else None
        )
        if factory is not None and factory() == cross_section:
            return get_cross_section(factory(**kwargs))
        if set(kwargs) != {"width"}:
            raise ValueError(
                "Only width can be replaced on a profile; use a factory for other settings."
            )
        return with_width(cross_section, kwargs["width"])
    raise ValueError(
        f"get_cross_section expects a CrossSectionSpec, got {type(cross_section)}"
    )


def get_cell(
    cell: gt.ComponentSpecOrComponent | Mapping[str, object], **kwargs: object
) -> gt.ComponentFactory:
    """Resolve a cell spec to its factory, as gdsfactory9's.

    A dict spec reads only `function` for the name — a `component` key
    resolves to nothing, as gdsfactory9's does ([gdsfactory/pdk.py]) — with
    its own settings nested under `settings`. They are bound onto the factory
    that comes back, and `kwargs` override them.
    """
    if callable(cell) and not isinstance(cell, (str, Mapping, _gdsf.Component)):
        return cell
    if isinstance(cell, Mapping):
        spec_settings = _resolve_helpers()[0]
        cell = dict(cell)
        _check_spec_keys(cell, component_settings)
        name = cell.get("function")
        if name is None:
            raise ValueError(f"neither 'function' nor 'component' in {cell!r}")
        settings = spec_settings(cell)
        settings.update(kwargs)
    else:
        name = cell
        settings = kwargs
    if not isinstance(name, str):
        raise ValueError("cell name must be a string")
    factory = _resolve_factory(name)
    return functools.partial(factory, **settings) if settings else factory


def _library_cross_sections() -> dict[str, gf.cross_section.CrossSectionFactory]:
    """gdsfactory10's generic profile factories, as gdsfactory9's `cross_sections` dict."""
    global _LIBRARY_CROSS_SECTIONS_FACTORY
    if _LIBRARY_CROSS_SECTIONS_FACTORY is None:
        from gdsfactory.cross_section.utils import (
            _library_cross_sections as library,
        )

        _LIBRARY_CROSS_SECTIONS_FACTORY = library
    return _LIBRARY_CROSS_SECTIONS_FACTORY()


def get_layer(layer: gt.LayerSpec | int) -> tuple[int, int]:
    """A layer spec as the current build's context resolves it."""
    return get_technology().get_layer(layer)


def get_layer_name(layer: gt.LayerSpec | int) -> str:
    """The name bound to a layer spec, as gdsfactory9's."""
    return get_technology().get_layer_name(layer)


def get_layer_tuple(layer: gt.LayerSpec | int) -> tuple[int, int]:
    """A layer spec as a `(layer, datatype)` pair, as gdsfactory9's."""
    return get_technology().get_layer_tuple(layer)


def get_layer_info(layer: gt.LayerSpec | int) -> LayerInfo:
    """A layer spec as a `LayerInfo`, as gdsfactory9's."""
    return get_technology().get_layer_info(layer)


def get_layer_views() -> gf.technology.LayerViews:
    """The current context's layer views."""
    views = get_technology().layer_views
    if views is None:
        raise ValueError("technology has no layer views")
    return views


def get_layer_stack() -> gf.technology.LayerStack:
    """The current context's layer stack."""
    stack = get_technology().layer_stack
    if stack is None:
        raise ValueError("technology has no layer stack")
    return stack


def get_constant(
    constant_name: str | float | tuple[float, float],
) -> float | tuple[float, float] | None:
    """A PDK constant by name, or the value itself, as gdsfactory9's."""
    return get_technology().get_constant(constant_name)


def get_material_index(
    material: str, *args: object, **kwargs: object
) -> gt.MaterialSpec:
    """A material's index through the current build's context."""
    return get_technology().get_material_index(material, *args, **kwargs)


def get_routing_strategies() -> gt.RoutingStrategies:
    """The current context's routing strategies, as gdsfactory9's."""
    import importlib

    strategies: gt.RoutingStrategies = {}
    for key, name in get_technology().routing_strategies.items():
        module, _, leaf = name.rpartition(".")
        strategy = getattr(
            importlib.import_module(module or "gdsfactory.routing"), leaf
        )
        if not callable(strategy):
            raise TypeError(f"routing strategy {name!r} is not callable")
        strategies[key] = strategy
    return strategies


# `gdsfactory.pdk.get_component` is `gdsfactory.get_component`, one object as
# in gdsfactory. `_resolve` imports this module lazily (inside its functions),
# so importing it at the end of this module closes without a cycle.
from gdsfactory._resolve import get_component
