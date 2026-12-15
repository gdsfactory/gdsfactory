"""gdsfactory10's mirror of gdsfactory9's ``pdk.py``.

gdsfactory9's PDK is a process-wide singleton with an ``activate()`` and a
registry of cells, cross-sections, layers and port types. gdsfactory10 has **no active
PDK**: a build resolves names in its own project's context, so the module-level
``get_*`` helpers below ask the context and never a global. A ``Pdk`` is a value
a *project* holds - and ``get_active_pdk`` survives only as the context's legacy
view.
``Pdk.activate`` is kept for gdsfactory9 compatibility but only warns that it does
nothing.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from gdsfactory._migration import mirrors

__all__ = [
    "GenericConstants",
    "LayerInfo",
    "Pdk",
    "component_settings",
    "cross_section_settings",
    "evanescent_coupler_sample",
    "extract_args_from_docstring",
    "get_active_pdk",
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

component_settings = ["function", "component", "settings"]
"""gdsfactory's component-name settings keys."""

cross_section_settings = ["cross_section", "settings"]
"""gdsfactory's cross-section-name settings keys."""


def _check_spec_keys(spec: dict, allowed: list[str]) -> None:
    """Reject a spec key gdsfactory9 does not know, as it does ([pdk.py]).

    gdsfactory9 checks a component/cell dict spec's keys against
    `component_settings` and raises for anything else ([gdsfactory/pdk.py]); a
    cross-section dict is *not* checked there, so neither is it here.
    """
    for key in spec:
        if key not in allowed:
            raise ValueError(f"Invalid setting {key!r} not in {allowed}")


def _resolve_factory(name: str) -> Callable[..., Any]:
    """A cell factory by name: the full path, else its leaf.

    gdsfactory9 keeps only the last part of a dotted path ([gdsfactory/pdk.py]);
    gdsfactory10 resolves the full path first — a store cell factory, with no PDK
    activation — and falls back to the leaf, so a
    `gdsfactory.`-namespaced name still resolves.

    """
    import importlib

    from gdsfactory._resolve import _resolve_cell_name

    try:
        qualified = _resolve_cell_name(name)
    except ValueError:
        qualified = _resolve_cell_name(name.rsplit(".", 1)[-1])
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


@dataclass
class GenericConstants:
    """The generic PDK's constants, as gdsfactory9's ``GenericConstants``."""

    fiber_input_to_output_spacing: float = 200.0
    metal_spacing: float = 10.0
    pad_pitch: float = 100.0
    pad_size: tuple[float, float] = (80.0, 80.0)
    wavelength: float = 1.55

    def get(self, name: str) -> Any:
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
def extract_args_from_docstring(docstring: str) -> dict[str, Any]:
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


class _Declarations(Mapping):
    """The store's declarations of one kind under one prefix.

    A PDK's `cells` and `cross_sections` are **views, not dicts**: every access
    asks the store, so a declaration made, replaced or forgotten since the PDK was
    built is visible at once. There is no snapshot to refresh and no hook to fire,
    which is the point - the view cannot disagree with a scanned cell list,
    `get_cell`, or a `.pic.yml` reference, because they read one place.

    A key is a **qualified** name or a leaf. A leaf is looked up among the
    prefix's declarations and must be unambiguous: gdsfactory9's code writes leaves
    (`cells["straight"]`), a store name is qualified.

    """

    def __init__(self, prefix: str = "", kind: str = "cell") -> None:
        self.prefix = prefix
        self.kind = kind

    def _names(self) -> list[str]:
        """The store's declarations of this kind, under this prefix, now."""
        from gdsfactory._session import _store

        prefix = self.prefix
        return sorted(
            name
            for name, kind in _store().definitions()
            if kind == self.kind
            and (not prefix or name == prefix or name.startswith(prefix + "."))
        )

    def _factory(self, qualified: str) -> Any:
        """The declared factory for a qualified name, importing it if it is not
        loaded yet: one module, not the package."""
        import importlib
        import sys

        module, _, leaf = qualified.rpartition(".")
        if module:
            importlib.import_module(module)
        owner = sys.modules.get(module)
        factory = getattr(owner, leaf, None) if owner is not None else None
        if factory is None:  # declared by something that is not a module attribute
            from gdsfactory import get_cell

            factory = get_cell(qualified)
        return factory

    def __getitem__(self, key: str) -> Any:
        names = self._names()
        if key in names:
            return self._factory(key)
        matches = [name for name in names if name.rpartition(".")[2] == key]
        if len(matches) == 1:
            return self._factory(matches[0])
        if matches:
            raise ValueError(f"{key!r} is ambiguous: {', '.join(matches)}")
        raise KeyError(key)

    def __iter__(self) -> Any:
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __contains__(self, key: object) -> bool:
        try:
            return key in self._names() or bool(
                [name for name in self._names() if name.rpartition(".")[2] == key]
            )
        except Exception:  # a store that cannot answer, not a member
            return False

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.prefix!r}, {self.kind!r}, {len(self)} names)"
        )


@dataclass
class Pdk:
    """A process design kit: layers, cross-sections, a layer stack and settings.

    gdsfactory10's re-model of gdsfactory9's ``Pdk``: `activate` is a warning no-op (the
    project owns the PDK) and there is no kfactory layout, so layers are a
    `LayerMap`.
    """

    name: str = "generic"
    version: str = ""
    #: What the views are bound to: the package a PDK's
    #: declarations live under, e.g. `cspdk.si220`. `None` is no filter at all — the
    #: whole store, which is the open project — so a port states its own rather
    #: than a name being guessed at.
    prefix: str | None = None
    layers: Any = None
    #: The declared cross-section factories, and the declared cell factories, as
    #: views over the store: `Pdk.cross_sections` and
    #: `Pdk.cells` are the prefix's declarations, read when they are asked for.
    cross_sections: Any = None
    cells: Any = None
    layer_stack: Any = None
    layer_views: Any = None
    constants: Any = None
    materials_index: Any = None
    routing_strategies: dict[str, Any] = field(default_factory=dict)
    port_cross_sections: dict[tuple[int, int], Any] = field(default_factory=dict)
    layer_transitions: dict[Any, Any] = field(default_factory=dict)
    connectivity: Sequence[Any] = ()
    #: The database unit the PDK declares, as gdsfactory9's ``Pdk.dbu``. gdsfactory10's
    #: grid is the project's `[tool.gdsfactory.units] dbu`;
    #: this is a compatibility read, and `activate` reports a mismatch rather
    #: than applying it.
    dbu: float = 0.001

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "dbu" and "dbu" in self.__dict__ and value != self.__dict__["dbu"]:
            from gdsfactory._removed import MigrationError

            raise MigrationError(
                "gdsfactory.Pdk.dbu is read-only in gdsfactory10; declare the grid as "
                "[tool.gdsfactory.units] dbu in pyproject.toml"
            )
        super().__setattr__(name, value)

    def __post_init__(self) -> None:
        if self.layers is None:
            from gdsfactory.technology.layer_map import LayerMap

            self.layers = LayerMap(self.name)
        # A PDK is bound to a **prefix**: its views are that
        # prefix's declarations, and no prefix is no filter, so the generic PDK
        # sees whatever the open project declared - the project owns the PDK and
        # the store is the project.
        prefix = self.prefix or ""
        if self.cross_sections is None:
            self.cross_sections = _Declarations(prefix, "xsection")
        if self.cells is None:
            self.cells = _Declarations(prefix, "cell")

    @mirrors("gdsfactory.pdk.Pdk.activate")
    def activate(self, force: bool = False) -> None:
        """Warn that gdsfactory10 has no PDK activation (gdsfactory9's ``Pdk.activate``).

        The current build's context resolves names: the project's
        declared cross-sections first, then gdsfactory10's generic library, and a profile
        or a dict spec is used as given. Kept only so gdsfactory9 code that calls
        it keeps running; `force` is ignored.

        Args:
            force: Force.

        Returns:
            None.

        Example:
            ```gdsf
            import warnings
            import gdsfactory as gf

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gf.get_active_pdk().activate()
            ```
        """
        from gdsfactory import _gdsf

        if self.dbu != _gdsf.dbu():
            warnings.warn(
                f"Pdk.dbu={self.dbu} does not match the project's grid "
                f"({_gdsf.dbu()}); gdsfactory10 converts on [tool.gdsfactory.units] dbu "
                "in pyproject.toml, so declare the grid there",
                stacklevel=2,
            )
        warnings.warn(
            f"Pdk.activate({force!r}) does nothing in gdsfactory10: a build resolves in "
            "its project's context and nothing resolves through a PDK "
            "",
            stacklevel=2,
        )

    def get_layer(self, layer: Any) -> Any:
        """A layer spec as a `(layer, datatype)` pair."""
        return self.layers.get_layer(layer)

    def get_layer_tuple(self, layer: Any) -> tuple[int, int]:
        """A layer spec as a `(layer, datatype)` pair."""
        return self.layers.get_layer_tuple(layer)

    def get_layer_name(self, layer: Any) -> str:
        """The name bound to a layer spec."""
        return self.layers.get_layer_name(layer)

    def get_layer_info(self, layer: Any) -> LayerInfo:
        """A layer spec as a `LayerInfo`."""
        number, datatype = self.layers.get_layer(layer)
        return LayerInfo(number, datatype, self.layers.get_layer_name(layer))

    def cross_section_factory(self, name: str) -> Any:
        """The factory a cross-section **name** resolves to.

        This PDK's own factories first - the prefix's declared ones, a view over
        the store, or the generic PDK's dict - then gdsfactory10's generic
        library, so a name the PDK does not declare still resolves. A **dotted**
        name is a module attribute: its module is imported and the attribute
        taken, exactly as [`_resolve_factory`] does for a cell. The declaration
        view holds only what has been imported already, and a materializer's
        default config is built at import - before the project's cross-sections
        have necessarily loaded - so importing the module here is what keeps a
        bare or qualified name from falling through to the generic library.
        Kept off the `cross_sections` field so the field stays what the store
        says it is.

        """
        from gdsfactory._resolve import _resolve_cross_section_name

        qualified = _resolve_cross_section_name(name)
        module, _, leaf = qualified.rpartition(".")
        if module:
            import importlib
            import sys

            try:
                importlib.import_module(module)
            except ImportError:
                pass
            owner = sys.modules.get(module)
            factory = getattr(owner, leaf, None) if owner is not None else None
            if factory is not None:
                return factory
        found = None if self.cross_sections is None else self.cross_sections.get(name)
        if found is None:
            found = _library_cross_sections().get(name)
        return found

    def get_cross_section(self, cross_section: Any, **kwargs: Any) -> Any:
        """A cross-section spec as a `CrossSection`, as gdsfactory9's.

        A name resolves in this PDK's pool: the prefix's
        declared cross-sections, then gdsfactory10's generic library - `self.cross_sections`
        is that pool, not a bare dict. A dict is gdsfactory9's `CrossSectionSpec`:
        the name under `cross_section` and its own settings nested under
        `settings`, or gdsfactory10's own serialized reference
        `{kind: cross_section, definition, params}` that a cell setting or a
        port records. `function` is **not** an alias here - gdsfactory9 requires
        `cross_section` - and `kwargs` override the spec's settings. A profile
        replaces its `width` and nothing else.

        """
        from gdsfactory.cross_section import CrossSection, with_width

        if isinstance(cross_section, dict):
            if "cross_section" not in cross_section:
                if "definition" in cross_section:
                    from gdsfactory._resolve import _rehydrate, _resolve_cross_section

                    reference = dict(cross_section)
                    # A recorded reference's parameters are boundary-form too: a
                    # profile that carries another profile nests a kind-tagged
                    # reference, which `_param` wrote and only `_rehydrate`
                    # inverts.
                    params = {
                        name: _rehydrate(value)
                        for name, value in (reference.get("params") or {}).items()
                    }
                    params.update(kwargs)
                    reference["params"] = params
                    return _resolve_cross_section(reference)
                raise ValueError("cross_section name is required")
            settings = dict(cross_section.get("settings") or {})
            settings.update(kwargs)
            return self.get_cross_section(cross_section["cross_section"], **settings)
        if isinstance(cross_section, str):
            registered = self.cross_section_factory(cross_section)
            if registered is None:
                raise ValueError(
                    f"cross-section {cross_section!r} not in PDK {self.name!r}"
                )
            return self.get_cross_section(registered(**kwargs))
        if callable(cross_section):
            return self.get_cross_section(cross_section(**kwargs))
        if isinstance(cross_section, CrossSection):
            if not kwargs:
                return cross_section
            factory = self.cross_sections.get(cross_section.name)
            if factory is not None and factory() == cross_section:
                return self.get_cross_section(factory(**kwargs))
            if set(kwargs) != {"width"}:
                raise ValueError(
                    "Only width can be replaced on a profile; use a factory for other settings."
                )
            return with_width(cross_section, kwargs["width"])
        raise ValueError(
            f"get_cross_section expects a CrossSectionSpec, got {type(cross_section)}"
        )

    def get_layer_stack(self) -> Any:
        """The PDK's layer stack."""
        return self.layer_stack

    def get_layer_views(self) -> Any:
        """The PDK's layer views."""
        return self.layer_views

    def get_constant(self, constant_name: Any) -> Any:
        """A constant by name, from this PDK's constants."""
        if not isinstance(constant_name, str):
            return constant_name
        if self.constants is None:
            raise ValueError(f"PDK {self.name!r} has no constants")
        if hasattr(self.constants, "get"):
            return self.constants.get(constant_name)
        return getattr(self.constants, constant_name)

    def get_component(
        self, component: Any, *args: Any, settings: dict | None = None, **kwargs: Any
    ) -> Any:
        """Resolve a component spec and build it, as gdsfactory9's.

        The one `get_component` (`gdsfactory.get_component`, in
        `gdsfactory._resolve`): a `Component` passes through unchanged, a
        callable is called, a name or gdsfactory9's dict `ComponentSpec` (or
        gdsfactory10's serialized `{kind: cell, definition, params}` reference) is
        resolved through the store. The view adds nothing of its own, so the
        method, `gdsfactory.pdk.get_component` and `gdsfactory.get_component`
        cannot drift apart.
        """
        from gdsfactory._resolve import get_component as _get_component

        return _get_component(component, *args, settings=settings, **kwargs)

    def get_cell(self, cell: Any, **kwargs: Any) -> Any:
        """Resolve a cell spec to its factory, as gdsfactory9's.

        A dict spec reads only `function` for the name — a `component` key
        resolves to nothing, as gdsfactory9's does ([gdsfactory/pdk.py]) — with
        its own settings nested under `settings`. They are bound onto the factory
        that comes back, and `kwargs` override them.
        """
        import functools

        if callable(cell) and not isinstance(cell, str):
            return cell
        if isinstance(cell, dict):
            _check_spec_keys(cell, component_settings)
            name = cell.get("function")
            if name is None:
                raise ValueError(f"neither 'function' nor 'component' in {cell!r}")
            settings = dict(cell.get("settings") or {})
            settings.update(kwargs)
        else:
            name = cell
            settings = kwargs
        factory = _resolve_factory(name)
        return functools.partial(factory, **settings) if settings else factory

    def get_material_index(self, material: Any, *args: Any, **kwargs: Any) -> Any:
        """A material's refractive index, when the PDK has index data."""
        index = self.materials_index
        if index is None:
            raise NotImplementedError(
                f"PDK {self.name!r} does not implement 'get_material_index'"
            )
        if callable(index):
            return index(material, *args, **kwargs)
        return index[material]

    def get_routing_strategies(self) -> dict[str, Any]:
        """The PDK's routing strategies."""
        return self.routing_strategies


def _library_cross_sections() -> dict[str, Any]:
    """gdsfactory10's generic profile factories, as gdsfactory9's `cross_sections` dict."""
    from gdsfactory.cross_section.utils import _library_cross_sections as library

    return library()


def get_active_pdk(name: str | None = None) -> Pdk:
    """The current build's PDK, as gdsfactory-shaped code expects it.

    A **legacy view**, not an active PDK: gdsfactory10 ships no PDK
    object and has no registry, and nothing resolves *through* a `Pdk` - this
    returns the context's view (the project's prefix, layer map and declarations),
    built once and correct by construction. `name` is accepted for
    gdsfactory9 compatibility and must be "generic" or `None`.

    """
    if name not in (None, "generic"):
        raise ValueError(
            f"gdsfactory10 has no PDK registry; cannot activate {name!r} "
            "(a build resolves in its project's context)"
        )
    from gdsfactory._context import current_pdk

    return current_pdk()


def get_layer(layer: Any) -> Any:
    """A layer spec as the current build's context resolves it."""
    return get_active_pdk().get_layer(layer)


def get_layer_name(layer: Any) -> str:
    """The name bound to a layer spec, as gdsfactory9's."""
    return get_active_pdk().get_layer_name(layer)


def get_layer_tuple(layer: Any) -> tuple[int, int]:
    """A layer spec as a `(layer, datatype)` pair, as gdsfactory9's."""
    return get_active_pdk().get_layer_tuple(layer)


def get_layer_info(layer: Any) -> LayerInfo:
    """A layer spec as a `LayerInfo`, as gdsfactory9's."""
    return get_active_pdk().get_layer_info(layer)


def get_layer_views() -> Any:
    """The current context's layer views."""
    return get_active_pdk().get_layer_views()


def get_layer_stack() -> Any:
    """The current context's layer stack."""
    return get_active_pdk().get_layer_stack()


def get_constant(constant_name: Any) -> Any:
    """A PDK constant by name, or the value itself, as gdsfactory9's."""
    return get_active_pdk().get_constant(constant_name)


def get_cell(cell: Any, **kwargs: Any) -> Any:
    """Resolve a cell spec in the current build's context, as gdsfactory9's."""
    return get_active_pdk().get_cell(cell, **kwargs)


def get_cross_section(cross_section: Any, **kwargs: Any) -> Any:
    """Resolve a cross-section spec in the current build's context."""
    return get_active_pdk().get_cross_section(cross_section, **kwargs)


def get_material_index(material: Any, *args: Any, **kwargs: Any) -> Any:
    """A material's index through the current build's context."""
    return get_active_pdk().get_material_index(material, *args, **kwargs)


def get_routing_strategies() -> dict[str, Any]:
    """The current context's routing strategies, as gdsfactory9's."""
    return get_active_pdk().get_routing_strategies()


# `gdsfactory.pdk.get_component` is `gdsfactory.get_component`, one object as
# in gdsfactory. `_resolve` imports this module lazily (inside its functions),
# so importing it at the end of this module closes without a cycle.
from gdsfactory._resolve import get_component
