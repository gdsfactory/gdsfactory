"""PDK stores layers, cross_sections, cell functions ..."""

from __future__ import annotations

import contextlib
import importlib
import pathlib
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import cached_property, partial
from typing import Any, cast, overload

import kfactory as kf
import yaml
from kfactory.layer import LayerEnum
from kfactory.layout import Constants
from pdk_schema import MaterialCard
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from gdsfactory import logger
from gdsfactory._kcl import clear_cache
from gdsfactory.component import Component, ComponentAllAngle
from gdsfactory.config import CONF
from gdsfactory.cross_section import CrossSection, CrossSectionCallable
from gdsfactory.cross_section import xsection as cross_section_xsection
from gdsfactory.read.from_yaml_template import cell_from_yaml_template
from gdsfactory.serialization import clean_value_json
from gdsfactory.symbols import floorplan_with_block_letters
from gdsfactory.technology import LayerStack, LayerViews, klayout_tech
from gdsfactory.typings import (
    CellAllAngleSpec,
    CellSpec,
    ComponentAllAngleFactory,
    ComponentFactory,
    ComponentSpec,
    ConnectivitySpec,
    CrossSectionFactory,
    CrossSectionSpec,
    Layer,
    LayerSpec,
    LayerSpecs,
    LayerTransitions,
    MaterialSpec,
    PathType,
    RoutingStrategies,
)

_ACTIVE_PDK: Pdk | None = None
type RadialOffset = float | Callable[[float], float]
type BendRadialOffset = RadialOffset | tuple[RadialOffset, LayerSpecs]
component_settings = ["function", "component", "settings"]
cross_section_settings = ["function", "cross_section", "settings"]


def _layer_key(layer: Layer | LayerEnum) -> Layer:
    """Return the layer tuple of a layer enum or tuple."""
    if isinstance(layer, LayerEnum):
        return (layer.layer, layer.datatype)
    return layer


class GenericConstants(Constants):
    """Generic PDK constants."""

    fiber_input_to_output_spacing: float = 200.0
    metal_spacing: float = 10.0
    pad_pitch: float = 100.0
    pad_size: tuple[float, float] = (80.0, 80.0)
    wavelength: float = 1.55


nm = 1e-3


def evanescent_coupler_sample() -> None:
    """Evanescent coupler example.

    Args:
      coupler_length: length of coupling (min: 0.0, max: 200.0, um).
    """


def extract_args_from_docstring(docstring: str) -> dict[str, Any]:
    """This function extracts settings from a function's docstring for uPDK format.

    Args:
        docstring: The function from which to extract YAML in the docstring.

    Returns:
        settings (dict): The extracted YAML data as a dictionary.
    """
    args_dict: dict[str, Any] = {}

    docstring_lines = docstring.split("\n")
    for line in docstring_lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Args:"):
            continue
        if ":" not in line:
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
            "value": (min_val + max_val) / 2,  # setting default value as the midpoint
        }

    return args_dict


class Pdk(BaseModel):
    """Store layers, cross_sections, cell functions, simulation_settings ...

    only one Pdk can be active at a given time.

    Parameters:
        name: PDK name.
        version: PDK version.
        cross_sections: dict of cross_sections factories.
        cells: dict of parametric cells that return Components.
        containers: dict of containers that return Components. A container is a cell that contains other cells.
        models: dict of models names to functions.
        symbols: dict of symbols names to functions.
        default_symbol_factory:
        base_pdks: list of pdks to copy from and extend.
        default_decorator: decorate all cells, if not otherwise defined on the cell.
        layers: maps name to gdslayer/datatype.
            For example dict(si=(1, 0), sin=(34, 0)).
        layer_stack: maps name to layer numbers, thickness, zmin, sidewall_angle.
            if can also contain material properties
            (refractive index, nonlinear coefficient, sheet resistance ...).
        layer_views: includes layer name to color, opacity and pattern.
        layer_transitions: transitions between different cross_sections.
        port_cross_sections: factories for width/layer-only and auxiliary ports,
            keyed by physical layer (a layer enum or tuple, stored as a tuple).
            Factories accept width, layer, offset and kcl and define radius
            metadata when a profile is first created.
        layer_port_types: port types of main extrusion strips and of ports
            added without an explicit type, keyed by physical layer.
        auxiliary_port_types: auxiliary extrusion port types, keyed by main and
            auxiliary physical layers.
        constants: dict of constants for the PDK.
        materials_index: material spec names to material spec, which can be:
            string: material name.
            float: refractive index.
            float, float: refractive index real and imaginary part.
            function: function of wavelength.
        material_cards: canonical material names to pdk-schema MaterialCards.
        material_aliases: legacy names to canonical material names.
        routing_strategies: functions enabled to route.
        bend_points_distance: default points distance for bends in um.
        bend_radial_offsets: default outward offset (um) of circular bends, keyed by
            cross-section name. A value is the offset, a float or a function of
            the bend radius, or a tuple (offset, layers) with the layers that
            shift; without layers only the main section shifts. Used by
            bend_circular. Set it when you create the Pdk: cells already built
            are cached and keep their geometry.
        connectivity: defines connectivity between layers through vias.
        dbu: database unit in um. Applied to kf.kcl on activate().
           Default 0.001 (1 nm/dbu).

    """

    name: str
    version: str = ""
    port_cross_sections: dict[Layer | LayerEnum, CrossSectionFactory] = Field(
        default_factory=dict, exclude=True
    )
    layer_port_types: dict[Layer | LayerEnum, str] = Field(default_factory=dict)
    auxiliary_port_types: dict[tuple[Layer | LayerEnum, Layer | LayerEnum], str] = (
        Field(default_factory=dict)
    )

    cross_sections: dict[str, CrossSectionFactory] = Field(
        default_factory=dict, exclude=True
    )
    cells: dict[str, ComponentFactory] = Field(default_factory=dict, exclude=True)
    containers: dict[str, ComponentFactory] = Field(default_factory=dict, exclude=True)
    models: dict[str, Callable[..., Any]] = Field(default_factory=dict, exclude=True)
    symbols: dict[str, ComponentFactory] = Field(default_factory=dict)
    default_symbol_factory: ComponentFactory = Field(
        default=floorplan_with_block_letters, exclude=True
    )
    base_pdks: list[Pdk] = Field(default_factory=list)
    default_decorator: Callable[[Component], None] | None = Field(
        default=None, exclude=True
    )
    layers: type[LayerEnum] | None = None
    layer_stack: LayerStack | None = None
    layer_views: LayerViews | PathType | None = None
    _layer_views_cache: LayerViews | None = PrivateAttr(default=None)
    layer_transitions: LayerTransitions = Field(default_factory=dict)
    constants: Constants = Field(default_factory=Constants)
    materials_index: dict[str, MaterialSpec] = Field(default_factory=dict)
    material_cards: dict[str, MaterialCard] = Field(default_factory=dict)
    material_aliases: dict[str, str] = Field(default_factory=dict)
    routing_strategies: RoutingStrategies | None = None
    bend_points_distance: float = 20 * nm
    bend_radial_offsets: dict[str, BendRadialOffset] = Field(default_factory=dict)
    connectivity: Sequence[ConnectivitySpec] | None = None
    max_cellname_length: int = CONF.max_cellname_length
    dbu: float = Field(default=1 * nm, gt=0)

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
    )

    def __init__(self, **data: Any) -> None:
        # Use model_construct to skip Pydantic re-validation of model instances
        # (LayerStack, LayerViews, etc.). In long-running processes with hot reload,
        # class identity can drift causing "Input should be a valid dictionary or
        # instance of X" errors.
        constructed = Pdk.model_construct(**data)
        object.__setattr__(self, "__dict__", constructed.__dict__)
        object.__setattr__(
            self, "__pydantic_fields_set__", constructed.__pydantic_fields_set__
        )
        if hasattr(constructed, "__pydantic_private__"):
            object.__setattr__(
                self, "__pydantic_private__", constructed.__pydantic_private__
            )
        else:
            object.__setattr__(
                self, "__pydantic_private__", {"_layer_views_cache": None}
            )
        object.__setattr__(
            self, "__pydantic_extra__", getattr(constructed, "__pydantic_extra__", None)
        )
        self.model_post_init(None)

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)

        # update the cross sections, cells and containers from base pdks
        # precedence goes from first to last base PDK, and then finally to this PDK
        # (duplicates in the last base PDK will overwrite the others, and this PDK will overwrite that)
        cross_sections, cells, containers = {}, {}, {}
        for pdk in self.base_pdks:
            cross_sections.update(pdk.cross_sections)
            cells.update(pdk.cells)
            containers.update(pdk.containers)

        cross_sections.update(self.cross_sections)
        cells.update(self.cells)
        containers.update(self.containers)

        self.cross_sections = cross_sections
        self.cells = cells
        self.containers = containers
        for field in ("material_cards", "material_aliases", "bend_radial_offsets"):
            inherited = {}
            for pdk in (*self.base_pdks, self):
                inherited.update(getattr(pdk, field))
            setattr(self, field, inherited)
        self.material_cards = {
            name: card
            if isinstance(card, MaterialCard)
            else MaterialCard.model_validate(card)
            for name, card in self.material_cards.items()
        }
        for alias in self.material_aliases:
            self.get_material_card(alias)
        for field in (
            "port_cross_sections",
            "layer_port_types",
            "auxiliary_port_types",
        ):
            conventions = {}
            for pdk in (*self.base_pdks, self):
                for key, value in getattr(pdk, field).items():
                    if field == "auxiliary_port_types":
                        key = tuple(map(_layer_key, key))
                    else:
                        key = _layer_key(key)
                    conventions[key] = value
            setattr(self, field, conventions)

    def get_material_card(self, name: str) -> MaterialCard:
        """Return a canonical card, resolving explicitly declared aliases.

        Material names remain case sensitive; exact cards take precedence over
        aliases. Aliases must terminate at a card;
        cycles and missing targets are rejected during PDK construction.
        """
        seen: set[str] = set()
        while name not in self.material_cards and name in self.material_aliases:
            if name in seen:
                raise ValueError(f"Material alias cycle at {name!r}")
            seen.add(name)
            name = self.material_aliases[name]
        if name not in self.material_cards:
            raise ValueError(
                f"Material card {name!r} is missing from PDK {self.name!r}"
            )
        return self.material_cards[name]

    def xsection[**P](self, func: CrossSectionCallable[P]) -> CrossSectionCallable[P]:
        """Decorator to register a cross section function.

        Ensures that the cross-section name matches the name of the function
        that generated it when created using default parameters.

        Reuses the core xsection decorator from cross_section.py while maintaining
        PDK-specific storage of cross sections.

            @pdk.xsection
            def xs_sc(width=TECH.width_sc, radius=TECH.radius_sc):
                return gf.cross_section.cross_section(width=width, radius=radius)
        """
        return cross_section_xsection(
            func,
            self.cross_sections,
        )

    def activate(self, force: bool = False) -> None:
        """Set current pdk to the active pdk (if not already active).

        Activating a different Pdk instance than the active one resets the layout,
        the cell factory caches and the registered cross sections, enclosures and
        extrude configs, because cell names and cache keys serialize
        cross-sections and layers to their name and are therefore ambiguous across
        PDKs, and cross sections carry PDK-specific radii and extrusion settings. Two Pdk objects that share a name are still different PDKs: the name
        says nothing about the cross-sections, layers or cells they carry.

        Args:
            force: re-run the activation even if this PDK is already active.
        """
        global _ACTIVE_PDK
        if not force and _ACTIVE_PDK is self:
            return

        logger.debug(f"{self.name!r} PDK {self.version} is now active")

        _set_active_pdk(self)

    def register_cells(self, **kwargs: Any) -> None:
        """Register cell factories."""
        for name, cell in kwargs.items():
            if not callable(cell):
                raise ValueError(
                    f"{cell} is not callable, make sure you register "
                    "cells functions that return a Component"
                )
            if name in self.cells:
                warnings.warn(f"Overwriting cell {name!r}", stacklevel=3)

            self.cells[name] = cell

    def register_cross_sections(self, **kwargs: Any) -> None:
        """Register cross_sections factories."""
        for name, cross_section in kwargs.items():
            if not callable(cross_section):
                raise ValueError(
                    f"{cross_section} is not callable, make sure you register "
                    "cross_section functions that return a CrossSection"
                )
            if name in self.cross_sections:
                warnings.warn(f"Overwriting cross_section {name!r}", stacklevel=3)
            self.cross_sections[name] = cross_section

    def register_cells_yaml(
        self,
        dirpath: PathType | None = None,
        update: bool = False,
        **kwargs: Any,
    ) -> None:
        """Load *.pic.yml YAML files and register them as cells.

        Args:
            dirpath: directory to recursive search for YAML cells.
            update: does not raise ValueError if cell already registered.
            kwargs: cell_name: cell function. To update cells dict.

        Keyword Args:
            cell_name: cell function. To update cells dict.

        """
        message = "Updated" if update else "Registered"

        if dirpath:
            dirpath = pathlib.Path(dirpath)

            if not dirpath.is_dir():
                raise ValueError(f"{dirpath!r} needs to be a directory.")

            for filepath in dirpath.glob("**/*.pic.yml"):
                name = filepath.stem.split(".")[0]
                if not update and name in self.cells:
                    raise ValueError(
                        f"ERROR: Cell name {name!r} from {filepath} already registered."
                    )
                self.cells[name] = cell_from_yaml_template(filepath, name=name)
                logger.info(f"{message} cell {name!r}")

        for k, v in kwargs.items():
            if not update and k in self.cells:
                raise ValueError(f"ERROR: Cell name {k!r} already registered.")
            self.cells[k] = v
            logger.info(f"{message} cell {k!r}")

    def remove_cell(self, name: str) -> None:
        """Removes cell from a PDK."""
        if name not in self.cells:
            raise ValueError(f"{name!r} not in {list(self.cells.keys())}")
        self.cells.pop(name)
        logger.info(f"Removed cell {name!r}")

    @overload
    def get_cell(self, cell: CellSpec, **kwargs: Any) -> ComponentFactory: ...
    @overload
    def get_cell(
        self, cell: CellAllAngleSpec, **kwargs: Any
    ) -> ComponentAllAngleFactory: ...

    def get_cell(
        self, cell: CellSpec | CellAllAngleSpec, **kwargs: Any
    ) -> ComponentFactory | ComponentAllAngleFactory:
        """Returns ComponentFactory from a cell spec."""
        cells_and_containers = self._get_cells_and_containers()
        settings = kwargs

        if callable(cell):
            cell_func = cell
        elif isinstance(cell, str):
            if cell not in cells_and_containers:
                matching_cells = [c for c in cells_and_containers if cell in c]
                raise ValueError(
                    f"{cell!r} from PDK {self.name!r} not in cells: Did you mean {matching_cells}?"
                )
            cell_func = cells_and_containers[cell]
        elif isinstance(cell, dict):
            for key in cell:
                if key not in component_settings:
                    raise ValueError(
                        f"Invalid setting {key!r} not in {component_settings}"
                    )
            settings = dict(cell.get("settings", {}))
            settings.update(kwargs)

            cell_name = cell.get("function")
            if not isinstance(cell_name, str) or cell_name not in cells_and_containers:
                matching_cells = [
                    c
                    for c in cells_and_containers
                    if isinstance(cell_name, str) and cell_name in c
                ]
                raise ValueError(
                    f"{cell!r} from PDK {self.name!r} not in cells: Did you mean {matching_cells}?"
                )
            cell_func = cells_and_containers[cell_name]
        else:
            raise ValueError(
                f"Parameter cell must be of type Callable, str or dict. Type {type(cell)} is not supported."
            )
        if settings:
            return partial(cell_func, **settings)
        return cast("ComponentFactory | ComponentAllAngleFactory", cell_func)  # type: ignore[redundant-cast]

    def get_component(
        self,
        component: ComponentSpec,
        settings: Mapping[str, Any] | None = None,
        include_containers: bool = True,
        **kwargs: Any,
    ) -> Component:
        """Returns component from a component spec."""
        if include_containers:
            if isinstance(component, str):
                self.validate_cells_and_containers_unique()
                if component in self.cells:
                    cells = self.cells
                elif component in self.containers:
                    cells = self.containers
                else:
                    cells = self._get_cells_and_containers()
            else:
                cells = self._get_cells_and_containers()
        else:
            cells = self.cells

        return self._get_component(
            component=component, cells=cells, settings=settings, **kwargs
        )

    def validate_cells_and_containers_unique(self) -> None:
        conflicting_names = self.cells.keys() & self.containers.keys()
        if conflicting_names:
            raise ValueError(
                f"PDK {self.name!r} has overlapping cell names between cells and containers: {list(conflicting_names)}. "
            )

    def _get_cells_and_containers(self) -> dict[str, ComponentFactory]:
        """Returns a dictionary of cells and containers."""
        self.validate_cells_and_containers_unique()
        return {**self.cells, **self.containers}

    def get_symbol(self, component: ComponentSpec, **kwargs: Any) -> Component:
        """Returns a component's symbol from a component spec."""
        # this is a pretty rough first implementation
        try:
            return self._get_component(
                component=component, cells=self.symbols, **kwargs
            )
        except ValueError:
            component = self.get_component(component, **kwargs)
            return self.default_symbol_factory(component)

    def _get_component(
        self,
        component: ComponentSpec,
        cells: dict[str, ComponentFactory],
        settings: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Component:
        """Returns component from a component spec.

        Args:
            component: Component, ComponentFactory, string or dict.
            cells: dict of cells.
            settings: settings to override.
            kwargs: settings to override.
        """
        settings = settings or {}
        kwargs = kwargs or {}
        kwargs.update(settings)

        if isinstance(component, Component | ComponentAllAngle):
            return component

        if callable(component):
            _component = component(**kwargs)
            return type(_component)(base=_component.base)  # type: ignore[call-overload,no-any-return]
        if isinstance(component, str):
            if component not in cells:
                substring = component
                matching_cells: list[str] = []

                # Reduce the length of the cell string until we find matches
                while substring and not matching_cells:
                    matching_cells = [c for c in cells if substring in c]
                    if not matching_cells:
                        substring = substring[:-1]  # Remove the last character

                raise ValueError(
                    f"{component!r} not in PDK {self.name!r}. Did you mean {matching_cells}?"
                )
            return cells[component](**kwargs)
        if isinstance(component, dict):
            for key in component:
                if key not in component_settings:
                    raise ValueError(
                        f"Invalid setting {key!r} not in {component_settings}"
                    )
            settings = dict(component.get("settings", {}))
            settings.update(kwargs)

            cell_name = component.get("component", None)
            cell_name = cell_name or component.get("function")
            cell_name = str(cell_name).split(".")[-1]

            if cell_name not in cells:
                matching_cells = [c for c in cells if cell_name in c]
                raise ValueError(
                    f"{cell_name!r} from PDK {self.name!r} not in cells: Did you mean {matching_cells}?"
                )
            return cells[cell_name](**settings)
        raise ValueError(
            "get_component expects a ComponentSpec (Component, ComponentFactory, "
            f"string or dict), got {type(component)}"
        )

    def get_cross_section(
        self, cross_section: CrossSectionSpec, **kwargs: Any
    ) -> CrossSection:
        """Resolve a factory, profile, or persisted cross-section name."""
        if isinstance(cross_section, dict):
            cross_section = cast("dict[str, Any]", cross_section)
            if "cross_section" not in cross_section:
                raise ValueError("cross_section name is required")
            settings = dict(cross_section.get("settings", {}))
            settings.update(kwargs)
            return self.get_cross_section(cross_section["cross_section"], **settings)
        if isinstance(cross_section, str) and cross_section in self.cross_sections:
            return self.get_cross_section(self.cross_sections[cross_section](**kwargs))
        if callable(cross_section):
            factory = cast("CrossSectionFactory", cross_section)
            return self.get_cross_section(factory(**kwargs))
        if isinstance(cross_section, CrossSection):
            if not kwargs:
                return cross_section
            factory = self.cross_sections.get(cross_section.name)
            if factory is not None and factory() == cross_section:
                return self.get_cross_section(factory(**kwargs))
            from gdsfactory.cross_section.utils import with_width

            if set(kwargs) != {"width"}:
                raise ValueError(
                    "Only width can be replaced on a profile; use a factory for other settings."
                )
            return with_width(cross_section, kwargs["width"])
        if not isinstance(
            cross_section,
            str | kf.SymmetricalCrossSection | kf.AsymmetricalCrossSection,
        ):
            raise ValueError(
                f"get_cross_section expects a CrossSectionSpec, got {type(cross_section)}"
            )
        base = kf.kcl.get_base_cross_section(cross_section)
        if isinstance(base, kf.SymmetricalCrossSection):
            return self.get_cross_section(
                kf.DCrossSection(kcl=kf.kcl, base=base), **kwargs
            )
        return self.get_cross_section(
            kf.DAsymmetricCrossSection(kcl=kf.kcl, base=base), **kwargs
        )

    def get_layer(self, layer: LayerSpec | kf.kdb.LayerInfo) -> LayerEnum | int:
        """Returns layer from a layer spec."""
        if isinstance(layer, LayerEnum | int):
            return layer
        if isinstance(layer, tuple | list):
            if len(layer) != 2:
                raise ValueError(f"{layer!r} needs two integer numbers.")
            return kf.kcl.layout.layer(*layer)
        if isinstance(layer, kf.kdb.LayerInfo):
            return kf.kcl.layout.layer(layer)
        if self.layers is None or not hasattr(self.layers, layer):
            layer_members = self.layers.__members__ if self.layers else {}
            raise ValueError(f"{layer!r} not in PDK {self.name!r} {layer_members}")
        return cast("LayerEnum", getattr(self.layers, layer))

    def get_layer_name(self, layer: LayerSpec) -> str:
        layer_index = self.get_layer(layer)
        assert self.layers is not None
        try:
            return str(self.layers[layer_index])  # type: ignore[index]
        except (KeyError, IndexError, TypeError):
            try:
                return str(self.layers(layer_index))  # type: ignore[call-arg]
            except (KeyError, TypeError, ValueError) as inner_exc:
                raise ValueError(
                    f"Could not find name for layer {layer_index}"
                ) from inner_exc

    def get_layer_views(self) -> LayerViews:
        if self._layer_views_cache is not None:
            return self._layer_views_cache
        if self.layer_views is None:
            raise ValueError(f"layer_views for Pdk {self.name!r} is None")
        if isinstance(self.layer_views, LayerViews):
            self._layer_views_cache = self.layer_views
        else:
            self._layer_views_cache = LayerViews(filepath=self.layer_views)
        return self._layer_views_cache

    def get_layer_stack(self) -> LayerStack:
        if self.layer_stack is None:
            raise ValueError(f"layer_stack for Pdk {self.name!r} is None")
        return self.layer_stack

    def get_constant(self, key: str) -> Any:
        try:
            return getattr(self.constants, key)
        except AttributeError as e:
            constants = list(self.constants.model_dump().keys())
            raise AttributeError(f"{key!r} not in {constants}") from e

    def to_updk(self, exclude: Sequence[str] | None = None) -> str:
        """Export to uPDK YAML definition."""
        from gdsfactory.components import bbox_to_points

        exclude = exclude or []
        _blocks = {
            cell_name: cell()
            for cell_name, cell in self.cells.items()
            if cell_name not in exclude
        }
        blocks: dict[str, dict[str, Any]] = {}
        for name, c in _blocks.items():
            if c.__doc__ is None:
                continue
            extra_args = extract_args_from_docstring(c.__doc__)

            blocks[name] = dict(
                bbox=bbox_to_points(c.dbbox()),
                doc=c.__doc__.split("\n")[0],
                settings=extra_args,
                parameters={
                    sname: {
                        "value": clean_value_json(svalue),
                        "type": str(svalue.__class__.__name__),
                        "doc": extra_args.get(sname, {}).get("doc", None),
                        "min": extra_args.get(sname, {}).get("min", 0),
                        "max": extra_args.get(sname, {}).get("max", 0),
                        "unit": extra_args.get(sname, {}).get("unit", None),
                    }
                    for sname, svalue in c.settings
                    if isinstance(svalue, str | float | int)
                },
                pins={
                    port.name: {
                        "width": port.width,
                        "xsection": port.cross_section.name
                        if hasattr(port, "cross_section")
                        else "",
                        "xya": [
                            float(port.center[0]),
                            float(port.center[1]),
                            float(port.orientation),
                        ],
                        "alias": port.info.get("alias"),
                        "doc": port.info.get("doc"),
                    }
                    for port in c.ports
                },
            )
        xsections = {
            xs_name: self.get_cross_section(xs_name) for xs_name in self.cross_sections
        }
        xsections_widths = {
            xs_name: dict(width=xsection.width)
            for xs_name, xsection in xsections.items()
        }

        header = dict(description=self.name)

        d = {"blocks": blocks, "xsections": xsections_widths, "header": header}
        return yaml.safe_dump(d)

    def get_bend_radial_offset(
        self, cross_section: CrossSection, radius: float
    ) -> float:
        """Default outward offset (um) of a circular bend from bend_radial_offsets.

        Returns 0 for cross sections without an entry. Warns for an unnamed
        cross section (for example a named one with another width) when the PDK
        sets defaults, because no default can apply to it.
        """
        if self.bend_radial_offsets and not cross_section.base.is_named:
            warnings.warn(
                f"Cross section {cross_section.name!r} has no name, so "
                "Pdk.bend_radial_offsets doesn't apply and the bend has no "
                "radial_offset. Pass radial_offset or register the cross section.",
                stacklevel=4,
            )
        value = self.bend_radial_offsets.get(cross_section.name, 0.0)
        if isinstance(value, tuple):
            value = value[0]
        return float(value(radius) if callable(value) else value)

    def get_bend_radial_offset_layers(
        self, cross_section: CrossSection
    ) -> LayerSpecs | None:
        """Layers that shift in a circular bend with a radial offset.

        None means the main section only.
        """
        value = self.bend_radial_offsets.get(cross_section.name)
        return value[1] if isinstance(value, tuple) else None

    def get_cross_section_name(self, cross_section: CrossSection) -> str:
        return cross_section.name

    @cached_property
    def klayout_technology(self) -> klayout_tech.KLayoutTechnology:
        """Returns a KLayoutTechnology from the PDK.

        Raises:
            UserWarning if required properties for generating a KLayoutTechnology are not defined.
        """
        try:
            layer_views_obj = None
            if self.layer_views is not None:
                layer_views_obj = self.get_layer_views()

            return klayout_tech.KLayoutTechnology(
                name=self.name,
                layer_views=layer_views_obj,
                connectivity=self.connectivity,
                layer_map=self.layers,  # type: ignore[arg-type]
                layer_stack=self.layer_stack,
            )
        except AttributeError as e:
            raise UserWarning(
                "Required properties for generating a KLayoutTechnology are not defined. "
                "Check the error for missing property"
            ) from e


def get_active_pdk(name: str | None = None) -> Pdk:
    """Return the currently active PDK.

    Resolution order:
    1. If a PDK is already active, return it.
    2. Otherwise, try to activate the PDK specified by `name`
       or by the configuration (CONF.pdk).
    3. If the name is "generic", activate and return the generic PDK.

    Raises:
        ValueError: If no PDK can be resolved or activated.
    """
    from gdsfactory.gpdk import get_generic_pdk

    global _ACTIVE_PDK

    if _ACTIVE_PDK is not None:
        return _ACTIVE_PDK

    pdk_name = name or CONF.pdk
    if not pdk_name:
        raise ValueError(
            "No active PDK. Import and activate a PDK, or activate the generic "
            "PDK with `gf.gpdk.PDK.activate()`."
        )

    if pdk_name == "generic":
        pdk = get_generic_pdk()
        pdk.activate()
        return pdk

    try:
        pdk_module = importlib.import_module(pdk_name)
        pdk_module.PDK.activate()
    except ImportError as e:
        raise ValueError(f"Could not import PDK module '{pdk_name}'.") from e

    assert _ACTIVE_PDK is not None, "Could not find active PDK"
    return _ACTIVE_PDK


def get_material_index(material: MaterialSpec, *args: Any, **kwargs: Any) -> Component:
    material_index: Callable[..., Component] | None = getattr(
        get_active_pdk(), "get_material_index", None
    )
    if material_index is None:
        raise NotImplementedError(
            "The active PDK does not implement 'get_material_index'"
        )
    return material_index(material, *args, **kwargs)


def get_component(
    component: ComponentSpec, settings: Mapping[str, Any] | None = None, **kwargs: Any
) -> Component:
    return get_active_pdk().get_component(component, settings=settings, **kwargs)


@overload
def get_cell(cell: CellSpec, **kwargs: Any) -> ComponentFactory: ...
@overload
def get_cell(cell: CellAllAngleSpec, **kwargs: Any) -> ComponentAllAngleFactory: ...


def get_cell(
    cell: CellSpec | CellAllAngleSpec, **kwargs: Any
) -> ComponentFactory | ComponentAllAngleFactory:
    return get_active_pdk().get_cell(cell, **kwargs)


def get_cross_section(cross_section: CrossSectionSpec, **kwargs: Any) -> CrossSection:
    return get_active_pdk().get_cross_section(cross_section, **kwargs)


def get_layer(layer: LayerSpec | kf.kdb.LayerInfo) -> LayerEnum | int:
    return get_active_pdk().get_layer(layer)


def get_layer_name(layer: LayerSpec) -> str:
    return get_active_pdk().get_layer_name(layer)


def get_layer_tuple(layer: LayerSpec) -> tuple[int, int]:
    """Returns layer tuple (layer, datatype) from a layer spec."""
    layer_index = get_layer(layer)
    info = kf.kcl.get_info(layer_index)
    return info.layer, info.datatype


def get_layer_info(layer: LayerSpec | kf.kdb.LayerInfo) -> kf.kdb.LayerInfo:
    """Returns layer info from a layer spec."""
    layer_index = get_layer(layer)
    return kf.kcl.get_info(layer_index)  # type: ignore[no-any-return]


def get_layer_port_type(layer: LayerSpec | kf.kdb.LayerInfo) -> str:
    """Returns the active PDK's port type for a layer, defaulting to optical."""
    info = get_layer_info(layer)
    return get_active_pdk().layer_port_types.get((info.layer, info.datatype), "optical")


def get_layer_views() -> LayerViews:
    return get_active_pdk().get_layer_views()


def get_layer_stack() -> LayerStack:
    return get_active_pdk().get_layer_stack()


def get_constant(constant_name: Any) -> Any:
    """If constant_name is a string returns a the value from the dict."""
    return (
        get_active_pdk().get_constant(constant_name)
        if isinstance(constant_name, str)
        else constant_name
    )


def _set_active_pdk(pdk: Pdk) -> None:
    global _ACTIVE_PDK

    if _ACTIVE_PDK is not None and _ACTIVE_PDK is not pdk:
        if kf.kcl.kcells:
            warnings.warn(
                f"Activating PDK {pdk.name!r} discards the "
                f"{len(kf.kcl.kcells)} cell(s) built under "
                f"{_ACTIVE_PDK.name!r}: cell names and cache keys are not "
                "PDK-scoped. Existing Component objects become unusable.",
                stacklevel=3,
            )
        clear_cache()
        # Cross sections carry PDK-specific names, radii and extrusion settings
        # (whose default ports follow the PDK's port conventions).
        kf.kcl.cross_sections.cross_sections.clear()
        kf.kcl.layer_enclosures.root.clear()
        kf.kcl.extrude_configs.clear()

    if pdk.dbu != kf.kcl.dbu and len(kf.kcl.kcells) > 0:
        raise ValueError(
            f"Cannot change DBU from {kf.kcl.dbu} to {pdk.dbu}: "
            f"{len(kf.kcl.kcells)} cell(s) already exist on the KCLayout. "
            "Call gf.clear_cache() first, or activate the PDK before building any cells."
        )

    _ACTIVE_PDK = pdk

    # Setting `kcl.infos` rebuilds `kcl.layers`, whose members reuse each layer's
    # existing index in the layout, so put the PDK layers at their enum indexes first.
    if pdk.layers is not None:
        with _cells_unlocked(kf.kcl.layout):
            _prune_foreign_layers(pdk)
            _ensure_pdk_layers_registered(pdk)
        kf.kcl.infos = kf.LayerInfos(
            **{v.name: kf.kdb.LayerInfo(v.layer, v.datatype) for v in pdk.layers},  # type: ignore[attr-defined]
        )
    else:
        kf.kcl.infos = kf.LayerInfos()

    if pdk.dbu != kf.kcl.dbu:
        kf.kcl.layout.dbu = pdk.dbu


def _ensure_pdk_layers_registered(pdk: Pdk) -> None:
    """Restore active PDK physical layers at their LayerEnum indexes.

    A foreign layer occupying a target index is moved, with its shapes, to a fresh
    index; misplaced or duplicate registrations are merged into the target.
    """
    if pdk.layers is None:
        return
    layout = kf.kcl.layout
    for layer in pdk.layers:  # type: ignore[attr-defined]
        target_index = int(layer)
        key = (layer.layer, layer.datatype)
        info = kf.kdb.LayerInfo(*key)
        misplaced_indexes = [
            index
            for index in layout.layer_indexes()
            if index != target_index
            and (layout.get_info(index).layer, layout.get_info(index).datatype) == key
        ]
        try:
            if not layout.is_valid_layer(target_index):
                layout.insert_layer_at(target_index, info)
            else:
                existing_info = layout.get_info(target_index)
                if (existing_info.layer, existing_info.datatype) != key:
                    layout.move_layer(target_index, layout.insert_layer(existing_info))
                    layout.set_info(target_index, info)
            # Merge the misplaced (or duplicate) registrations into the target.
            for index in misplaced_indexes:
                layout.move_layer(index, target_index)
                layout.delete_layer(index)
        except RuntimeError:
            logger.opt(exception=True).warning(
                "Could not restore layer {} at index {}", info, target_index
            )


def _prune_foreign_layers(pdk: Pdk) -> None:
    """Remove physical layers left over from a previously active PDK.

    Defining a ``LayerMap`` registers every one of its layers into the shared
    ``kf.kcl.layout`` (``LayerEnum.__new__`` calls ``layout.layer(...)``), so the
    generic layermap registered when ``gdsfactory`` is imported persists after a
    custom PDK is activated and keeps being written out and shown even though it is
    no longer active (https://github.com/gdsfactory/gdsfactory/issues/4595).
    Setting ``kf.kcl.infos`` only updates the name bookkeeping, not the layout's
    physical layer slots, so drop any registered layer that is not part of the
    active PDK. Empty layers are removed; layers that already hold
    geometry are kept so pruning never orphans shapes (and the on-demand error
    layer is always kept).
    """
    if pdk.layers is None:
        return
    layout = kf.kcl.layout
    keep = {(layer.layer, layer.datatype) for layer in pdk.layers}  # type: ignore[attr-defined]
    keep.add(CONF.layer_error_path)
    delete_indexes: list[int] = []
    for index in list(layout.layer_indexes()):
        info = layout.get_info(index)
        if (info.layer, info.datatype) in keep:
            continue
        if any(not cell.shapes(index).is_empty() for cell in layout.each_cell()):
            continue
        delete_indexes.append(index)

    for index in sorted(delete_indexes, reverse=True):
        info = layout.get_info(index)
        try:
            layout.delete_layer(index)
        except RuntimeError:
            logger.opt(exception=True).debug(
                "Could not delete empty inactive layer {}", info
            )


@contextlib.contextmanager
def _cells_unlocked(layout: kf.kdb.Layout) -> Iterator[None]:
    """Temporarily unlock every locked cell of a layout, relocking them on exit."""
    locked = [cell for cell in layout.each_cell() if cell.locked]
    try:
        for cell in locked:
            cell.locked = False
        yield
    finally:
        for cell in locked:
            cell.locked = True


def get_routing_strategies() -> RoutingStrategies:
    """Gets a dictionary of named routing functions available to the PDK, if defined, or gdsfactory defaults otherwise."""
    from gdsfactory.routing.factories import (
        routing_strategies as default_routing_strategies,
    )

    routing_strategies = get_active_pdk().routing_strategies
    if routing_strategies is None:
        routing_strategies = default_routing_strategies
    return routing_strategies
