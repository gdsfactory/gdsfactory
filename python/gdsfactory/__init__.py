"""gdsfactory10: the Python SDK for the Rust layout model.

Author layouts in Python; the geometry lands in one shared Rust model and
store. `@cell`, `@xsection` and `@materializer` declare *factories*: each
declaration registers a revision in the store without running the body. A call looks the result up -- the stored artifact whose recorded
inputs are the revisions this process declared -- and only on a miss runs the
body; everything a top-level call builds is published in one write.

Every length is in **microns**; the Rust model stores database units and the
extension converts at the boundary, snapping to the store's grid.

    import gdsfactory as gf

    @gf.cell
    def straight(length=1.0, width=0.5):
        c = gf.Component("straight")
        c.add_rectangle((1, 0), 0, -width / 2, length, width / 2)
        xs = gf.rect((1, 0), width)
        c.add_port("o1", 0, 0, 180, xs)
        c.add_port("o2", length, 0, 0, xs)
        return c

    gf.write_gds([straight(length=2.0)], "out.gds")
"""

from __future__ import annotations

# Explicit aliases preserve qualified access without adding private machinery
# or compatibility helpers to the wildcard API.
# isort: skip_file
# Install the fingerprint hook before loading the factory modules.

from functools import partial  # gdsfactory's `gf.partial`
from types import ModuleType
from typing import TYPE_CHECKING

# The import hook goes in first, so every project module loaded after it records
# the source it ran.
from . import _fingerprints as _fingerprints
from . import _gdsf as _gdsf
from ._gdsf import (
    builtin_cross_section as _builtin_cross_section,  # noqa: F401
    Component,
    CrossSection,
    Instance,
    Port,
    Ports,
    Session,
    builtin_key,
    merge,
    cell_name,
    content_key,
    klayout_sync as _klayout_sync,  # noqa: F401
    leaf_of,
    module_of,
    parse_cell_name as parse_cell_name,
    qr_matrix,
    read_gds,
    read_top_cell as read_top_cell,
    rect,
    render_png as _render_png,  # noqa: F401
    select,
    simplify,
    snap as _snap,  # noqa: F401
    text_freetype,
    validate_layout_vs_symbol_port_order as _validate_layout_vs_symbol_port_order,  # noqa: F401
    write_gds as _write_gds,  # noqa: F401
)
from ._migration import (
    GdsfDivergenceWarning as GdsfDivergenceWarning,
    mirrors as mirrors,
)
from ._removed import MigrationError as MigrationError, module_getattr, removed
from ._version import __version__ as __version__

# Load the submodule before binding the public function, so importing
# get_ref_shapes later cannot replace gf.boolean with the module.
from .boolean import boolean
from . import config
from . import kdb
from .config import CONF as CONF
from ._kcl import clear_cache
from .difftest import DiffResult, LayerDiff, classify, diff, difftest, report
from .grid import grid, grid_with_text
from .pack import pack
from ._fingerprints import (
    _closure_text as _closure_text,
    _code_changes as _code_changes,
    _code_index as _code_index,
    _code_text as _code_text,
    _compiled as _compiled,
    _declare_code as _declare_code,
    _declared_files as _declared_files,
    _digest as _digest,
    _ENVIRONMENT as _ENVIRONMENT,
    _environment_paths as _environment_paths,
    _exec_module as _exec_module,
    _executed as _executed,
    _file_fingerprint as _file_fingerprint,
    _fingerprint as _fingerprint,
    _fingerprint_root as _fingerprint_root,
    _fingerprint_root_of as _fingerprint_root_of,
    _FOREIGN as _FOREIGN,
    _forget_fingerprints as _forget_fingerprints,
    _forked_child as _forked_child,
    _get_code as _get_code,
    _global_values as _global_values,
    _IGNORED_DIRS as _IGNORED_DIRS,
    _import_root as _import_root,
    _import_roots as _import_roots,
    _in_project as _in_project,
    _is_environment as _is_environment,
    _live_runs as _live_runs,
    _loaded_by_module as _loaded_by_module,
    _loaded_code as _loaded_code,
    _local as _local,
    _module_file as _module_file,
    _next_generation as _next_generation,
    _PROCESS as _PROCESS,
    _process_started_ns as _process_started_ns,
    _project_file as _project_file,
    _purged as _purged,
    _pytest_loaded as _pytest_loaded,
    _ran_the_files as _ran_the_files,
    _record_loaded as _record_loaded,
    _refresh_project as _refresh_project,
    _refuse_if_reloaded as _refuse_if_reloaded,
    _refuse_if_stale as _refuse_if_stale,
    _same_definitions as _same_definitions,
    _snapshot as _snapshot,
    _source_exec_module as _source_exec_module,
    _source_file as _source_file,
    _source_get_code as _source_get_code,
    _source_line as _source_line,
    _UNFINGERPRINTABLE as _UNFINGERPRINTABLE,
    _verify_frames as _verify_frames,
    _windows_process_started_ns as _windows_process_started_ns,
)
from ._session import (
    _build as _build,
    _consume as _consume,
    _default_store_path as _default_store_path,
    _flush as _flush,
    _frames as _frames,
    _observe as _observe,
    _observed as _observed,
    _project_root as _project_root,
    _project_root_of as _project_root_of,
    _recheck_observed as _recheck_observed,
    _relative_source as _relative_source,
    _require_session as _require_session,
    _store as _store,
    build,
    definition,
    definitions,
    factories_by_tag,
    open_store,
    revision,
    store_path,
)
from ._resolve import (
    _as_cross_section as _as_cross_section,
    _cross_section_ref as _cross_section_ref,
    _cross_section_reference as _cross_section_reference,
    _rehydrate as _rehydrate,
    _resolve_cell_name as _resolve_cell_name,
    _resolve_component_reference as _resolve_component_reference,
    _resolve_cross_section as _resolve_cross_section,
    _resolve_cross_section_name as _resolve_cross_section_name,
    _resolve_pcell as _resolve_pcell,
    _rust_extrude as _rust_extrude,
    extrude,
    get_component,
)
from ._write import (
    _is_oasis_name as _is_oasis_name,
    _warn_oasis_through_gds as _warn_oasis_through_gds,
    _write_layout as _write_layout,
    write_gds,
    write_oas,
)
from ._show import (
    _app_show_realization as _app_show_realization,
    _DisplayPng as _DisplayPng,
    _json_document as _json_document,
    _mcp_tool_call as _mcp_tool_call,
    _Png as _Png,
    _show_gdsf as _show_gdsf,
    _show_matplotlib as _show_matplotlib,
    _show_standalone as _show_standalone,
    _stored_cell_name as _stored_cell_name,
    _tool_error_message as _tool_error_message,
    _viewer_binary as _viewer_binary,
    klayout_sync,
    plot,
    show,
)
from ._circuit import (
    get_dschematic,
    get_kfnetlist,
    read_circuit,
    realize_circuit,
    validate_layout_vs_symbol_port_order,
)
from ._component import (
    _bases as _bases,
    _component_add_port as _component_add_port,
    _component_base as _component_base,
    _component_fill as _component_fill,
    _component_plot as _component_plot,
    _component_read as _component_read,
    _component_show as _component_show,
    _component_to_3d as _component_to_3d,
    _component_to_dict as _component_to_dict,
    _component_vinsts as _component_vinsts,
    _component_write as _component_write,
    _component_write_gds as _component_write_gds,
    _component_write_oas as _component_write_oas,
    _is_spec as _is_spec,
    _rust_add_port as _rust_add_port,
    _rust_fill as _rust_fill,
    _rust_to_dict as _rust_to_dict,
    VirtualInstance as VirtualInstance,
)
from ._kcl import kcl

if TYPE_CHECKING:
    from . import components as components

    c = components

    _STORE_PATH: str
    _PROJECT_ROOT: str | None
    _generation: int

if TYPE_CHECKING:
    from .add_padding import (
        add_padding,
        add_padding_container,
        add_padding_to_size,
        get_padding_points,
    )
    from ._model import model, models
    from ._expr import expr
    from ._validate import validate
    from .boolean import boolean
    from ._cell import cell_with_module_name, schematic_cell, vcell
    from ._stub import stub_value as _stub_value  # noqa: F401
    from .component import ComponentAllAngle, ComponentBase, container
    from .cross_section import (
        AsymmetricCrossSection,
        # gdsfactory 9's carriers, kept for compatibility.
        ComponentAlongPath,
        # Private: `CrossSectionSpec` lives at `gdsfactory.cross_section` /
        # `gdsfactory.typings`, as it does in gdsfactory, and is not a top-level export.
        CrossSectionSpec as _CrossSectionSpec,  # noqa: F401
        Section,
        SymmetricCrossSection,
        get_cross_sections,
    )
    from .get_factories import get_cells
    from .kf import (
        Constants,
        DPin,
        LayerEnum,
        ProtoPin,
        Schematic,
    )
    from .kf import DPin as Pin  # gdsfactory's `gf.Pin` is `gf.DPin`, one object
    from .path import Path
    from .pdk import (
        Technology,
        get_technology,
        get_cell,
        get_constant,
        get_cross_section,
        get_layer,
        get_layer_info,
        get_layer_name,
        get_layer_tuple,
    )
    from .read import import_gds, import_oas
    from ._params import (
        _annotation_type as _annotation_type,
        _ANNOTATIONS as _ANNOTATIONS,
        _canonical_arguments as _canonical_arguments,
        _Default as _Default,
        _DEFAULT_TYPES as _DEFAULT_TYPES,
        _param as _param,
        _param_specs as _param_specs,
        _refuse_stale_arguments as _refuse_stale_arguments,
        _require_defaults as _require_defaults,
    )
    from ._cell import (
        cell,
    )
    from ._xsection import (
        xsection,
    )
    from ._materializer import (
        _resolve_materializer as _resolve_materializer,
        ConfiguredMaterializer as ConfiguredMaterializer,
        materializer,
    )
    from ._routes import (
        _accepts_radius as _accepts_radius,
        _anchor as _anchor,
        _bend_at as _bend_at,
        _heading_angle as _heading_angle,
        _leaves_horizontally as _leaves_horizontally,
        _materialize_bends as _materialize_bends,
        _materialize_config as _materialize_config,
        _route_modules as _route_modules,
        _same_profile as _same_profile,
        _simplify_spine as _simplify_spine,
        _unit as _unit,
        materialize_routes,
        route,
        route_placements,
        route_spine,
    )
    from ._realize import (
        _accepted as _accepted,
        cleanup,
        compact,
        realize,
    )
    from ._materializers import (
        bends_and_straights as _bends_and_straights,  # noqa: F401
        Spine,
    )
    from ._log import logger
    from . import _model as _model
    from . import add_pins
    from . import add_ports
    from . import cross_section
    from . import export
    from . import functions
    from . import gpdk
    from . import labels
    from . import path
    from . import port
    from . import read
    from . import routing
    from . import technology
    from . import typings
    from . import write_cells
    from . import kf
    from . import snap as snap

#: Lazy modules, resolved through `__getattr__`.
_MODULES = {
    "_cell": "gdsfactory._cell",
    "_expr": "gdsfactory._expr",
    "_log": "gdsfactory._log",
    "_materializer": "gdsfactory._materializer",
    "_materializers": "gdsfactory._materializers",
    "_model": "gdsfactory._model",
    "_params": "gdsfactory._params",
    "_realize": "gdsfactory._realize",
    "_routes": "gdsfactory._routes",
    "_stub": "gdsfactory._stub",
    "_validate": "gdsfactory._validate",
    "_xsection": "gdsfactory._xsection",
    "add_pins": "gdsfactory.add_pins",
    "add_ports": "gdsfactory.add_ports",
    "component": "gdsfactory.component",
    "cross_section": "gdsfactory.cross_section",
    "export": "gdsfactory.export",
    "functions": "gdsfactory.functions",
    "get_factories": "gdsfactory.get_factories",
    "gpdk": "gdsfactory.gpdk",
    "kf": "gdsfactory.kf",
    "labels": "gdsfactory.labels",
    "path": "gdsfactory.path",
    "pdk": "gdsfactory.pdk",
    "port": "gdsfactory.port",
    "read": "gdsfactory.read",
    "routing": "gdsfactory.routing",
    "snap": "gdsfactory.snap",
    "technology": "gdsfactory.technology",
    "typings": "gdsfactory.typings",
    "write_cells": "gdsfactory.write_cells",
}

#: Lazy re-exports, as `(module, attribute)` pairs.
_EXPORTS = {
    "AsymmetricCrossSection": ("gdsfactory.cross_section", "AsymmetricCrossSection"),
    "ComponentAllAngle": ("gdsfactory.component", "ComponentAllAngle"),
    "ComponentAlongPath": ("gdsfactory.cross_section", "ComponentAlongPath"),
    "ComponentBase": ("gdsfactory.component", "ComponentBase"),
    "ConfiguredMaterializer": ("gdsfactory._materializer", "ConfiguredMaterializer"),
    "add_padding": ("gdsfactory.add_padding", "add_padding"),
    "add_padding_container": ("gdsfactory.add_padding", "add_padding_container"),
    "add_padding_to_size": ("gdsfactory.add_padding", "add_padding_to_size"),
    "get_padding_points": ("gdsfactory.add_padding", "get_padding_points"),
    "Spine": ("gdsfactory._materializers", "Spine"),
    "_bends_and_straights": ("gdsfactory._materializers", "bends_and_straights"),
    "Constants": ("gdsfactory.kf", "Constants"),
    "DPin": ("gdsfactory.kf", "DPin"),
    "LayerEnum": ("gdsfactory.kf", "LayerEnum"),
    "Path": ("gdsfactory.path", "Path"),
    "Pin": ("gdsfactory.kf", "DPin"),
    "ProtoPin": ("gdsfactory.kf", "ProtoPin"),
    "Schematic": ("gdsfactory.kf", "Schematic"),
    "Section": ("gdsfactory.cross_section", "Section"),
    "SymmetricCrossSection": ("gdsfactory.cross_section", "SymmetricCrossSection"),
    "Technology": ("gdsfactory.pdk", "Technology"),
    "_ANNOTATIONS": ("gdsfactory._params", "_ANNOTATIONS"),
    "_CrossSectionSpec": ("gdsfactory.cross_section", "CrossSectionSpec"),
    "_DEFAULT_TYPES": ("gdsfactory._params", "_DEFAULT_TYPES"),
    "_Default": ("gdsfactory._params", "_Default"),
    "_accepted": ("gdsfactory._realize", "_accepted"),
    "_accepts_radius": ("gdsfactory._routes", "_accepts_radius"),
    "_anchor": ("gdsfactory._routes", "_anchor"),
    "_annotation_type": ("gdsfactory._params", "_annotation_type"),
    "_bend_at": ("gdsfactory._routes", "_bend_at"),
    "_canonical_arguments": ("gdsfactory._params", "_canonical_arguments"),
    "_heading_angle": ("gdsfactory._routes", "_heading_angle"),
    "_leaves_horizontally": ("gdsfactory._routes", "_leaves_horizontally"),
    "_materialize_bends": ("gdsfactory._routes", "_materialize_bends"),
    "_materialize_config": ("gdsfactory._routes", "_materialize_config"),
    "_param": ("gdsfactory._params", "_param"),
    "_param_specs": ("gdsfactory._params", "_param_specs"),
    "_refuse_stale_arguments": ("gdsfactory._params", "_refuse_stale_arguments"),
    "_require_defaults": ("gdsfactory._params", "_require_defaults"),
    "_resolve_materializer": ("gdsfactory._materializer", "_resolve_materializer"),
    "_route_modules": ("gdsfactory._routes", "_route_modules"),
    "_same_profile": ("gdsfactory._routes", "_same_profile"),
    "_simplify_spine": ("gdsfactory._routes", "_simplify_spine"),
    "_stub_value": ("gdsfactory._stub", "stub_value"),
    "_unit": ("gdsfactory._routes", "_unit"),
    "cell": ("gdsfactory._cell", "cell"),
    "cell_with_module_name": ("gdsfactory._cell", "cell_with_module_name"),
    "cleanup": ("gdsfactory._realize", "cleanup"),
    "compact": ("gdsfactory._realize", "compact"),
    "container": ("gdsfactory.component", "container"),
    "expr": ("gdsfactory._expr", "expr"),
    "get_cell": ("gdsfactory.pdk", "get_cell"),
    "get_cells": ("gdsfactory.get_factories", "get_cells"),
    "get_constant": ("gdsfactory.pdk", "get_constant"),
    "get_cross_section": ("gdsfactory.pdk", "get_cross_section"),
    "get_cross_sections": ("gdsfactory.cross_section", "get_cross_sections"),
    "get_layer": ("gdsfactory.pdk", "get_layer"),
    "get_layer_info": ("gdsfactory.pdk", "get_layer_info"),
    "get_layer_name": ("gdsfactory.pdk", "get_layer_name"),
    "get_layer_tuple": ("gdsfactory.pdk", "get_layer_tuple"),
    "get_technology": ("gdsfactory.pdk", "get_technology"),
    "import_gds": ("gdsfactory.read", "import_gds"),
    "import_oas": ("gdsfactory.read", "import_oas"),
    "logger": ("gdsfactory._log", "logger"),
    "materialize_routes": ("gdsfactory._routes", "materialize_routes"),
    "materializer": ("gdsfactory._materializer", "materializer"),
    "model": ("gdsfactory._model", "model"),
    "models": ("gdsfactory._model", "models"),
    "realize": ("gdsfactory._realize", "realize"),
    "route": ("gdsfactory._routes", "route"),
    "route_placements": ("gdsfactory._routes", "route_placements"),
    "route_spine": ("gdsfactory._routes", "route_spine"),
    "schematic_cell": ("gdsfactory._cell", "schematic_cell"),
    "validate": ("gdsfactory._validate", "validate"),
    "vcell": ("gdsfactory._cell", "vcell"),
    "xsection": ("gdsfactory._xsection", "xsection"),
}

__all__ = [
    "Component",
    "CrossSection",
    "Port",
    "Ports",
    "partial",
    "Session",
    "build",
    "builtin_key",
    "boolean",
    "cleanup",
    "compact",
    "merge",
    "select",
    "cell",
    "cell_name",
    "content_key",
    "xsection",
    "definition",
    "definitions",
    "factories_by_tag",
    "get_component",
    "extrude",
    "leaf_of",
    "module_of",
    "materialize_routes",
    "route_placements",
    "model",
    "models",
    "materializer",
    "open_store",
    "read_gds",
    "realize",
    "realize_circuit",
    "get_kfnetlist",
    "get_dschematic",
    "read_circuit",
    "expr",
    "validate",
    "validate_layout_vs_symbol_port_order",
    "rect",
    "qr_matrix",
    "route",
    "route_spine",
    "Spine",
    "simplify",
    "text_freetype",
    "revision",
    "store_path",
    "write_gds",
    "write_oas",
    "klayout_sync",
    # Mirrored gdsfactory surface.
    "AsymmetricCrossSection",
    "ComponentAlongPath",
    "ComponentAllAngle",
    "ComponentBase",
    "Constants",
    "DPin",
    "DiffResult",
    "Instance",
    "LayerDiff",
    "LayerEnum",
    "Path",
    "Technology",
    "Pin",
    "ProtoPin",
    "Schematic",
    "Section",
    "SymmetricCrossSection",
    "add_padding",
    "add_padding_container",
    "add_padding_to_size",
    "add_pins",
    "add_ports",
    "cell_with_module_name",
    "clear_cache",
    "config",
    "container",
    "cross_section",
    "diff",
    "difftest",
    "classify",
    "report",
    "export",
    "functions",
    "get_technology",
    "get_cell",
    "get_cells",
    "get_constant",
    "get_cross_section",
    "get_cross_sections",
    "get_layer",
    "get_layer_info",
    "get_layer_name",
    "get_layer_tuple",
    "get_padding_points",
    "gpdk",
    "grid",
    "grid_with_text",
    "import_gds",
    "import_oas",
    "kcl",
    "kdb",
    "kf",
    "labels",
    "logger",
    "pack",
    "path",
    "port",
    "read",
    "routing",
    "schematic_cell",
    "show",
    "plot",
    "technology",
    "typings",
    "vcell",
    "write_cells",
]

removed("gdsfactory", "Pdk", "declare TECH = gf.Technology(layers=...) instead")
removed("gdsfactory", "get_active_pdk", "use gf.get_technology() inside a build")
removed(
    "gdsfactory",
    "PATH",
    "gdsfactory10 has no global path set; the project and store own their paths ",
)
removed(
    "gdsfactory",
    "Region",
    "gdsfactory10 does not depend on klayout; there is no Region type",
)
removed(
    "gdsfactory",
    "ComponentReference",
    "gdsfactory10's placed reference is `Instance`; the old ComponentReference name is "
    "not carried",
)


def __getattr__(name: str) -> ModuleType | str | int | None:
    # gdsfactory's `gf.components` and its `gf.c` alias.
    # Lazy: importing the library builds cells whose default arguments are
    # cells, which needs a store.
    if name in ("components", "c"):
        import importlib

        module = importlib.import_module("gdsfactory.components")
        globals()["components"] = module
        return module
    # The process state a module rebinds is read from that module, not copied
    # here at import.
    if name == "_STORE_PATH":
        from gdsfactory import _session

        return _session._store_path()
    if name == "_PROJECT_ROOT":
        from gdsfactory import _session

        return _session._PROJECT_ROOT
    if name == "_generation":
        from gdsfactory import _fingerprints

        return _fingerprints._generation
    module_name = _MODULES.get(name)
    if module_name is not None:
        import importlib

        module = importlib.import_module(module_name)
        globals()[name] = module
        return module
    target = _EXPORTS.get(name)
    if target is not None:
        import importlib

        module_name, attribute = target
        module = importlib.import_module(module_name)
        value = getattr(module, attribute)
        globals()[name] = value
        return value
    return module_getattr(__name__, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | set(_MODULES) | set(__all__))


from gdsfactory import _context as _context
