"""gdsfactory10: a minimal Python SDK over the Rust gdsfactory10 model.

Author layouts in Python; the geometry lands in one shared Rust model and
store. `@cell`, `@xsection` and `@materializer` declare *factories*: each
declaration registers a revision in the store without running the body. A call looks the result up -- the stored artifact whose recorded
inputs are the revisions this process declared -- and only on a miss runs the
body; everything a top-level call builds is published in one write.

Every length is in **microns**; the Rust model stores database units and the
extension converts at the boundary, snapping to the store's grid.

    import gdsfactory10

    @gdsf.cell
    def straight(length=1.0, width=0.5):
        c = gdsf.Component("straight")
        c.add_rectangle((1, 0), 0, -width / 2, length, width / 2)
        xs = gdsf.rect((1, 0), width)
        c.add_port("o1", 0, 0, 180, xs)
        c.add_port("o2", length, 0, 0, xs)
        return c

    bend = straight(length=2.0)
    gdsf.write_gds([bend], "out.gds")
"""

from __future__ import annotations

# Every import below is a re-export: the root holds no implementation.
# ruff: noqa: F401

from functools import partial  # gdsfactory's `gf.partial`
from typing import Any

# The import hook goes in first, so every project module loaded after it records
# the source it ran.
from . import _fingerprints  # noqa: F401
from . import _gdsf
from . import _model
from ._model import model, models
from ._gdsf import (
    builtin_cross_section as _builtin_cross_section,
    Component,
    CrossSection,
    Instance,
    Port,
    Ports,
    Session,
    builtin_key,
    boolean,
    merge,
    cell_name,
    content_key,
    klayout_sync as _klayout_sync,
    leaf_of,
    module_of,
    parse_cell_name,
    qr_matrix,
    read_gds,
    read_top_cell,
    rect,
    render_png as _render_png,
    simplify,
    snap as _snap,
    text_freetype,
    validate_layout_vs_symbol_port_order as _validate_layout_vs_symbol_port_order,
    write_gds as _write_gds,
)
from ._migration import GdsfDivergenceWarning, mirrors
from ._removed import MigrationError, module_getattr, removed
from ._version import __version__

# The gdsfactory surface this package mirrors: each name is
# re-exported from its mirror module, so `gdsf.<name>` sits where gdsfactory's
# does. `components`/`component_functions`/`c` are the SDK's own library now, resolved lazily by `__getattr__` below; only `samples/`
# remains a declared exception.
from . import (  # noqa: F401
    add_pins,
    add_ports,
    config,
    cross_section,
    export,
    functions,
    gpdk,
    labels,
    path,
    port,
    read,
    routing,
    technology,
    typings,
    write_cells,
)
from . import kdb, kf
from ._cell import cell_with_module_name, schematic_cell, vcell
from .config import CONF
from ._kcl import clear_cache
from ._stub import stub_value as _stub_value
from .add_padding import (
    add_padding,
    add_padding_container,
    add_padding_to_size,
    get_padding_points,
)
from .component import ComponentAllAngle, ComponentBase, container
from .cross_section import (
    AsymmetricCrossSection,
    # gdsfactory 9's carriers, kept for compatibility.
    ComponentAlongPath,
    # Private: `CrossSectionSpec` lives at `gdsf.cross_section` /
    # `gdsf.typings`, as it does in gdsfactory, and is not a top-level export.
    CrossSectionSpec as _CrossSectionSpec,
    Section,
    SymmetricCrossSection,
    get_cross_sections,
)
from .difftest import DiffResult, LayerDiff, classify, diff, difftest, report
from .get_factories import get_cells
from .grid import grid, grid_with_text
from .kf import (
    Constants,
    DPin,
    LayerEnum,
    ProtoPin,
    Schematic,
)
from .kf import DPin as Pin  # gdsfactory's `gf.Pin` is `gf.DPin`, one object
from .pack import pack
from .path import Path
from .pdk import (
    Pdk,
    get_active_pdk,
    get_cell,
    get_constant,
    get_cross_section,
    get_layer,
    get_layer_info,
    get_layer_name,
    get_layer_tuple,
)
from .read import import_gds, import_oas

# The implementation lives in one-concern private modules, each importing only
# the ones below it; the root binds their names.
#
from ._fingerprints import (  # noqa: F401
    _closure_text,
    _code_changes,
    _code_index,
    _code_text,
    _compiled,
    _declare_code,
    _declared_files,
    _digest,
    _ENVIRONMENT,
    _environment_paths,
    _exec_module,
    _executed,
    _file_fingerprint,
    _fingerprint,
    _fingerprint_root,
    _fingerprint_root_of,
    _FOREIGN,
    _forget_fingerprints,
    _forked_child,
    _get_code,
    _global_values,
    _IGNORED_DIRS,
    _import_root,
    _import_roots,
    _in_project,
    _is_environment,
    _live_runs,
    _loaded_by_module,
    _loaded_code,
    _local,
    _module_file,
    _next_generation,
    _PROCESS,
    _process_started_ns,
    _project_file,
    _purged,
    _pytest_loaded,
    _ran_the_files,
    _record_loaded,
    _refresh_project,
    _refuse_if_reloaded,
    _refuse_if_stale,
    _same_definitions,
    _snapshot,
    _source_exec_module,
    _source_file,
    _source_get_code,
    _source_line,
    _UNFINGERPRINTABLE,
    _verify_frames,
    _windows_process_started_ns,
)
from ._session import (  # noqa: F401
    _build,
    _consume,
    _default_store_path,
    _flush,
    _frames,
    _install_declared_dbu,
    _observe,
    _observed,
    _project_root,
    _project_root_of,
    _recheck_observed,
    _relative_source,
    _require_session,
    _store,
    build,
    definition,
    definitions,
    factories_by_tag,
    open_store,
    revision,
    store_path,
)
from ._params import (  # noqa: F401
    _annotation_type,
    _ANNOTATIONS,
    _canonical_arguments,
    _Default,
    _DEFAULT_TYPES,
    _param,
    _param_specs,
    _refuse_stale_arguments,
    _require_defaults,
    Range,
)
from ._resolve import (  # noqa: F401
    _as_cross_section,
    _cross_section_ref,
    _cross_section_reference,
    _rehydrate,
    _resolve_cell_name,
    _resolve_component_reference,
    _resolve_cross_section,
    _resolve_cross_section_name,
    _resolve_pcell,
    _rust_extrude,
    extrude,
    get_component,
)
from ._cell import (  # noqa: F401
    cell,
)
from ._xsection import (  # noqa: F401
    xsection,
)
from ._materializer import (  # noqa: F401
    _resolve_materializer,
    ConfiguredMaterializer,
    materializer,
)
from ._routes import (  # noqa: F401
    _accepts_radius,
    _anchor,
    _bend_at,
    _heading_angle,
    _leaves_horizontally,
    _materialize_bends,
    _materialize_config,
    _route_modules,
    _same_profile,
    _simplify_spine,
    _unit,
    materialize_routes,
    route,
    route_placements,
    route_spine,
)
from ._realize import (  # noqa: F401
    _accepted,
    cleanup,
    compact,
    realize,
)
from ._write import (  # noqa: F401
    _is_oasis_name,
    _warn_oasis_through_gds,
    _write_layout,
    write_gds,
    write_oas,
)
from ._show import (  # noqa: F401
    _app_show_realization,
    _DisplayPng,
    _json_document,
    _mcp_tool_call,
    _Png,
    _show_gdsf,
    _show_matplotlib,
    _show_standalone,
    _stored_cell_name,
    _tool_error_message,
    _viewer_binary,
    klayout_sync,
    plot,
    show,
)
from ._circuit import (  # noqa: F401
    get_dschematic,
    get_kfnetlist,
    read_circuit,
    realize_circuit,
    validate_layout_vs_symbol_port_order,
)
from ._component import (  # noqa: F401
    _bases,
    _component_add_port,
    _component_base,
    _component_fill,
    _component_plot,
    _component_read,
    _component_show,
    _component_to_3d,
    _component_to_dict,
    _component_vinsts,
    _component_write,
    _component_write_gds,
    _component_write_oas,
    _is_spec,
    _rust_add_port,
    _rust_fill,
    _rust_to_dict,
    VirtualInstance,
)
from ._kcl import kcl  # noqa: F401
from ._log import logger  # noqa: F401

# `Region = kdb.Region` in gdsfactory; klayout is gone, so it is a removed
# name below.


__all__ = [
    "Component",
    "CrossSection",
    "Port",
    "Ports",
    "Range",
    "partial",
    "Session",
    "build",
    "builtin_key",
    "boolean",
    "cleanup",
    "compact",
    "merge",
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
    "Pdk",
    "Pin",
    "ProtoPin",
    "Region",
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
    "get_active_pdk",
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



# gdsfactory's `gf.snap` is the module, not a rounder; expose the mirror, and
# keep the rounder as `_snap` above.
from . import snap  # noqa: E402,F401

# gdsfactory's `gf.PATH` is its fixed paths; gdsf has none, so reaching it
# raises `MigrationError` rather than handing back a stub. `gf.CONF` is the exception — a permissive compatibility namespace
# imported above ([gdsfactory.config]).
removed(
    "gdsfactory",
    "PATH",
    "gdsfactory10 has no global path set; the project and store own their paths "
    "",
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


def __getattr__(name: str) -> Any:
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
    return module_getattr(__name__, name)


# The SDK's fallback bend-and-straight materializer, which `_materializers`
# registers with the extension when it is imported.
#
from gdsfactory._materializers import bends_and_straights as _bends_and_straights  # noqa: E402,F401
from gdsfactory._materializers import Spine  # noqa: E402,F401

# The build context is derived in `_context`; importing it hands the extension
# its provider.
#
from gdsfactory import _context  # noqa: E402,F401
