#!/usr/bin/env python3
"""Write the mirror disposition ledger, `mirror.toml`.

Run in the root environment (`just ledger-mirror`). It takes the authoritative
required surface from `gdsf-mirror required` (the same parse `just mirror-check`
uses), imports the gdsfactory10 tree, and gives **every** required name exactly one
status:

- **fully-ported** — implemented, every gdsfactory9 parameter accepted under its
  own name;
- **semi-ported** — implemented, but some gdsfactory9 arguments are
  `pending`, `removed`, `review`, or redirected by an `@mirrors` alternative;
- **pending** — a live `@stub`; gdsfactory10 means to build it, it is not built;
- **review** — a live `@stub` whose port needs a maintainer's decision: the
  subsystem is deferred, a dependency is missing, or the model has to be
  chosen. The work is named in the note, but gdsfactory10 does not build it on its own;
- **removed-with-alternative** — gdsfactory10 does not carry it, and the refusal
  names a replacement (the refused kfactory/klayout namespaces);
- **removed** — gdsfactory10 does not carry it, and there is no replacement.

There is no default and no `skipped`: a name is never left unclassified. A name's note is the script's hand-kept map for a pending
stub, the removal message for a removed name, the structured parameter gaps for
a semi-ported callable, or the first docstring line otherwise.
"""

import collections
import importlib
import inspect
import json
import os
import pkgutil
import re
import subprocess
import sys
import tomllib
from typing import get_args

import gdsfactory as gf
import gdsfactory._removed
import gdsfactory._stub
from gdsfactory._migration import MirrorCategory

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The gdsfactory9 oracle locator lives in `upstream/`.
sys.path.insert(0, os.path.join(ROOT, "upstream"))

import upstream

OUT = os.path.join(ROOT, "mirror.toml")

# module -> (decision, note). Only the note is used: the status is derived.
# The note is the reason a module's stubs are in **review**: what a port would
# need, and why gdsfactory10 does not build it on its own.
REVIEW_NOTES = {
    "gdsfactory9": (
        "skip",
        "the root mirror surface; `Region` is a klayout type, a stub",
    ),
    "gdsfactory._cell": (
        "skip",
        "the extra names are gdsfactory9 internals; `gdsfactory.cell` is the public surface",
    ),
    "gdsfactory._deprecation": ("skip", "gdsfactory10 has no deprecation shim"),
    "gdsfactory._kcl": (
        "skip",
        "gdsfactory10's store and `Session` replace the layout cache",
    ),
    "gdsfactory.add_padding": ("skip", "needs a `Component` padding operation"),
    "gdsfactory.add_pins": (
        "skip",
        "pin markers and logical pins via Component.add_pin",
    ),
    "gdsfactory.add_ports": ("skip", "needs ports read from GDS markers or labels"),
    "gdsfactory.boolean": ("skip", "needs the reference shapes of a boolean"),
    "gdsfactory.component": (
        "skip",
        "needs `Component` API additions; `boolean_and`/… are `gdsfactory.boolean`/`gdsfactory.merge`",
    ),
    "gdsfactory.component_layout": (
        "skip",
        "point rotate/reflect; `parse_move`/`parse_coordinate` live in `gdsf-picyml`",
    ),
    "gdsfactory.cli": (
        "skip",
        "gdsfactory10 has its own CLI; gdsfactory9's click commands are not mirrored",
    ),
    "gdsfactory.cross_section": (
        "skip",
        "the `Transition` model and `cross_section`/`with_width` need the kfactory profile "
        "builders; the presets need a layer source, and gdsfactory10 has no PDK",
    ),
    "gdsfactory.cross_section.base": (
        "skip",
        "needs a transition model; `CrossSection` is Rust",
    ),
    "gdsfactory.cross_section.heater": (
        "skip",
        "project cross-sections (the demo's `xsections`)",
    ),
    "gdsfactory.cross_section.pn_junction": (
        "skip",
        "project cross-sections (the demo's `xsections`)",
    ),
    "gdsfactory.cross_section.presets": (
        "skip",
        "project cross-sections (the demo's `xsections`)",
    ),
    "gdsfactory.cross_section.utils": (
        "skip",
        "`xsection` moves here later; `with_width`/`get_cross_sections` later",
    ),
    "gdsfactory.difftest": (
        "skip",
        "the parity tests compare; the types are gdsfactory10-side",
    ),
    "gdsfactory.difftest_git": ("skip", "a git diff driver, tooling"),
    "gdsfactory.export": ("skip", "export is not built"),
    "gdsfactory.export.to_3d": ("skip", "`gdsf-3d`"),
    "gdsfactory.export.to_gerber": ("skip", "gerber export is not built"),
    "gdsfactory.export.to_np": ("skip", "numpy export is not built"),
    "gdsfactory.export.to_stl": ("skip", "STL needs a 3D mesh"),
    "gdsfactory.export.to_svg": ("skip", "the symbol library renders SVG"),
    "gdsfactory.functions": (
        "skip",
        "geometry/utility helpers; `area` is `Component.area`",
    ),
    "gdsfactory.get_factories": ("skip", "the scanner is `gdsf-scan`/`gdsf-project`"),
    "gdsfactory.generic_tech.klayout": (
        "skip",
        "the KLayout DRC/LVS runners need the klayout Python module",
    ),
    "gdsfactory.get_netlist": (
        "skip",
        "the circuit model is Rust; a netlist projection later",
    ),
    "gdsfactory.gpdk": ("skip", "the project's layers and layer stack"),
    "gdsfactory.gpdk.get_klayout_pyxs": ("skip", "KLayout"),
    "gdsfactory.gpdk.layer_map": ("skip", "the project's layers"),
    "gdsfactory.gpdk.layer_stack": ("skip", "`gdsf-layerstack` and the project"),
    "gdsfactory.gpdk.simulation_settings": (
        "skip",
        "simulation settings are project data",
    ),
    "gdsfactory.grid": ("skip", "`grid`/`grid_with_text` are not ported"),
    "gdsfactory.install": ("skip", "KLayout installers"),
    "gdsfactory.kf": ("intended", "the refused kfactory namespace: a stub by design"),
    "gdsfactory.labels": ("skip", "labels are in the model; the helpers are not built"),
    "gdsfactory.labels.add_label_yaml": (
        "skip",
        "labels are in the model; the helpers are not",
    ),
    "gdsfactory.labels.add_labels": (
        "skip",
        "labels are in the model; the helpers are not",
    ),
    "gdsfactory.labels.ehva": ("skip", "labels are in the model; the helpers are not"),
    "gdsfactory.labels.write_labels": (
        "skip",
        "labels are in the model; the helpers are not",
    ),
    "gdsfactory.labels.write_test_manifest": (
        "skip",
        "labels are in the model; the helpers are not",
    ),
    "gdsfactory.name": ("skip", "gdsfactory10's name conventions differ by design"),
    "gdsfactory.pack": ("skip", "packing is not ported (rectpack)"),
    "gdsfactory.path": (
        "skip",
        "needs a `Path` model; `extrude`/`simplify`/`transition_adiabatic` are Rust",
    ),
    "gdsfactory.pdk": ("skip", "no PDK registry"),
    "gdsfactory.port": (
        "skip",
        "read-only ports: the type selectors, the renamers and the constructors that need a port type, a layer or `with_width` are out of scope",
    ),
    "gdsfactory.read": (
        "skip",
        "the `.pic.yml` importer is Rust; the extra readers are later",
    ),
    "gdsfactory.read.from_gdspaths": ("skip", "reading a directory of GDS is later"),
    "gdsfactory.read.from_np": ("skip", "numpy/pixel import is later"),
    "gdsfactory.read.from_updk": ("skip", "updk import is later"),
    "gdsfactory.read.from_yaml": (
        "skip",
        "the `.pic.yml` importer is Rust; the sample components live in the "
        "demo's `circuits/` as `.pic.yml` files",
    ),
    "gdsfactory.read.from_yaml_gen": ("skip", "yaml-to-code is later"),
    "gdsfactory.read.from_yaml_template": ("skip", "yaml templates are later"),
    "gdsfactory.read.import_gds": (
        "skip",
        "`gdsfactory.read_gds` is the reader; the variants are later",
    ),
    "gdsfactory.routing": (
        "skip",
        "the all-angle/astar/sbend/dubins/sharp routers are deferred",
    ),
    "gdsfactory.routing.add_electrical_pads_shortest": (
        "skip",
        "needs the routing operations",
    ),
    "gdsfactory.routing.add_electrical_pads_top": (
        "skip",
        "needs the routing operations",
    ),
    "gdsfactory.routing.add_electrical_pads_top_dc": (
        "skip",
        "needs the routing operations",
    ),
    "gdsfactory.routing.add_pads": ("skip", "needs the routing operations"),
    "gdsfactory.routing.auto_taper": ("skip", "needs an auto-taper"),
    "gdsfactory.routing.factories": ("skip", "routing strategy factories"),
    "gdsfactory.routing.resolve_pins": ("skip", "needs pins"),
    "gdsfactory.routing.route_astar": ("skip", "the astar router is deferred"),
    "gdsfactory.routing.route_bundle_all_angle": (
        "skip",
        "the all-angle router is deferred",
    ),
    "gdsfactory.routing.route_bundle_sbend": ("skip", "the sbend router is deferred"),
    "gdsfactory.routing.route_bundle": (
        "skip",
        "`TOLERANCE`/`OpticalManhattanRoute` are gdsfactory9 internals",
    ),
    "gdsfactory.routing.route_dubins": ("skip", "the dubins router is deferred"),
    "gdsfactory.routing.route_sharp": ("skip", "the sharp router is deferred"),
    "gdsfactory.routing.route_single_sbend": ("skip", "the sbend router is deferred"),
    "gdsfactory.routing.route_south": ("skip", "needs the routing operations"),
    "gdsfactory.routing.sort_ports": ("skip", "needs a port sort/rename model"),
    "gdsfactory.routing.utils": ("skip", "helpers for the deferred routers"),
    "gdsfactory.routing.validation": ("skip", "routing validation is later"),
    "gdsfactory.schematic": ("skip", "the circuit model is Rust"),
    "gdsfactory.serialization": ("skip", "the canonical JSON param form is Rust"),
    "gdsfactory.snap": ("skip", "grid checks; `gdsfactory.snap` is the Rust rounder"),
    "gdsfactory.symbols": ("skip", "the SVG symbol library is Rust-side"),
    "gdsfactory.technology": (
        "skip",
        "the layer-stack/model classes live in the `gdsf-layerstack`/`gdsf-layerprops` Rust crates",
    ),
    "gdsfactory.technology.color_utils": ("skip", "`gdsf-layerprops`"),
    "gdsfactory.technology.klayout_tech": (
        "skip",
        "`KLayoutTechnology` needs the KLayout Python package",
    ),
    "gdsfactory.technology.layer_map": (
        "skip",
        "`lyp_to_dataclass` needs KLayout's `.lyp` reader",
    ),
    "gdsfactory.technology.layer_stack": (
        "skip",
        "`get_component_with_derived_layers` needs a Rust layer/polygon read API",
    ),
    "gdsfactory.technology.layer_views": (
        "skip",
        "`test_load_lyp` needs the KLayout `.lyp` reader",
    ),
    "gdsfactory.technology.processes": ("skip", "the process schema is project data"),
    "gdsfactory.technology.variation": ("skip", "`gdsf-layerstack` variation"),
    "gdsfactory.technology.xml_utils": ("skip", "xml helpers, tooling"),
    "gdsfactory.technology.yaml_utils": (
        "skip",
        "PyYAML is outside numpy; the Rust layer-stack crate owns the YAML",
    ),
    "gdsfactory.utils": ("skip", "kfactory/KLayout conversions"),
    "gdsfactory.watch": ("skip", "a host application's project watcher"),
    "gdsfactory.write_cells": ("skip", "KLayout code generation"),
}

DECISION_NUMBERS = (
    "0006",
    "0018",
    "0029",
    "0039",
    "0042",
    "0068",
    "0070",
    "0084",
    "0097",
    "0109",
    "0127",
    "0128",
    "0156",
)


def link_notes(note: str) -> str:
    for number in DECISION_NUMBERS:
        note = note.replace(f"[{number}]", f"decision {number}")
    return note


def gdsfactory_root() -> str:
    """The gdsfactory9 package tree, from the gdsfactory9 environment.

    Read by path, never imported: the local package is also `gdsfactory`.
    """
    return str(upstream.root())


def required_names() -> list[tuple[str, str]]:
    """Every required `(module, name)` from the checker's own parse."""
    out = subprocess.run(
        [
            "cargo",
            "run",
            "-q",
            "-p",
            "gdsf-mirror",
            "--",
            "required",
            gdsfactory_root(),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    names = []
    for line in out.splitlines():
        if not line.strip():
            continue
        module, _, name = line.partition("\t")
        names.append((module, name))
    return names


def load_tree() -> None:
    """Import every gdsfactory10 module, so the runtime declarations are registered."""
    for info in pkgutil.walk_packages(gf.__path__, "gdsfactory."):
        if info.name == "gdsfactory.__main__":
            continue
        try:
            importlib.import_module(info.name)
        except Exception:
            pass


def stub_record(obj: object) -> gf._stub.StubRecord | None:
    """The stub record for an object, by identity, even across re-exports."""
    if not getattr(obj, "__gdsf_stub__", False):
        return None
    key = getattr(obj, "_gdsf_name", None)
    if key is None:
        key = f"{obj.__module__}.{obj.__qualname__}"
    return gf._stub.registry().get(key)


def kind_of(obj: object, record: gf._stub.StubRecord | None) -> str:
    """`class`, `function` or `value`."""
    if record is not None:
        return record.kind
    if isinstance(obj, type):
        return "class"
    if inspect.isfunction(obj) or inspect.ismethod(obj) or callable(obj):
        return "function"
    return "value"


def review_note(module: str, record: gf._stub.StubRecord) -> str:
    """The review note for a stub: the most specific module note, or its reason."""
    for key in sorted(REVIEW_NOTES, key=len, reverse=True):
        if module == key or (key != "gdsfactory" and module.startswith(key + ".")):
            note = REVIEW_NOTES[key][1]
            if note:
                return note
    return record.reason


BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def toml_key(key: str) -> str:
    return key if BARE_KEY_RE.match(key) else json.dumps(key, ensure_ascii=False)


def toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def toml_list(items: list[str]) -> str:
    return "[" + ", ".join(toml_str(item) for item in items) + "]"


def classify(
    module: str,
    name: str,
    removed: dict[tuple[str, str], str],
    module_obj: object,
) -> dict[str, object]:
    """The structured ledger entry for one required name."""
    message = removed.get((module, name))
    if message is not None:
        return {"kind": "-", "status": "removed", "note": link_notes(message)}
    try:
        obj = getattr(module_obj, name)
    except BaseException:
        note = link_notes(REVIEW_NOTES.get(module, ("", ""))[1])
        entry: dict[str, object] = {"kind": "value", "status": "review"}
        if note:
            entry["note"] = note
        return entry
    record = stub_record(obj)
    if record is not None:
        owner = getattr(obj, "__module__", type(obj).__module__)
        if record.reason.startswith("refused") or owner in (
            "gdsfactory.kf",
            "gdsfactory.kdb",
            "gdsfactory.kcl",
        ):
            return {
                "kind": record.kind,
                "status": "removed-with-alternative",
                "note": "gdsfactory10 does not depend on kfactory/klayout; use the gdsfactory10 types instead",
            }
        note = review_note(module, record)
        if note in ("", "needs: port"):
            note = "needs a porting decision"
        return {"kind": record.kind, "status": "review", "note": link_notes(note)}
    declaration = getattr(obj, "__gdsf_mirrors__", None)
    if declaration and (
        declaration["pending"]
        or declaration["alternative"]
        or declaration["removed"]
        or declaration["review"]
        or declaration.get("type_divergence")
    ):
        entry = {"kind": kind_of(obj, record), "status": "semi-ported"}
        if declaration["alternative"]:
            entry["alternative"] = dict(declaration["alternative"])
        if declaration["pending"]:
            entry["pending"] = list(declaration["pending"])
        if declaration["removed"]:
            entry["removed"] = {
                key: link_notes(reason)
                for key, reason in declaration["removed"].items()
            }
        if declaration["review"]:
            raw_review = declaration["review"]
            if isinstance(raw_review, dict) and any(raw_review.values()):
                entry["review"] = {
                    key: link_notes(note) for key, note in raw_review.items()
                }
            else:
                entry["review"] = list(raw_review)
        if declaration.get("type_divergence"):
            entry["type_divergence"] = {
                key: link_notes(reason)
                for key, reason in declaration["type_divergence"].items()
            }
        return entry
    # Cell wrappers and implementations do not use @mirrors' keyword
    # filter. A removed parameter can instead reject the call in the body.
    if inspect.isfunction(obj) and module.startswith(
        ("gdsfactory.components.", "gdsfactory.component_functions.")
    ):
        refused = {
            param.name: marker.detail
            for param in inspect.signature(obj).parameters.values()
            for marker in get_args(param.annotation)[1:]
            if isinstance(marker, MirrorCategory) and marker.category == "removed"
        }
        if refused:
            return {"kind": "function", "status": "semi-ported", "removed": refused}
    doc = (getattr(obj, "__doc__", None) or "").strip().splitlines()
    entry = {"kind": kind_of(obj, record), "status": "fully-ported"}
    if doc:
        entry["note"] = link_notes(doc[0])
    return entry


def main() -> None:
    load_tree()
    names = required_names()

    entries: list[tuple[str, dict[str, object]]] = []
    for module, name in names:
        module_obj = importlib.import_module(module)
        # Re-read the registry: importing a module can register a `removed`
        # name (nested modules `load_tree` may not have reached).
        entry = classify(module, name, gf._removed.registry(), module_obj)
        entries.append((f"{module}.{name}", entry))

    entries.sort(key=lambda item: item[0])
    counts = collections.Counter(entry["status"] for _, entry in entries)
    total = len(entries)
    lines = [
        "# Mirror disposition ledger: every public name of gdsfactory9 and its",
        "# disposition here.",
        "#",
        "# Generated by `just ledger-mirror` (`scripts/ledger_mirror.py`) from the",
        "# checker's own required surface; do not edit by hand. Edit the code's",
        "# `@stub`/`@mirrors`/`removed` declarations or `REVIEW_NOTES` in the script.",
        "#",
        "# Statuses (one per name, never skipped):",
        "#   fully-ported              implemented, every gdsfactory9 parameter accepted",
        "#   semi-ported               implemented, with declared parameter gaps/renames",
        "#   pending                   a live @stub gdsfactory10 means to build",
        "#   review                    a live @stub waiting on a maintainer's decision",
        "#   removed-with-alternative  not carried; the note names a replacement",
        "#   removed                   not carried; no replacement",
        "",
        "[counts]",
        f"total = {total}",
        f"fully_ported = {counts['fully-ported']}",
        f"semi_ported = {counts['semi-ported']}",
        f"pending = {counts['pending']}",
        f"review = {counts['review']}",
        f"removed_with_alternative = {counts['removed-with-alternative']}",
        f"removed = {counts['removed']}",
        "",
    ]

    for fqname, entry in entries:
        table = f"names.{toml_str(fqname)}"
        lines.append(f"[{table}]")
        lines.append(f"kind = {toml_str(str(entry['kind']))}")
        lines.append(f"status = {toml_str(str(entry['status']))}")
        if "note" in entry:
            lines.append(f"note = {toml_str(str(entry['note']))}")
        if "pending" in entry:
            lines.append(f"pending = {toml_list(entry['pending'])}")
        if "review" in entry:
            if isinstance(entry["review"], dict):
                lines.append("")
                lines.append(f"[{table}.review]")
                for key, reason in entry["review"].items():
                    lines.append(f"{toml_key(key)} = {toml_str(reason)}")
            else:
                lines.append(f"review = {toml_list(entry['review'])}")
        if "type_divergence" in entry:
            lines.append("")
            lines.append(f"[{table}.type_divergence]")
            for key, reason in entry["type_divergence"].items():
                lines.append(f"{toml_key(key)} = {toml_str(reason)}")
        if "alternative" in entry:
            lines.append("")
            lines.append(f"[{table}.alternative]")
            for key, value in entry["alternative"].items():
                lines.append(f"{toml_key(key)} = {toml_str(value)}")
        if "removed" in entry:
            lines.append("")
            lines.append(f"[{table}.removed]")
            for key, reason in entry["removed"].items():
                lines.append(f"{toml_key(key)} = {toml_str(reason)}")
        lines.append("")

    content = "\n".join(lines).rstrip() + "\n"
    # Verify the emitted TOML parses cleanly before writing.
    tomllib.loads(content)

    with open(OUT, "w", encoding="utf-8") as handle:
        handle.write(content)
    print(
        f"wrote mirror.toml: {total} names — "
        f"{counts['fully-ported']} fully-ported, {counts['semi-ported']} semi-ported, "
        f"{counts['pending']} pending, {counts['review']} review, "
        f"{counts['removed-with-alternative']} removed-with-alternative, "
        f"{counts['removed']} removed"
    )


if __name__ == "__main__":
    main()
