"""gdsfactory10's mirror of gdsfactory9's ``labels/write_test_manifest.py``.

gdsfactory10 takes the instance list and settings from the Rust `kfnetlist`
and the positions and ports from the parent's placed references.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Iterable, Sequence

    from gdsfactory._gdsf import Component, Instance


import csv
import json

from gdsfactory._migration import mirrors

__all__ = ["write_test_manifest"]


def _placed_ports(reference: Instance) -> dict[str, dict[str, object]]:
    """Serialize in the parent frame, keeping every array element."""
    from gdsfactory.port import to_dict

    ports = reference.ports
    columns, rows, _, _ = reference.array
    if columns <= 1 and rows <= 1:
        return {p.name: to_dict(p) for p in ports}

    # Iteration repeats each child's port names. Use the same one-based
    # row and column suffix as an array terminal in the circuit.
    result = {}
    for name in dict.fromkeys(p.name for p in ports):
        for column in range(columns):
            for row in range(rows):
                key = f"{name}_{row + 1}_{column + 1}"
                result[key] = {**to_dict(ports[name, column, row]), "name": key}
    return result


@mirrors("gdsfactory.labels.write_test_manifest.write_test_manifest")
def write_test_manifest(
    component: Component,
    csvpath: str | Path,
    search_strings: Iterable[str] | None = None,
    parameters: Sequence[str] = (
        "doe",
        "analysis",
        "analysis_parameters",
        "measurement",
        "measurement_parameters",
        "ports_optical",
        "ports_electrical",
    ),
    warn_if_missing: bool = True,
) -> None:
    """Write a CSV test manifest for a component, as gdsfactory9's.

    Each row corresponds to a `kfnetlist` instance. The bounding box centre
    (`x`, `y`), port centres and widths are in microns in the parent layout.
    The `ports` column is a JSON object keyed by port name. Arrays use
    `name_row_column` with one-based indices. An instance without a placed
    reference has blank coordinates and an empty port map.

    The `info` column remains an empty JSON object. Rows are unfiltered.

    Args:
        component: the component to write the test manifest for.
        csvpath: the path to the CSV file to write.
        search_strings: accepted for compatibility. Does not filter the instance rows.
        parameters: settings to include as additional columns.
        warn_if_missing: if True, report missing settings.

    Returns:
        None.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.labels.write_test_manifest import write_test_manifest

        c = gf.components.mzi()
        csv = pathlib.Path("manifest.csv")
        write_test_manifest(c, csv, warn_if_missing=False)
        csv.exists()
        ```
    """
    parameters = list(parameters)
    netlist = component.get_kfnetlist()
    instances = netlist.get("instances", {})
    references = dict(component.insts)

    with open(csvpath, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cell", "x", "y", "info", "ports", "settings"] + parameters)
        for name, instance in instances.items():
            reference = references.get(name)
            x = reference.x if reference is not None else ""
            y = reference.y if reference is not None else ""
            settings = (
                instance.get("settings", {}) if isinstance(instance, dict) else {}
            )
            values = [settings.get(key, "") for key in parameters]
            if warn_if_missing:
                for key in parameters:
                    if key not in settings:
                        print(f"Warning: {key!r} missing from {name!r}")
            writer.writerow(
                [
                    instance.get("component", "") if isinstance(instance, dict) else "",
                    x,
                    y,
                    "{}",
                    json.dumps(
                        _placed_ports(reference) if reference is not None else {}
                    ),
                    json.dumps(settings),
                ]
                + values
            )
