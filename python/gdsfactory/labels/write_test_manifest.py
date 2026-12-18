"""gdsfactory10's mirror of gdsfactory9's ``labels/write_test_manifest.py``.

gdsfactory9 walks the KLayout instances and reads each child cell's `info` and
ports. gdsfactory10 reads the Rust `kfnetlist` instances (name, component, settings)
and the parent's references, so `info`/`ports` columns are empty.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Iterable, Sequence

    from gdsfactory._gdsf import Component


import csv
import json

from gdsfactory._migration import mirrors

__all__ = ["write_test_manifest"]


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

    Re-modeled: the rows come from the Rust `kfnetlist` (so `info`/`ports` are
    empty and there is no `doe` filter), with the instance `x`/`y` from the
    parent's references.

    Args:
        component: the component to write the test manifest for.
        csvpath: the path to the CSV file to write.
        search_strings: the search_strings of the cells to include in the test manifest. If None, all cells one level below top cell are included.
        parameters: the parameters to include in the test manifest as columns.
        warn_if_missing: if True, warn if a parameter is missing from a cell's info dictionary.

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
                    "{}",
                    json.dumps(settings),
                ]
                + values
            )
