"""gdsfactory10's mirror of gdsfactory9's ``labels/write_labels.py``.

gdsfactory9 reads labels with KLayout; gdsfactory10 reads the component's own text
elements through the Rust `Component.labels()`.
"""

from __future__ import annotations

import csv
import pathlib
from collections.abc import Iterator
from typing import TYPE_CHECKING

from gdsfactory._migration import mirrors

if TYPE_CHECKING:
    import collections.abc
    from collections.abc import Iterable
    from pathlib import Path

    import gdsfactory.typings as gt
    from gdsfactory.typings import LayerSpec, PathType


__all__ = ["find_labels", "write_labels"]


def _collect(
    gdspath: str | pathlib.Path,
    layer_label: gt.LayerSpec,
    prefixes: collections.abc.Iterable[str],
) -> Iterator[tuple[str, float, float, float]]:
    filters = tuple(prefixes)
    from gdsfactory._gdsf import read_gds
    from gdsfactory.pdk import get_layer_tuple

    layer = get_layer_tuple(layer_label)
    for component in read_gds(str(gdspath)):
        for text, x, y, layer_number, datatype in component.labels():
            if (layer_number, datatype) != tuple(layer):
                continue
            if filters and not any(text.startswith(prefix) for prefix in filters):
                continue
            yield text, x, y, 0.0


@mirrors("gdsfactory.labels.write_labels.find_labels")
def find_labels(
    gdspath: PathType,
    layer_label: LayerSpec = (66, 0),
    prefixes: Iterable[str] = ("opt-", "elec-"),
) -> Iterator[tuple[str, float, float, float]]:
    """An iterator of `(text, x, y, angle)` labels, as gdsfactory9's.

    Re-modeled: `layer_label` is a `(layer, datatype)` pair, and the angle is
    always 0 (gdsfactory10 labels carry no rotation).

    Args:
        gdspath: for the gds.
        layer_label: for the labels.
        prefixes: prefixes to extract labels.

    Returns:
        string: for the label. x: x position (um). y: y position (um). angle: in degrees.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.labels.write_labels import find_labels

        c = gf.Component("labeled")
        c << gf.components.straight(length=10)
        c.add_label(text="opt-in", position=(0, 0), layer=(66, 0))
        gf.write_gds([c], "labeled.gds")
        list(find_labels("labeled.gds", layer_label=(66, 0)))
        ```
    """
    return _collect(gdspath, layer_label, prefixes)


@mirrors("gdsfactory.labels.write_labels.write_labels")
def write_labels(
    gdspath: PathType,
    layer_label: LayerSpec = (66, 0),
    filepath: PathType | None = None,
    prefixes: Iterable[str] = ("opt-", "elec-"),
) -> Path:
    """Write a GDS's labels to a CSV, as gdsfactory9's.

    Returns the CSV path; columns are `text`, `x`, `y`, `angle`.

    Args:
        gdspath: for the mask.
        layer_label: for labels to write.
        filepath: for CSV file. Defaults to gdspath with CSV suffix.
        prefixes: prefixes to extract labels.

    Returns:
        Constructed path.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.labels.write_labels import write_labels

        c = gf.Component("labeled2")
        c << gf.components.straight(length=10)
        c.add_label(text="opt-out", position=(10, 0), layer=(66, 0))
        gf.write_gds([c], "labeled2.gds")
        csv = write_labels("labeled2.gds", layer_label=(66, 0), filepath=pathlib.Path("labels.csv"))
        csv.read_text(encoding="utf-8")
        ```
    """
    import logging

    labels = list(_collect(gdspath, layer_label, prefixes))
    gdspath = pathlib.Path(gdspath)
    filepath = pathlib.Path(filepath or gdspath.with_suffix(".csv"))
    with open(filepath, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "x", "y", "angle"])
        writer.writerows(labels)
    logging.getLogger(__name__).info(
        f"Wrote {len(labels)} labels to CSV {filepath.absolute()!r}"
    )
    return filepath
