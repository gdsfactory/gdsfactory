"""gdsfactory10's mirror of gdsfactory9's ``export/to_gerber.py``.

Gerber X2 export for handing a layout to RF/PCB CAM. gdsfactory9's option types
are pydantic models; gdsfactory10 re-models them as dataclasses (no pydantic) and keys
polygons by `(layer, datatype)` (no klayout layer index).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import LayerSpec


if TYPE_CHECKING:
    pass
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Union

import numpy as np
import numpy.typing as npt

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors

__all__ = [
    "BoardOptions",
    "GerberLayer",
    "GerberOptions",
    "LayoutUnit",
    "PolygonPoints",
    "to_gerber",
]

PolygonPoints = Union[Sequence[Sequence[float]], npt.NDArray[np.floating]]
LayoutUnit = Literal["um", "mm", "in"]

# Millimetres per layout/file unit. Job-file Size is always mm (Ucamco).
_MM = {"um": 1e-3, "mm": 1.0, "in": 25.4}


@dataclass
class GerberLayer:
    """A Gerber layer's name, function and polarity, as gdsfactory9's."""

    name: str
    function: list[str] = field(default_factory=list)
    polarity: Literal["Positive", "Negative"] = "Positive"


@dataclass
class GerberOptions:
    """Gerber image options, as gdsfactory9's."""

    header: list[str] | None = None
    mode: Literal["mm", "in"] = "mm"
    layout_unit: LayoutUnit = "um"
    resolution: float = 1e-6
    int_size: int = 4


@dataclass
class BoardOptions:
    """Ucamco job-file extras; Size is millimetres."""

    size: tuple[float, float] | None = None
    n_layers: int | None = None


resolutions = {1e-3: 3, 1e-4: 4, 1e-5: 5, 1e-6: 6}


@mirrors("gdsfactory.export.to_gerber.decimal_digits")
def decimal_digits(resolution: float) -> int:
    """The Gerber decimal digits for a linear resolution, as gdsfactory9's.

    Args:
        resolution: smallest distance represented in the file, in file units.

    Returns:
        Number of decimal digits in the `%FS` command.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import decimal_digits

        decimal_digits(0.001)
        ```
    """
    if resolution not in resolutions:
        supported = ", ".join(str(value) for value in sorted(resolutions, reverse=True))
        raise ValueError(
            f"Unsupported Gerber resolution {resolution}. Supported values: {supported}."
        )
    return resolutions[resolution]


@mirrors("gdsfactory.export.to_gerber.format_specification")
def format_specification(int_size: int, digits: int) -> str:
    """A spec-compliant Gerber `%FS` command, as gdsfactory9's.

    Args:
        int_size: Int size.
        digits: Digits.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import format_specification

        format_specification(4, 6)
        ```
    """
    return f"%FSLAX{int_size}{digits}Y{int_size}{digits}*%\n"


@mirrors("gdsfactory.export.to_gerber.file_unit_scale")
def file_unit_scale(layout_unit: LayoutUnit, mode: Literal["mm", "in"]) -> float:
    """The scale from component units into Gerber `%MO` units, as gdsfactory9's.

    Args:
        layout_unit: Layout unit.
        mode: Mode.

    Returns:
        Computed floating-point value.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import file_unit_scale

        file_unit_scale("um", "mm")
        ```
    """
    return _MM[layout_unit] / _MM[mode]


@mirrors("gdsfactory.export.to_gerber.number")
def number(n: float, decimal_digits: int = 4) -> str:
    """Format a coordinate for Gerber, as gdsfactory9's.

    Args:
        n: Coordinate in `%MO` file units.
        decimal_digits: Decimal digits from the `%FS` command.

    Returns:
        Digit string without a unit prefix, including a leading `-` when negative.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import number

        number(1.25, decimal_digits=4)
        ```
    """
    scaled_value = round(n * 10**decimal_digits)
    sign = "-" if scaled_value < 0 else ""
    return f"{sign}{abs(scaled_value)}"


def _as_xy(pp: PolygonPoints) -> list[tuple[float, float]]:
    arr = np.asarray(pp, dtype=float)
    if arr.ndim != 2 or arr.shape[-1] != 2:
        raise ValueError(f"Expected Nx2 point array, got shape {arr.shape}")
    return [(float(x), float(y)) for x, y in arr]


@mirrors("gdsfactory.export.to_gerber.points")
def points(pp: PolygonPoints, decimal_digits: int = 4) -> str:
    """Format a point sequence as Gerber move/draw commands.

    Args:
        pp: Pp.
        decimal_digits: Decimal digits.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import points

        points([(0, 0), (1, 0), (1, 1)], decimal_digits=2)
        ```
    """
    xy = _as_xy(pp)
    if not xy:
        return ""
    first_x, first_y = xy[0]
    parts = [
        f"X{number(first_x, decimal_digits)}Y{number(first_y, decimal_digits)}D02*\n"
    ]
    parts.extend(
        f"X{number(x, decimal_digits)}Y{number(y, decimal_digits)}D01*\n"
        for x, y in xy[1:]
    )
    return "".join(parts)


@mirrors("gdsfactory.export.to_gerber.rect")
def rect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    decimal_digits: int = 4,
) -> str:
    """Format a rectangle outline as Gerber draw commands.

    Args:
        x0: X0.
        y0: Y0.
        x1: X1.
        y1: Y1.
        decimal_digits: Decimal digits.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import rect

        rect(0, 0, 2, 1, decimal_digits=2)
        ```
    """
    return "D10*\n" + points(
        [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
        decimal_digits=decimal_digits,
    )


@mirrors("gdsfactory.export.to_gerber.linestring")
def linestring(pp: PolygonPoints, decimal_digits: int = 4) -> str:
    """Format a polyline as Gerber draw commands.

    Args:
        pp: Pp.
        decimal_digits: Decimal digits.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import linestring

        linestring([(0, 0), (2, 0), (2, 1)], decimal_digits=2)
        ```
    """
    return "D10*\n" + points(pp, decimal_digits=decimal_digits)


@mirrors("gdsfactory.export.to_gerber.polygon")
def polygon(pp: PolygonPoints, decimal_digits: int = 4) -> str:
    """Format a filled polygon region as Gerber commands.

    Args:
        pp: Pp.
        decimal_digits: Decimal digits.

    Returns:
        Formatted string result.

    Example:
        ```gdsf
        from gdsfactory.export.to_gerber import polygon

        polygon([(0, 0), (2, 0), (2, 1), (0, 1)], decimal_digits=2)
        ```
    """
    xy = _as_xy(pp)
    if xy and xy[0] != xy[-1]:
        xy.append(xy[0])
    return "G36*\n" + points(xy, decimal_digits=decimal_digits) + "G37*\n\n"


def _gerber_filename(name: str) -> str:
    return f"{name.replace(' ', '_')}.gbr"


def _job_file(
    component: _gdsf.Component,
    gerber_files: Sequence[tuple[str, GerberLayer]],
    options: GerberOptions,
    board: BoardOptions | None,
) -> dict[str, object]:
    board = board or BoardOptions()
    to_mm = _MM[options.layout_unit]
    size = board.size or (component.xsize * to_mm, component.ysize * to_mm)
    copper_layers = [
        layer
        for _, layer in gerber_files
        if layer.function and layer.function[0].lower() == "copper"
    ]
    layer_number = board.n_layers or max(len(copper_layers), 1)
    return {
        "Header": {
            "GenerationSoftware": {
                "Vendor": "gdsfactory",
                "Application": "gdsfactory",
                "Version": "0.0.0",
            },
            "CreationDate": datetime.now(timezone.utc)
            .replace(microsecond=0)
            .isoformat(),
        },
        "GeneralSpecs": {
            "Part": "Single",
            "ProjectId": {"Name": component.name or "gdsf"},
            "Size": {"X": float(size[0]), "Y": float(size[1])},
            "LayerNumber": layer_number,
        },
        "FilesAttributes": [
            {
                "Path": filename,
                "FileFunction": ",".join(layer.function),
                "FilePolarity": layer.polarity,
                "FileFormat": "Gerber",
            }
            for filename, layer in gerber_files
        ],
    }


@mirrors("gdsfactory.export.to_gerber.to_gerber")
def to_gerber(
    component: Component,
    dirpath: Path,
    layermap_to_gerber_layer: dict[LayerSpec, GerberLayer],
    options: GerberOptions | None = None,
    board: BoardOptions | None = None,
    write_job: bool = True,
) -> list[Path]:
    """Write each layer to a Gerber file and an optional Ucamco `.gbrjob`.

    Re-modeled: the layer map's keys are `(layer, datatype)` pairs (no PDK).

    Args:
        component: to export.
        dirpath: directory path.
        layermap_to_gerber_layer: map of GDS layer to GerberLayer.
        options: Gerber image options (`mode`, `layout_unit`, `resolution`).
        board: optional job-file size (mm) and copper layer count.
        write_job: write `<component>.gbrjob` next to the image files.

    Returns:
        Paths of files written, job file last when `write_job` is true.

    Example:
        ```gdsf
        import pathlib
        import gdsfactory as gf
        from gdsfactory.export.to_gerber import GerberLayer, to_gerber

        out = pathlib.Path("gerber_out")
        c = gf.components.rectangle(size=(100, 50), layer=(1, 0))
        to_gerber(c, out, {(1, 0): GerberLayer(name="top")}, write_job=False)
        any(out.glob("*.gbr"))
        ```
    """
    from gdsfactory.pdk import get_layer_tuple

    options = options or GerberOptions()
    dirpath = Path(dirpath)
    dirpath.mkdir(parents=True, exist_ok=True)
    digits = decimal_digits(options.resolution)
    scale = file_unit_scale(options.layout_unit, options.mode)
    from gdsfactory.functions import get_polygons_points

    layer_to_polygons = get_polygons_points(component, by="tuple")
    written: list[Path] = []
    job_files: list[tuple[str, GerberLayer]] = []
    names_seen: dict[str, str] = {}

    for layer_spec, layer in layermap_to_gerber_layer.items():
        layer_tup = get_layer_tuple(layer_spec)
        name = _gerber_filename(layer.name)
        if name in names_seen:
            raise ValueError(
                f"Gerber layers {names_seen[name]!r} and {layer.name!r} both map to "
                f"{name!r}. Layer names must produce distinct filenames."
            )
        names_seen[name] = layer.name
        filename = dirpath / name
        job_files.append((filename.name, layer))

        with open(filename, "w", encoding="utf-8") as f:
            header = options.header or [
                "Gerber file generated by gdsfactory10",
                f"Component: {component.name}",
            ]
            f.write("%TF.FileFunction," + ",".join(layer.function) + "*%\n")
            f.write(f"%TF.FilePolarity,{layer.polarity}*%\n")
            f.write("%TF.GenerationSoftware,gdsfactory,gdsfactory,0.0.0*%\n")
            f.write(format_specification(options.int_size, digits))
            f.writelines([f"G04 {line}*\n" for line in header])
            units = options.mode.upper()
            f.write(f"%MO{units}*%\n")
            f.write("%LPD*%\n")
            f.write("G01*\n")
            f.write("%ADD10C,0.050000*%\n")
            if layer_tup in layer_to_polygons:
                f.writelines(
                    polygon(
                        np.asarray(poly, dtype=float) * scale, decimal_digits=digits
                    )
                    for poly in layer_to_polygons[layer_tup]
                )
            f.write("M02*\n")
        written.append(filename)

    if write_job:
        job_path = dirpath / f"{component.name or 'gdsf'}.gbrjob"
        job_path.write_text(
            json.dumps(_job_file(component, job_files, options, board), indent=2)
            + "\n",
            encoding="utf-8",
        )
        written.append(job_path)

    return written
