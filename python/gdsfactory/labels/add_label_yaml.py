"""gdsfactory10's mirror of gdsfactory9's ``labels/add_label_yaml.py``."""

from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING

from gdsfactory import _gdsf
from gdsfactory._migration import mirrors
from gdsfactory.read.from_yaml import valid_anchor_point_keywords

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component
    from gdsfactory.typings import LayerSpec


__all__ = ["add_label_json", "add_label_yaml"]

# gdsfactory9 takes the keywords and documents the single letters.
_ANCHORS = (*valid_anchor_point_keywords, "n", "s", "e", "w", "c")


def _anchor_point(component: _gdsf.Component, anchor: str) -> tuple[float, float]:
    """The `(x, y)` of an anchor on the component's bbox."""
    (xmin, ymin), (xmax, ymax) = component.bbox
    xs = {"w": xmin, "e": xmax, "c": (xmin + xmax) / 2, "center": (xmin + xmax) / 2}
    ys = {"s": ymin, "n": ymax, "c": (ymin + ymax) / 2, "center": (ymin + ymax) / 2}
    if anchor in ("c", "center"):
        return xs["c"], ys["c"]
    x = xmin if "w" in anchor else xmax if "e" in anchor else xs["c"]
    y = ymin if "s" in anchor else ymax if "n" in anchor else ys["c"]
    return x, y


@mirrors("gdsfactory.labels.add_label_yaml.add_label_yaml")
def add_label_yaml(
    component: Component,
    layer: LayerSpec = "TEXT",
    measurement: str | None = None,
    measurement_settings: dict[str, object] | None = None,
    analysis: str | None = None,
    analysis_settings: dict[str, object] | None = None,
    doe: str | None = None,
    with_yaml_format: bool = True,
    anchor: str = "sw",
) -> Component:
    """Add a measurement label to a component, as gdsfactory9's.

    Re-modeled: `layer` is a `(layer, datatype)` pair (no PDK), the anchor is
    read off the bbox (gdsfactory10 has no `dsize_info`), and a non-yaml format is
    JSON (gdsfactory10 has no PyYAML).

    Args:
        component: to add labels to.
        layer: text label layer.
        measurement: measurement config name. Defaults to component['info']['measurement'].
        measurement_settings: measurement settings. Defaults to component['info']['measurement_settings'].
        analysis: analysis name. Defaults to component['info']['analysis'].
        analysis_settings: Extra analysis settings. Defaults to component settings.
        doe: Design of Experiment name. Defaults to component['info']['doe'].
        with_yaml_format: whether to use yaml or json format.
        anchor: anchor point for the label. Defaults to south-west "sw". Valid options are: "n", "s", "e", "w", "ne", "nw", "se", "sw", "c" and gdsfactory9's "nc", "sc", "ce", "cw", "cc", "center".

    Returns:
        Resulting component.

    Example:
        ```gdsf
        import gdsfactory as gf
        from gdsfactory.labels.add_label_yaml import add_label_yaml

        c = gf.Component()
        c << gf.components.straight(length=10)
        add_label_yaml(c, layer=(66, 0), doe="wg_test")
        len(c.labels())
        ```
    """
    from gdsfactory.port import (
        _select_ports_optical_or_unspecified,
        select_ports_electrical,
    )

    info = component.info
    measurement = measurement or info.get("measurement", None)
    measurement_settings = measurement_settings or info.get(
        "measurement_settings", None
    )
    analysis = analysis or info.get("analysis", None)
    analysis_settings = analysis_settings or info.get("analysis_settings", None)
    doe = doe or info.get("doe", None)
    if anchor not in _ANCHORS:
        raise ValueError(f"anchor {anchor} not in {_ANCHORS}")

    analysis_settings = dict(analysis_settings or {})
    measurement_settings = dict(measurement_settings or {})
    analysis_settings.update(component.settings)

    ports = list(component.ports)
    optical_ports = _select_ports_optical_or_unspecified(ports)
    electrical_ports = select_ports_electrical(ports)
    xc, yc = _anchor_point(component, anchor)

    data = dict(
        name=component.name,
        doe=doe,
        measurement=measurement,
        analysis=analysis,
        measurement_settings=measurement_settings,
        analysis_settings=analysis_settings,
        xopt=[int(optical_ports[0].x - xc)] if optical_ports else [],
        yopt=[int(optical_ports[0].y - yc)] if optical_ports else [],
        xelec=[int(electrical_ports[0].x - xc)] if electrical_ports else [],
        yelec=[int(electrical_ports[0].y - yc)] if electrical_ports else [],
    )
    text = json.dumps(data)
    component.add_label(layer, float(xc), float(yc), text)
    return component


add_label_json = partial(add_label_yaml, with_yaml_format=False)
"""The label with a JSON body, as gdsfactory's `add_label_json`."""
