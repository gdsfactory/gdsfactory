"""gdsfactory10's mirror of gdsfactory9's ``technology/layer_views.py``.

The views are a **Rust** type now: ``gdsfactory._gdsf.LayerViews``,
``LayerView``, ``HatchPattern`` and ``LineStyle``, exposed through PyO3 with
their JSON/YAML/``.lyp`` codecs and source rendering. This module re-exports
them.

"""

from __future__ import annotations

import pathlib
from collections.abc import Mapping

from gdsfactory._gdsf import HatchPattern, LayerView, LayerViews, LineStyle
from gdsfactory._migration import mirrors

__all__ = [
    "HatchPattern",
    "IncEx",
    "Layer",
    "LayerView",
    "LayerViews",
    "LineStyle",
    "PathLike",
    "test_load_lyp",
]

PathLike = pathlib.Path | str
Layer = tuple[int, int]
IncEx = set[int] | set[str] | Mapping[int, object] | Mapping[str, object] | bool


def _get_layer_views(
    self: LayerViews, exclude_groups: bool = False
) -> dict[str, LayerView]:
    """The layer views by name, the members of a group before the group.

    Args:
        exclude_groups: leave out the members of groups.
    """
    views: dict[str, LayerView] = {}
    for name, view in self.layer_views.items():
        if not exclude_groups:
            views.update(view.group_members)
        views[name] = view
    return views


LayerViews.get_layer_views = _get_layer_views


@mirrors("gdsfactory.technology.layer_views.test_load_lyp")
def test_load_lyp() -> None:
    """Load a minimal `.lyp` and assert it has layer views, as gdsfactory9's.

    Returns:
        None.

    Example:
        ```gdsf
        from gdsfactory.technology.layer_views import test_load_lyp

        test_load_lyp()
        ```
    """
    import pathlib
    import tempfile
    import xml.etree.ElementTree as ET

    root = ET.Element("layer-properties")
    for index in range(12):
        properties = ET.SubElement(root, "properties")
        ET.SubElement(properties, "name").text = f"L{index}"
        ET.SubElement(properties, "source").text = f"{index + 1}/0@1"
    path = pathlib.Path(tempfile.mkdtemp()) / "layers.lyp"
    path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    lys = LayerViews.from_lyp(path)
    assert len(lys.layer_views) > 10, len(lys.layer_views)
