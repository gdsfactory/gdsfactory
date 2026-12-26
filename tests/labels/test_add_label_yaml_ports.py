import json

import gdsfactory as gf
import pytest
from gdsfactory.labels.add_label_yaml import add_label_yaml


@pytest.mark.parametrize("port_type", ["optical", None])
def test_add_label_yaml_splits_ports_by_type(port_type: str | None) -> None:
    """A port without a type counts as optical, as in `auto_rename_ports`."""
    c = gf.Component()
    c.add_polygon([(0, 0), (10, 0), (10, 4), (0, 4)], (1, 0))
    for name, center, kind in (
        ("e1", (2, 4), "electrical"),
        ("o1", (10, 2), port_type),
    ):
        c.add_port(
            name,
            center=center,
            orientation=90,
            width=0.5,
            layer=(1, 0),
            port_type=kind,
        )
    add_label_yaml(c, layer=(66, 0))
    data = json.loads(c.labels()[0][0])
    assert (data["xopt"], data["yopt"]) == ([10], [2])
    assert (data["xelec"], data["yelec"]) == ([2], [4])
