import gdsfactory as gf
import pytest
from gdsfactory.labels.add_label_yaml import add_label_yaml


@pytest.mark.parametrize(
    "anchor, position",
    [
        ("n", (5, 4)),
        ("s", (5, 0)),
        ("e", (10, 2)),
        ("w", (0, 2)),
        ("ne", (10, 4)),
        ("sw", (0, 0)),
        ("c", (5, 2)),
        ("nc", (5, 4)),
        ("sc", (5, 0)),
        ("ce", (10, 2)),
        ("cw", (0, 2)),
        ("cc", (5, 2)),
    ],
)
def test_add_label_yaml_anchor(anchor: str, position: tuple[float, float]) -> None:
    c = gf.Component()
    c << gf.components.rectangle(size=(10, 4), layer=(1, 0))
    add_label_yaml(c, layer=(66, 0), anchor=anchor)
    assert c.labels()[0][1:3] == position
