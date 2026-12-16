"""A cell name a project passes into an SDK cell is the project's name."""

import subprocess
import sys
from pathlib import Path


def test_explicit_name_argument_resolves_where_it_was_written(tmp_path: Path) -> None:
    """The project's `text_rectangular` is used when the project names it.

    The SDK cell resolved the name the project passed next to itself and drew
    the SDK's own `text_rectangular` instead, with no error. A default the
    project does not pass, and a plain string parameter, are unchanged.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "labels"\nversion = "0.1"\n'
    )
    package = tmp_path / "labels"
    package.mkdir()
    (package / "__init__.py").write_text(
        """
import gdsfactory as gf

@gf.cell
def text_rectangular(text="abc", size=10.0, justify="left", layer=(1, 0)):
    c = gf.Component()
    c << gf.c.text_rectangular(text=text, size=size, justify=justify, layer=layer)
    c.add_rectangle((8, 0), 0, 0, 1, 1)  # marks the project's cell
    return c

@gf.cell
def explicit():
    c = gf.Component()
    c << gf.c.text_rectangular_multi_layer(
        text="a", layers=((1, 0),), text_factory="text_rectangular"
    )
    return c

@gf.cell
def implicit():
    c = gf.Component()
    c << gf.c.text_rectangular_multi_layer(text="a", layers=((1, 0),))
    return c

@gf.cell
def explicit_dict():
    c = gf.Component()
    c << gf.c.text_rectangular_multi_layer(
        text="a",
        layers=((1, 0),),
        text_factory={"function": "text_rectangular", "settings": {"size": 10.0}},
    )
    return c

@gf.cell
def literal():
    c = gf.Component()
    c << gf.c.text_rectangular(text="text_rectangular", layer=(1, 0))
    return c
"""
    )
    script = """
import gdsfactory as gf

gf.open_store(".gdsf/store")
import labels

def marked(c):
    return (8, 0) in c.get_polygons_points(by="tuple")

assert marked(labels.explicit()), "an explicit name resolves to the project's cell"
assert marked(labels.explicit_dict()), "a dict spec's name resolves there too"
assert not marked(labels.implicit()), "a default still resolves to the SDK's cell"
assert not marked(labels.literal()), "a plain string parameter is not a cell name"
pad = gf.c.pad(size=(31, 12), layer=(7, 0))
assert set(pad.ports.names()) == {"e1", "e2", "e3", "e4", "pad"}
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path, check=True)
