"""A reopened project must check lazy dependencies where they were defined."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def test_an_old_file_at_the_same_relative_path_cannot_validate_a_new_provider(
    tmp_path: Path,
) -> None:
    for folder, width in [("app", 3), ("vendor", 12)]:
        root = tmp_path / folder
        root.mkdir()
        (root / "pyproject.toml").write_text(f'[project]\nname = "{folder}"\n')
        (root / "wirelib.py").write_text(
            "import gdsfactory as gf\n"
            "@gf.cell\n"
            "def line() -> gf.Component:\n"
            "    c = gf.Component()\n"
            f"    c.add_rectangle((1, 0), 0, 0, {width}, 1)\n"
            "    return c\n"
        )
    (tmp_path / "app" / "design.py").write_text(
        "import importlib\n"
        "import gdsfactory as gf\n"
        "@gf.cell\n"
        "def panel() -> gf.Component:\n"
        "    return importlib.import_module('wirelib').line()\n"
    )
    for first, width in [("app", 3), ("vendor", 12), ("app", 3)]:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path[:0] = ['{first}', 'app']; "
                "import gdsfactory as gf; gf.open_store('cache'); "
                "from design import panel; print(panel().xsize)",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert float(result.stdout) == width

    # A hit observes the module without importing it. The next lookup must
    # withdraw that observation if a different module now wins.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); "
            "import gdsfactory as gf; gf.open_store('cache'); "
            "from design import panel; assert panel().xsize == 3; "
            "assert 'wirelib' not in sys.modules; "
            "sys.path.insert(0, 'vendor'); assert panel().xsize == 12",
        ],
        cwd=tmp_path,
        check=True,
    )


@pytest.mark.parametrize("process", [False, True])
@pytest.mark.parametrize("provider", ["sdk", "local"])
def test_reopen_does_not_rerun_the_parent(
    tmp_path: Path, process: bool, provider: str
) -> None:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    module = tmp_path / "demo"
    module.mkdir()
    (module / "__init__.py").touch()
    if process:
        (module / "layers.py").write_text(
            "from gdsfactory.technology.layer_map import LayerMap\n"
            "LAYER = LayerMap('demo', WG=(19, 0))\n"
            "from gdsfactory import Technology\nTECH = Technology(layers=LAYER)\n"
        )
    (module / "tracks.py").write_text(
        textwrap.dedent("""\
        import gdsfactory as gf

        @gf.cell
        def track() -> gf.Component:
            c = gf.Component()
            c.add_rectangle(gf.get_layer("WG"), 0, 0, 9, 1)
            return c
        """)
    )
    call = (
        "return gf.c.straight(length=9)"
        if provider == "sdk"
        else "from .tracks import track; return track()"
    )
    (module / "cells.py").write_text(
        "from pathlib import Path\n"
        "import gdsfactory as gf\n"
        "@gf.cell\n"
        "def panel() -> gf.Component:\n"
        "    with Path('calls').open('a') as log: log.write('x')\n"
        f"    {call}\n"
    )

    def build() -> str:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "import gdsfactory as gf; gf.open_store('disk'); "
                "from demo.cells import panel; c = panel(); print(c.key, c.xsize, sorted(c.get_polygons()))",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    first = build()
    assert ("9.0 [(19, 0)]" if process else "9.0 [(1, 0)]") in first
    assert build() == first
    assert (tmp_path / "calls").read_text() == "x"
    if provider == "local":
        source = module / "tracks.py"
        source.write_text(source.read_text().replace("9, 1", "12, 1"))
        assert "12.0" in build()
        assert (tmp_path / "calls").read_text() == "xx"
