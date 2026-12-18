"""The native viewer receives the connectivity the build's context resolves."""

import json
import os
import pathlib
import sys

import gdsfactory as gf
import gdsfactory.pdk as pdk_module
import gdsfactory.typings as gt
import pytest
from gdsfactory.pdk import Technology
from gdsfactory.technology.layer_map import LayerMap


@pytest.fixture
def viewer_capture(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> pathlib.Path:
    capture = tmp_path / "connectivity.json"
    # A shebang script is not executable by `CreateProcess`, so Windows gets a
    # `.cmd` that runs the same script through the interpreter.
    script = tmp_path / "viewer_script.py"
    script.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "Path(os.environ['VIEWER_CAPTURE']).write_text(\n"
        "    os.environ.get('GDSF_VIEWER_CONNECTIVITY', 'null'))\n"
    )
    if os.name == "nt":
        viewer = tmp_path / "viewer.cmd"
        viewer.write_text(f'@echo off\r\n"{sys.executable}" "{script}"\r\n')
    else:
        viewer = tmp_path / "viewer"
        viewer.write_text(f"#!{sys.executable}\n" + script.read_text())
        viewer.chmod(0o755)
    monkeypatch.setenv("GDSF_VIEWER", str(viewer))
    monkeypatch.setenv("VIEWER_CAPTURE", str(capture))
    # The build's context, not a global: the viewer inherits
    # whatever the current project's PDK view resolves connectivity in.
    monkeypatch.setattr(
        "gdsfactory._context.current_technology",
        lambda: Technology(
            layers=LayerMap("test", metal1=(41, 0), via1=(40, 0), metal2=(42, 0)),
            connectivity=[("metal1", "via1", "metal2")],
        ),
    )
    return capture


def test_show_inherits_context_pdk_connectivity(
    viewer_capture: pathlib.Path,
) -> None:
    assert gf.show("layout.gds", wait=True) == "layout.gds"
    assert json.loads(viewer_capture.read_text()) == {
        "symbols": {"metal1": [41, 0], "via1": [40, 0], "metal2": [42, 0]},
        "rules": [{"first": "metal1", "via": "via1", "second": "metal2"}],
    }


def test_show_explicit_rules_replace_pdk_and_preserve_expressions(
    viewer_capture: pathlib.Path,
) -> None:
    gf.show(
        "layout.gds",
        wait=True,
        connectivity=[("metal1 - via1", (42, 0)), ((41, 0), (40, 0), 42)],
    )
    assert json.loads(viewer_capture.read_text())["rules"] == [
        {"first": "metal1 - via1", "via": None, "second": "42/0"},
        {"first": "41/0", "via": "40/0", "second": "42/0"},
    ]


def test_show_explicit_config_normalizes_symbols_and_rules(
    viewer_capture: pathlib.Path,
) -> None:
    gf.show(
        "layout.gds",
        wait=True,
        connectivity={
            "symbols": {"custom": (7, 2)},
            "rules": [{"first": "custom", "second": "42/0"}],
        },
    )
    assert json.loads(viewer_capture.read_text()) == {
        "symbols": {"custom": [7, 2]},
        "rules": [{"first": "custom", "via": None, "second": "42/0"}],
    }


@pytest.mark.parametrize("connectivity", [{}, []])
def test_show_empty_connectivity_overrides_pdk_and_environment(
    viewer_capture: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    connectivity: dict[str, object],
) -> None:
    inherited = '{"symbols":{},"rules":[{"first":"1/0","second":"2/0"}]}'
    monkeypatch.setenv("GDSF_VIEWER_CONNECTIVITY", inherited)
    gf.show("layout.gds", wait=True, connectivity=connectivity)
    assert json.loads(viewer_capture.read_text())["rules"] == []
    if isinstance(connectivity, dict):
        assert json.loads(viewer_capture.read_text())["symbols"] == {}
    assert os.environ["GDSF_VIEWER_CONNECTIVITY"] == inherited


@pytest.mark.parametrize("connectivity", [[("metal1",)], {"unexpected": []}])
def test_show_rejects_malformed_connectivity_before_launch(
    viewer_capture: pathlib.Path, connectivity: dict[str, object]
) -> None:
    with pytest.raises((TypeError, ValueError), match="connectivity"):
        gf.show("layout.gds", wait=True, connectivity=connectivity)
    assert not viewer_capture.exists()


@pytest.mark.parametrize(
    ("connectivity", "expected"),
    [
        ({}, {"symbols": {}, "rules": []}),
        (
            {"symbols": {"custom": [7, 2]}, "rules": [("custom", (42, 0))]},
            {
                "symbols": {"custom": [7, 2]},
                "rules": [{"first": "custom", "via": None, "second": "42/0"}],
            },
        ),
    ],
)
def test_show_explicit_config_does_not_require_a_pdk(
    viewer_capture: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    connectivity: dict[str, object],
    expected: dict[str, object],
) -> None:
    def unavailable() -> None:
        raise RuntimeError("PDK is unavailable")

    monkeypatch.setattr(pdk_module, "get_technology", unavailable)
    gf.show("layout.gds", wait=True, connectivity=connectivity)
    assert json.loads(viewer_capture.read_text()) == expected


@pytest.mark.parametrize("layer", [(32768, 0), (1, -32769), (1.5, 0), (True, 0)])
def test_show_rejects_numeric_sources_that_cannot_cross_the_viewer_boundary(
    viewer_capture: pathlib.Path, layer: gt.LayerSpec
) -> None:
    with pytest.raises((TypeError, ValueError), match="connectivity"):
        gf.show("layout.gds", wait=True, connectivity={"symbols": {"custom": layer}})
    assert not viewer_capture.exists()
