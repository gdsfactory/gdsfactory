"""`kcl.metadata_for` extracts tags and warns with the gdsfactory10 spelling.

Runs under `just python-test`.
"""

import pathlib
import warnings
from typing import Protocol

import gdsfactory as gf
from gdsfactory._migration import GdsfDivergenceWarning


class _TaggedCell(Protocol):
    cell_name: str
    tags: tuple[str, ...]

    def __call__(self) -> gf.Component: ...


def _cell() -> _TaggedCell:
    @gf.cell(tags=["a"], basename="demo_mmi")
    def demo_mmi() -> gf.Component:
        return gf.Component("demo_mmi")

    return demo_mmi


def test_metadata_for_extracts_tags_and_warns(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    mmi = _cell()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.kcl.metadata_for(mmi.cell_name)
        def mmi_metadata() -> dict[str, object]:
            return {
                "tags": ["b"],
                "models": [{"name": "m"}],
                "device_type": "mmi-1x2",
                "ports": [],
                "display": {},
            }

    message = "\n".join(str(w.message) for w in caught)
    assert len(caught) == 1, message
    assert issubclass(caught[0].category, GdsfDivergenceWarning)
    assert "partially understands" in message
    # The extracted field warns with its gdsfactory10 spelling too.
    assert "@gf.cell(tags=[...])" in message
    assert "@gf.model(cells=[...])" in message
    assert "native anchored symbol" in message
    assert "ports from the layout" in message
    # And the tags did merge onto the declaration.
    assert mmi.tags == ("a", "b")
    assert mmi.cell_name in gf.factories_by_tag("b")


def test_metadata_for_direct_call_and_provider_error(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    mmi = _cell()

    def provider() -> dict[str, object]:
        return {"tags": ["c"]}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert gf.kcl.metadata_for(mmi.cell_name, provider) is provider

        def boom() -> None:
            raise RuntimeError("kaboom")

        gf.kcl.metadata_for(mmi.cell_name, boom)

    assert mmi.tags == ("a", "c")
    assert any("provider raised" in str(w.message) for w in caught)


def test_no_provider_for_a_missing_cell_warns(tmp_path: pathlib.Path) -> None:
    gf.open_store(str(tmp_path / "store.gdsf"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @gf.kcl.metadata_for("not.declared.anywhere")
        def metadata() -> dict[str, object]:
            return {"tags": ["x"]}

    assert len(caught) == 1
    assert "no cell of that name" in str(caught[0].message)
