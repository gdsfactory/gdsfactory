"""Via entries are indexed by the plate below each gap."""

import warnings
from collections.abc import Callable
from pathlib import Path

import gdsfactory as gf
import pytest

STACKS = [gf.c.via_stack, gf.c.via_stack_corner45]


@pytest.fixture(autouse=True)
def _fresh_store(tmp_path: Path) -> None:
    # Warnings are emitted only when the factory runs, not on a cache hit.
    gf.open_store(str(tmp_path / "store"))


@pytest.mark.parametrize("stack", STACKS)
@pytest.mark.parametrize(
    ("layers", "vias"),
    [
        (("M1",), ()),
        (("M1", "M2", "MTOP"), ("via1", "via2")),
        (("M1", "M2", "MTOP"), (None, "via2")),
    ],
)
def test_one_via_per_gap(
    stack: Callable[..., gf.Component],
    layers: tuple[str, ...],
    vias: tuple[str | None, ...],
) -> None:
    offsets = (0.0, 0.5, 1.0)[: len(layers)]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Got .* layers, .* layer_offsets")
        implicit = stack(layers=layers, layer_offsets=offsets, vias=vias)
        explicit = stack(layers=layers, layer_offsets=offsets, vias=(*vias, None))
    assert implicit.get_polygons() == explicit.get_polygons()


@pytest.mark.parametrize("stack", STACKS)
@pytest.mark.parametrize(
    ("vias", "offsets"),
    [
        (("via1",), (0, 0, 0)),
        (("via1", "via2", None, None), (0, 0, 0)),
        (("via1", "via2"), (0, 0)),
    ],
)
def test_stack_length_mismatch_warns(
    stack: Callable[..., gf.Component],
    vias: tuple[str | None, ...],
    offsets: tuple[float, ...],
) -> None:
    with pytest.warns(UserWarning, match="Got 3 layers, .* layer_offsets"):
        stack(vias=vias, layer_offsets=offsets)
