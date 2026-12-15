from __future__ import annotations

import pytest

try:
    from gdsfactory.components.containers.pack_doe import pack_doe
except Exception:  # gdsfactory10 does not carry it
    pack_doe = None


@pytest.mark.skip(
    reason="decided: gdsfactory10's `pack` is a re-modeled shelf packer and `pack_doe`/`generate_doe` are not carried"
)
def test_pack_doe() -> None:
    doe = "mmi1x2"
    settings = dict(length_mmi=(2, 100), width_mmi=(4, 10))
    component = pack_doe(doe=doe, settings=settings)
    assert component is not None
    assert len(component.info["doe_names"]) == 2
    assert len(component.info["doe_settings"]) == 2


@pytest.mark.decided(
    "gdsfactory10's `pack` is a decided: re-modeled shelf packer and `pack_doe`/`generate_doe` are not carried"
)
def test_pack_doe_error() -> None:
    doe = "mmi1x2"
    settings = dict(length_mmi=(2.5, 100), width_mmi=(4, 10))
    with pytest.raises(ValueError):
        pack_doe(
            doe=doe,
            settings=settings,
            do_permutations=True,
            max_size=(135, 135),
            precision=1,
        )
