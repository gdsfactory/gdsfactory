from gdsfactory.component_functions.tapers.taper_hecken import (
    _find_microstrip_wire_width,
)


def test_hecken_reuses_impedance_across_distinct_targets() -> None:
    substrate = (0.25e-6, 2.0, 250e-12)
    shared: dict[float, float] = {}
    targets = (50.0, 75.0, 100.0)
    widths = [
        _find_microstrip_wire_width(z, *substrate, impedances=shared) for z in targets
    ]
    assert widths == [_find_microstrip_wire_width(z, *substrate) for z in targets]
    assert widths[0] > widths[1] > widths[2]
