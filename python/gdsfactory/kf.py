"""gdsfactory9's ``kf`` namespace, as stubs.

gdsfactory9 11 does not depend on kfactory, so ``gf.kf`` here is a namespace
stub: the names gdsfactory9 re-exports from kfactory exist only so the import
path is where gdsfactory9's is, and every use raises. The kfactory names gdsfactory10
adopts under its own spelling (``Port``) live in their gdsfactory10 module instead,
re-exported at the root.
"""

from __future__ import annotations

from typing import Any

from gdsfactory._removed import MigrationError
from gdsfactory._stub import stub, stub_value

__all__ = [
    "Constants",
    "DPin",
    "LayerEnum",
    "LoopPosition",
    "LoopSide",
    "PathLengthConfig",
    "Pin",
    "Pins",
    "ProtoPin",
    "Schematic",
    "logger",
]


@stub(reason="refused: kfactory")
class AsymmetricCrossSection:
    """kfactory's ``DAsymmetricCrossSection`` (gdsfactory9 ``AsymmetricCrossSection``)."""


@stub(reason="refused: kfactory")
class SymmetricCrossSection:
    """kfactory's ``DCrossSection`` (gdsfactory9 ``SymmetricCrossSection``)."""


@stub(reason="refused: kfactory")
class Constants:
    """kfactory's layout constants (gdsfactory9 ``gf.kf.Constants``)."""


@stub(reason="refused: kfactory")
class DPin:
    """kfactory's ``DPin``: gdsfactory9's ``gf.Pin``, ``gf.DPin`` and
    ``gf.kf.DPin``, one object under every name."""


@stub(reason="refused: kfactory")
class LayerEnum:
    """kfactory's ``LayerEnum`` (gdsfactory9 ``gf.LayerEnum``)."""


@stub(reason="refused: kfactory")
class LoopPosition:
    """kfactory's ``LoopPosition`` (gdsfactory9 ``gf.routing.LoopPosition``)."""


@stub(reason="refused: kfactory")
class LoopSide:
    """kfactory's ``LoopSide`` (gdsfactory9 ``gf.routing.LoopSide``)."""


@stub(reason="refused: kfactory")
class PathLengthConfig:
    """kfactory's ``PathLengthConfig`` (gdsfactory9 ``gf.routing.PathLengthConfig``)."""


@stub(reason="refused: kfactory")
class Pin:
    """kfactory's integer-unit ``Pin`` (gdsfactory9 ``gf.kf.Pin``); gdsfactory9's
    ``gf.Pin`` is ``DPin``."""


@stub(reason="refused: kfactory")
class Pins:
    """kfactory's ``Pins`` (gdsfactory9 ``gf.Pins``)."""


@stub(reason="refused: kfactory")
class ProtoPin:
    """kfactory's ``ProtoPin`` (gdsfactory9 ``gf.ProtoPin``)."""


@stub(reason="refused: kfactory")
class Schematic:
    """kfactory's ``DSchematic``, imported as ``Schematic`` (gdsfactory9 ``gf.Schematic``)."""


logger = stub_value("gdsfactory.kf.logger")


def __getattr__(name: str) -> Any:
    if name.startswith("__"):
        raise AttributeError(name)
    raise MigrationError(
        f"gdsfactory.kf.{name}: gdsfactory10 does not depend on kfactory; "
        "use the gdsfactory10 types instead"
    )
