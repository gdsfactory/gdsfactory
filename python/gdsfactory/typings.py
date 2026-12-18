"""gdsfactory10's mirror of gdsfactory9's ``typings.py``.

The aliases map gdsfactory9's typing surface onto gdsfactory10's types. Where gdsfactory9
names a kfactory/klayout type gdsfactory10 does not have (``kf.VInstance``,
``kf.DKCell``, ``kdb.DPoint``, a route) the alias falls back to the gdsfactory10 type
that stands in for it.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable, Sequence
from enum import IntEnum
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Literal, ParamSpec, TypedDict, TypeVar

import numpy as np

from gdsfactory import kdb, kf
from gdsfactory._gdsf import LayerValue, Port, Ports
from gdsfactory.kf import DPin as Pin
from gdsfactory.kf import LayerEnum, Pins

from . import component
from .component import Instance
from .cross_section import CrossSectionFactory, CrossSectionSpec

__all__ = [
    "Anchor",
    "AngleInDegrees",
    "AnyComponent",
    "AnyComponentFactory",
    "AnyComponentPostProcess",
    "AnyComponentT",
    "Array",
    "ArrayMeta",
    "Axis",
    "BoundingBox",
    "BoundingBoxes",
    "CellAllAngleSpec",
    "CellSpec",
    "ComponentAllAngleFactory",
    "ComponentAllAngleSpec",
    "ComponentBaseFactory",
    "ComponentFactories",
    "ComponentFactory",
    "ComponentFactoryDict",
    "ComponentOrPath",
    "ComponentOrReference",
    "ComponentParams",
    "ComponentSpec",
    "ComponentSpecDict",
    "ComponentSpecOrComponent",
    "ComponentSpecOrList",
    "ComponentSpecs",
    "ComponentSpecsOrComponents",
    "ConductorConductorName",
    "ConductorViaConductorName",
    "ConnectivitySpec",
    "Coordinate",
    "Coordinates",
    "CornerMode",
    "CrossSectionFactory",
    "CrossSectionSpec",
    "Delta",
    "ExtrusionPorts",
    "Float2",
    "Float3",
    "Floats",
    "IOPorts",
    "Instance",
    "InstanceOrVInstance",
    "Int2",
    "Int3",
    "Ints",
    "Layer",
    "LayerEnum",
    "LayerSpec",
    "LayerSpecs",
    "LayerTransitions",
    "Layers",
    "MaterialSpec",
    "Metadata",
    "MultiCrossSectionAngleSpec",
    "NSEW",
    "NameToFunctionDict",
    "Number",
    "OffsetFunction",
    "PathType",
    "PathTypes",
    "Pin",
    "Pins",
    "PixelBufferOptions",
    "Port",
    "PortDict",
    "PortFactory",
    "PortName",
    "PortNames",
    "PortSymmetries",
    "PortType",
    "PortTypes",
    "Ports",
    "PortsDict",
    "PortsDictGeneric",
    "PortsFactory",
    "Position",
    "PostProcess",
    "PostProcesses",
    "Radius",
    "Route",
    "RoutingStrategies",
    "RoutingStrategy",
    "STEP_DIRECTIVES",
    "STEP_DIRECTIVES_ALL_ANGLE",
    "SelectPorts",
    "Size",
    "Spacing",
    "Sparameters",
    "Step",
    "Strs",
    "TPort",
    "TypedArray",
    "WayPoints",
    "WidthFunction",
    "WidthTypes",
    "component",
    "kdb",
    "kf",
]


class ArrayMeta(type):
    """Metaclass giving `Array[t]` (gdsfactory9's pydantic `Array`)."""

    def __getitem__(cls, t: np.typing.DTypeLike) -> type[TypedArray]:
        return type("Array", (TypedArray,), {"inner_type": t})


class Array(np.ndarray, metaclass=ArrayMeta):
    """An ndarray whose element type is set by its subscript."""


class TypedArray(np.ndarray):
    """An ndarray carrying its `inner_type` (gdsfactory9's pydantic base)."""

    inner_type: ClassVar = np.float64

    @classmethod
    def validate_type(cls, val: np.typing.ArrayLike) -> np.ndarray:
        return np.array(val, dtype=cls.inner_type)


class CornerMode(IntEnum):
    """Corner mode for a path's bends (gdsfactory9's)."""

    diamond_limit = 0
    octagon_limit = 1
    square_limit = 2
    acute_limit = 3
    no_limit = 4


class ExtrusionPorts(TypedDict, total=False):
    """Optional main-port type override for straight and circular-bend cells."""

    port_type: str


class Step(TypedDict, total=False):
    """A manhattan routing step (gdsfactory9's)."""

    x: float
    y: float
    dx: Delta
    dy: Delta


class PixelBufferOptions(TypedDict, total=False):
    """Options for KLayout's `get_pixels_with_options` (gdsfactory9's)."""

    width: int
    height: int
    linewidth: int
    oversampling: int
    resolution: float


Anchor = Literal["ce", "cw", "nc", "ne", "nw", "sc", "se", "sw", "center", "cc"]
Axis = Literal["x", "y"]
NSEW = Literal["N", "S", "E", "W"]
WidthTypes = Literal["sine", "linear", "parabolic"]

Float2 = tuple[float, float]
Float3 = tuple[float, float, float]
Floats = Sequence[float]
Strs = Sequence[str]
Int2 = tuple[int, int]
Int3 = tuple[int, int, int]
Ints = tuple[int, ...] | list[int]

BoundingBox = tuple[float, float, float, float]
BoundingBoxes = Sequence[BoundingBox]
Size = tuple[float, float]
Spacing = tuple[float, float]
Position = tuple[float, float]
Radius = float

Delta = float
AngleInDegrees = float

Layer = tuple[int, int]
Layers = Sequence[Layer]
# gdsfactory's `LayerSpec` also admits a bare `int`, its KLayout layer index;
# gdsfactory10 has no KLayout index, so a layer is a name or a `(layer, datatype)` pair.
LayerSpec = Layer | str | LayerValue
LayerSpecs = Sequence[LayerSpec]

Number = float | int
Coordinate = tuple[float, float]
Coordinates = Sequence[Coordinate]
# gdsfactory9 also admits kdb.DPoint; gdsfactory10 has no klayout point.
WayPoints = Sequence[Coordinate]

MaterialSpec = (
    str | float | tuple[float, float] | Callable[..., float | complex] | np.ndarray
)

WidthFunction = Callable[..., np.ndarray]
OffsetFunction = Callable[[float], float]

PathType = str | pathlib.Path
PathTypes = Sequence[PathType]
Metadata = dict[str, int | float | str]

TPort = TypeVar("TPort", bound=Port)
IOPorts = tuple[str, str]
PortFactory = Callable[..., Port]
PortsFactory = Callable[..., Sequence[Port]]
PortSymmetries = dict[str, Sequence[str]]
PortDict = dict[str, Port]
SelectPorts = Callable[..., Sequence[Port]]

PortType = str
PortName = str

PortTypes = Sequence[PortType]
PortNames = Sequence[PortName]

PortsDict = dict[str, list[Port]]
PortsDictGeneric = dict[str, list[TPort]]

ConductorConductorName = tuple[str, str]
ConductorViaConductorName = tuple[str, str, str] | ConductorConductorName
ConnectivitySpec = ConductorConductorName | ConductorViaConductorName

Sparameters = dict[str, np.ndarray]

# gdsfactory9 names kfactory's manhattan/all-angle route classes; gdsfactory10's
# routers return one placed `Route`, which holds the `gf.Spine` it covers.
if TYPE_CHECKING:
    from gdsfactory.routing.route_bundle import Route
else:
    # Importing the routers here would cycle through the component factories.
    def __getattr__(name: str) -> type[Route]:
        if name == "Route":
            from gdsfactory.routing.route_bundle import Route

            return Route
        raise AttributeError(name)


RoutingStrategy = Callable[..., Sequence["Route"]]
RoutingStrategies = dict[str, RoutingStrategy]

MultiCrossSectionAngleSpec = Sequence[tuple[CrossSectionSpec, tuple[int, ...]]]

AnyComponent = component.Component | component.ComponentAllAngle
AnyComponentT = TypeVar("AnyComponentT", bound=AnyComponent)
AnyComponentFactory = Callable[..., AnyComponent]
AnyComponentPostProcess = (
    Callable[[component.Component], None]
    | Callable[[component.ComponentAllAngle], None]
)

ComponentParams = ParamSpec("ComponentParams")
ComponentFactory = Callable[..., component.Component]
ComponentAllAngleFactory = Callable[..., component.ComponentAllAngle]
ComponentBaseFactory = Callable[..., component.ComponentBase]
ComponentFactoryDict = dict[str, ComponentFactory]
ComponentFactories = Sequence[ComponentFactory]

ComponentSpec = (
    str | ComponentFactory | dict[str, object] | partial[component.Component]
)
ComponentAllAngleSpec = (
    str | ComponentAllAngleFactory | dict[str, object] | component.ComponentAllAngle
)
ComponentSpecOrComponent = ComponentSpec | component.Component
ComponentSpecs = Sequence[ComponentSpec]
ComponentSpecsOrComponents = Sequence[ComponentSpecOrComponent]

PostProcess = Callable[[component.Component], None] | partial[component.Component]
PostProcesses = Sequence[PostProcess]

# gdsfactory9 admits kf.VInstance alongside the reference; gdsfactory10 has the reference.
InstanceOrVInstance = component.Instance
ComponentOrPath = PathType | component.Component
ComponentOrReference = component.Component | component.Instance
NameToFunctionDict = dict[str, ComponentFactory]

ComponentSpecOrList = ComponentSpec | list[ComponentSpec]
CellSpec = str | ComponentFactory | dict[str, object]
CellAllAngleSpec = str | ComponentAllAngleFactory | dict[str, object]
ComponentSpecDict = dict[str, ComponentSpec]

LayerTransitions = dict[
    LayerSpec | tuple[LayerValue | Layer, LayerValue | Layer], ComponentSpec
]

STEP_DIRECTIVES = {
    "x",
    "y",
    "dx",
    "dy",
}

STEP_DIRECTIVES_ALL_ANGLE = {
    "x",
    "y",
    "dx",
    "dy",
    "ds",
    "exit_angle",
    "cross_section",
    "connector",
    "separation",
}
