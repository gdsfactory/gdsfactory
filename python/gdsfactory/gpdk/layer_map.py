"""gdsfactory10's mirror of gdsfactory9's ``gpdk/layer_map.py``.

The generic layer map is gdsfactory9's own GPDK map (Lukas Chrostowski and
Michael Hochberg, *Silicon Photonics Design*, Cambridge University Press 2015,
page 353). In gdsfactory10 it is a `LayerMap` instance, not a kfactory `LayerEnum`, and
it is the demo project's layer map for now.
"""

from __future__ import annotations

from gdsfactory import _gdsf
from gdsfactory.technology.layer_map import Layer, LayerMap

__all__ = ["LAYER", "Layer"]

LAYER = LayerMap(
    "generic",
    WAFER=(999, 0),
    WG=(1, 0),
    WGCLAD=(111, 0),
    SLAB150=(2, 0),
    SHALLOW_ETCH=(2, 6),
    SLAB90=(3, 0),
    DEEP_ETCH=(3, 6),
    DEEPTRENCH=(4, 0),
    GE=(5, 0),
    UNDERCUT=(6, 0),
    WGN=(34, 0),
    WGN_CLAD=(36, 0),
    WG_ABSTRACT=(1, 5),
    N=(20, 0),
    NP=(22, 0),
    NPP=(24, 0),
    P=(21, 0),
    PP=(23, 0),
    PPP=(25, 0),
    GEN=(26, 0),
    GEP=(27, 0),
    HEATER=(47, 0),
    M1=(41, 0),
    M2=(45, 0),
    M3=(49, 0),
    M3_ABSTRACT=(49, 1),
    MTOP=(49, 0),
    VIAC=(40, 0),
    VIA1=(44, 0),
    VIA2=(43, 0),
    PADOPEN=(46, 0),
    DICING=(100, 0),
    NO_TILE_SI=(71, 0),
    PADDING=(67, 0),
    DEVREC=(68, 0),
    FLOORPLAN=(64, 0),
    TEXT=(66, 0),
    PORT=(1, 10),
    WG_PIN=(1, 10),
    PORTE=(1, 11),
    PORTH=(70, 0),
    SHOW_PORTS=(1, 12),
    LABEL_INSTANCE=(206, 0),
    LABEL_SETTINGS=(202, 0),
    TE=(203, 0),
    TM=(204, 0),
    DRC_MARKER=(205, 0),
    SOURCE=(110, 0),
    MONITOR=(101, 0),
)

# The map context zero resolves layer names in, held by the extension.
#
_gdsf.set_generic_layers(LAYER)
