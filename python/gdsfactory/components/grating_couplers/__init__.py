"""Grating couplers component factories."""

from . import functions as functions
from .grating_coupler_array import grating_coupler_array
from .grating_coupler_dual_pol import grating_coupler_dual_pol
from .grating_coupler_elliptical import (
    grating_coupler_elliptical,
    grating_coupler_elliptical_te,
    grating_coupler_elliptical_tm,
)
from .grating_coupler_elliptical_arbitrary import (
    grating_coupler_elliptical_arbitrary,
    grating_coupler_elliptical_uniform,
)
from .grating_coupler_elliptical_lumerical import (
    grating_coupler_elliptical_lumerical,
    grating_coupler_elliptical_lumerical_etch70,
)
from .grating_coupler_elliptical_trenches import (
    grating_coupler_elliptical_trenches,
    grating_coupler_te,
    grating_coupler_tm,
)
from .grating_coupler_loss import grating_coupler_loss
from .grating_coupler_rectangular import grating_coupler_rectangular
from .grating_coupler_rectangular_arbitrary import grating_coupler_rectangular_arbitrary
from .grating_coupler_tree import grating_coupler_tree

__all__ = [
    "grating_coupler_array",
    "grating_coupler_dual_pol",
    "grating_coupler_elliptical",
    "grating_coupler_elliptical_arbitrary",
    "grating_coupler_elliptical_lumerical",
    "grating_coupler_elliptical_lumerical_etch70",
    "grating_coupler_elliptical_te",
    "grating_coupler_elliptical_tm",
    "grating_coupler_elliptical_trenches",
    "grating_coupler_elliptical_uniform",
    "grating_coupler_loss",
    "grating_coupler_rectangular",
    "grating_coupler_rectangular_arbitrary",
    "grating_coupler_te",
    "grating_coupler_tm",
    "grating_coupler_tree",
]
