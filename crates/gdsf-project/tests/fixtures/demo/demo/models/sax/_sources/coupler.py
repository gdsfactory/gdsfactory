"""Uncompiled SAX example: a 2x2 directional coupler with wavelength-dependent coupling.

Ports follow gdsfactory's coupler: o1/o2 on the left (bottom, top), o3/o4 on the
right (top, bottom). Power coupling is linear in wavelength around 1.55 um.
"""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(
    wl: float = 1.55, coupling: float = 0.5, dk_dwl: float = 0.5, loss_dB: float = 0.0
) -> dict[tuple[str, str], jax.Array]:
    kappa = coupling + dk_dwl * (wl - 1.55)
    amplitude = 10 ** (-loss_dB / 20)
    through = amplitude * jnp.sqrt(1 - kappa)
    cross = 1j * amplitude * jnp.sqrt(kappa)
    return sax.reciprocal(
        {
            ("o1", "o4"): through,
            ("o2", "o3"): through,
            ("o1", "o3"): cross,
            ("o2", "o4"): cross,
        }
    )
