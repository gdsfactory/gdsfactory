"""Uncompiled SAX example: reciprocal propagation, wavelength in micrometres."""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(wl=1.55, length=10.0, neff=2.34, loss_dB_cm=2.0):
    wl = jnp.asarray(wl, dtype=float)
    amplitude = 10 ** (-loss_dB_cm * length * 1e-4 / 20)
    transmission = amplitude * jnp.exp(-2j * jnp.pi * neff * length / wl)
    return sax.reciprocal({("o1", "o2"): transmission})
