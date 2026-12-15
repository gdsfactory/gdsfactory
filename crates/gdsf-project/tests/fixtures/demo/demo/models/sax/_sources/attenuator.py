"""Uncompiled SAX example: flat reciprocal attenuation in dB."""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(wl=1.55, loss_dB=3.0):
    wl = jnp.asarray(wl, dtype=float)
    transmission = (10 ** (-loss_dB / 20)) + 0j * wl
    return sax.reciprocal({("o1", "o2"): transmission})
