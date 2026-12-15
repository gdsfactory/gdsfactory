"""Uncompiled SAX example: reciprocal propagation, wavelength in micrometres."""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(
    wl: float = 1.55, length: float = 10.0, neff: float = 2.34, loss_dB_cm: float = 2.0
) -> dict[tuple[str, str], jax.Array]:
    wl = jnp.asarray(wl, dtype=float)
    amplitude = 10 ** (-loss_dB_cm * length * 1e-4 / 20)
    transmission = amplitude * jnp.exp(-2j * jnp.pi * neff * length / wl)
    return sax.reciprocal({("o1", "o2"): transmission})
