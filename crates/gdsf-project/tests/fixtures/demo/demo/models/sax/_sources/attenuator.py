"""Uncompiled SAX example: flat reciprocal attenuation in dB."""

import jax
import jax.numpy as jnp
import sax


@jax.jit
def model(wl: float = 1.55, loss_dB: float = 3.0) -> dict[tuple[str, str], jax.Array]:
    wl = jnp.asarray(wl, dtype=float)
    transmission = (10 ** (-loss_dB / 20)) + 0j * wl
    return sax.reciprocal({("o1", "o2"): transmission})
