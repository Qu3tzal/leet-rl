from functools import partial

import jax
import jax.numpy as jnp


# pred, taus, target are arrays on the GPU; return loss
@partial(jax.jit, static_argnames=("B", "N", "M"))
def solve(
    pred: jax.Array,
    taus: jax.Array,
    target: jax.Array,
    kappa: float,
    B: int,
    N: int,
    M: int,
) -> jax.Array:
    # Written as [B, N, M] broadcasts, but never materialized: XLA fuses every elementwise op into
    # the reduction over the targets, so each pair is computed in registers and summed right away.
    u = target[:, None, :] - pred[:, :, None]
    a = jnp.abs(u)
    # Branch-free Huber: with q = min(|u|, kappa), q * (|u| - q / 2) is u^2 / 2 when |u| <= kappa
    # and kappa * (|u| - kappa / 2) otherwise.
    q = jnp.minimum(a, kappa)
    huber = q * (a - 0.5 * q)
    weight = jnp.where(u < 0, 1.0 - taus[:, :, None], taus[:, :, None])
    # Reduce over the targets first (a short, contiguous reduction per (b, i)), then over the rest.
    per_quantile = jnp.sum(weight * huber, axis=2)
    return (jnp.sum(per_quantile) / (kappa * M * B)).reshape(1)
