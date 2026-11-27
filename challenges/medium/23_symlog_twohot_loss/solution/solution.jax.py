from functools import partial

import jax
import jax.numpy as jnp


# logits, targets are arrays on the GPU; return loss, prediction
@partial(jax.jit, static_argnames=("B", "K"))
def solve(logits: jax.Array, targets: jax.Array, low: float, high: float, B: int, K: int) -> tuple:
    delta = (high - low) / (K - 1)

    # DreamerV3's own JAX code builds the [B, K] two-hot target with one_hot and multiplies it by
    # log_softmax(logits). Only two of its entries are nonzero, so gather those two logits instead.
    y = jnp.sign(targets) * jnp.log1p(jnp.abs(targets))  # symlog
    u = jnp.clip((y - low) / delta, 0, K - 1)  # position on the bin grid, in bins
    k = jnp.minimum(jnp.floor(u), K - 2)  # the bin at or below y
    w = u - k  # weight of bin k + 1
    k = k.astype(jnp.int32)[:, None]
    x_lo = jnp.take_along_axis(logits, k, axis=1)[:, 0]
    x_hi = jnp.take_along_axis(logits, k + 1, axis=1)[:, 0]

    # Under jit, XLA fuses the exp into the reductions that consume it (the normalizer and the
    # bin-weighted sum become one multi-output reduction): no [B, K] softmax is stored.
    m = jnp.max(logits, axis=1)
    e = jnp.exp(logits - m[:, None])
    s = jnp.sum(e, axis=1)
    t = jnp.sum(e * jnp.arange(K, dtype=jnp.float32), axis=1)

    loss = (m - (x_lo + w * (x_hi - x_lo))) + jnp.log(s)
    mean = low + delta * (t / s)  # expected bin value, in symlog space
    prediction = jnp.sign(mean) * jnp.expm1(jnp.abs(mean))  # symexp
    return loss, prediction
