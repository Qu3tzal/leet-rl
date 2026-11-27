from functools import partial

import jax
import jax.numpy as jnp


# next_probs, rewards, dones, log_probs are arrays on the GPU; return projected, loss
@partial(jax.jit, static_argnames=("B", "K"))
def solve(
    next_probs: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    log_probs: jax.Array,
    gamma: float,
    v_min: float,
    v_max: float,
    B: int,
    K: int,
) -> tuple:
    dz = (v_max - v_min) / (K - 1)
    # In units of atoms, source j lands at b_j = clamp(c + g j, 0, K - 1) (see the editorial).
    g = gamma * (1.0 - dones.astype(jnp.float32))
    c = (rewards - (1.0 - g) * v_min) / dz
    b = jnp.clip(c[:, None] + g[:, None] * jnp.arange(K, dtype=jnp.float32), 0.0, K - 1.0)

    # l = min(floor(b), K - 2) and frac = b - l: an integer b gives frac = 0 (all the mass on l),
    # and b = K - 1 gives l = K - 2, frac = 1. No l == u case, and l + 1 is always a valid atom.
    lower = jnp.minimum(jnp.floor(b), K - 2.0)
    frac = b - lower
    to_upper = next_probs * frac
    to_lower = next_probs - to_upper

    # The projection is a segment sum: every (row, source) pair adds its two pieces to the flat
    # segments i * K + l and i * K + l + 1. XLA lowers it to one fused scatter-add kernel.
    segment = jnp.arange(B, dtype=jnp.int32)[:, None] * K + lower.astype(jnp.int32)
    projected = jax.ops.segment_sum(
        jnp.concatenate([to_lower.ravel(), to_upper.ravel()]),
        jnp.concatenate([segment.ravel(), segment.ravel() + 1]),
        num_segments=B * K,
    ).reshape(B, K)
    loss = -jnp.vdot(projected, log_probs) / B
    return projected, loss.reshape(1)
