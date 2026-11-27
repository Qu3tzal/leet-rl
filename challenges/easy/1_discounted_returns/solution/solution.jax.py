from functools import partial

import jax
import jax.numpy as jnp


# rewards, dones, bootstrap_values are arrays on the GPU; return returns
@partial(jax.jit, static_argnames=("T", "N"))
def solve(
    rewards: jax.Array,
    dones: jax.Array,
    bootstrap_values: jax.Array,
    gamma: float,
    T: int,
    N: int,
) -> jax.Array:
    disc = jnp.where(dones != 0, 0.0, gamma).astype(jnp.float32)
    # Fold the bootstrap into the last reward, so the scan starts from G_T = 0.
    r = rewards.at[T - 1].add(disc[T - 1] * bootstrap_values)

    # A span of steps t..s acts on the return after it as G_t = offset + scale * G_{s+1}.
    # Two adjacent spans compose into one span, and composition is associative, so
    # lax.associative_scan computes the composition for every suffix in O(log T) parallel
    # rounds. (lax.scan, the sequential idiom, runs one small kernel per step instead.)
    def compose(later, earlier):
        scale_l, offset_l = later
        scale_e, offset_e = earlier
        return scale_e * scale_l, offset_e + scale_e * offset_l

    _, returns = jax.lax.associative_scan(compose, (disc, r), reverse=True, axis=0)
    return returns
