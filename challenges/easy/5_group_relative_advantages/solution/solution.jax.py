from functools import partial

import jax
import jax.numpy as jnp


# rewards is an array on the GPU; return grpo_advantages, rloo_advantages
@partial(jax.jit, static_argnames=("P", "G"))
def solve(rewards: jax.Array, eps: float, P: int, G: int) -> tuple:
    # Written as the definition; XLA fuses the two row reductions and the elementwise math, so
    # the [P, G] intermediates never reach memory.
    # Shift every group by its first reward first: deviations from the mean do not change, but a
    # constant group becomes exactly zero. Under jit, jnp.mean (and even jnp.sum(...) / G)
    # multiplies by a rounded 1 / G, so the mean of an unshifted constant group can be one ulp
    # off, and that error divided by eps would become a large advantage. The shift also keeps a
    # large common offset out of the sums.
    x = rewards - rewards[:, :1]
    d = x - jnp.mean(x, axis=1, keepdims=True)
    # Two-pass variance: squared deviations from the mean, which does not cancel the way
    # E[r^2] - E[r]^2 does when the spread is small next to the mean.
    std = jnp.sqrt(jnp.sum(d * d, axis=1, keepdims=True) / (G - 1))
    # RLOO: r_i - (sum - r_i) / (G - 1) simplifies to G / (G - 1) * (r_i - mean).
    return d / (std + eps), d * (G / (G - 1))
