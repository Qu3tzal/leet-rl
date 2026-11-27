import math
from functools import partial

import jax
import jax.numpy as jnp


def _merge_lse(a, b):
    # The online log-sum-exp as a monoid: a pair (m, s) stands for log(s) + m, i.e. the scores
    # it summarizes have max m and sum of exp(score - m) equal to s. Merging rescales both sums to
    # the larger max. (-inf, 0) is the identity; the guard keeps -inf - (-inf) from making NaN.
    (m1, s1), (m2, s2) = a, b
    m = jnp.maximum(m1, m2)
    shift = jnp.where(m == -jnp.inf, 0.0, m)
    return m, s1 * jnp.exp(m1 - shift) + s2 * jnp.exp(m2 - shift)


# q_rand, q_curr, log_pi_curr, q_next, log_pi_next, q_data are arrays on the GPU; return penalty
@partial(jax.jit, static_argnames=("action_dim", "B", "M"))
def solve(
    q_rand: jax.Array,
    q_curr: jax.Array,
    log_pi_curr: jax.Array,
    q_next: jax.Array,
    log_pi_next: jax.Array,
    q_data: jax.Array,
    action_dim: int,
    temperature: float,
    alpha: float,
    B: int,
    M: int,
) -> jax.Array:
    # Under jit, XLA fuses the concatenate and the elementwise ops into the reduction's input:
    # the [B, 3M] scores are never written to memory.
    scores = (
        jnp.concatenate(
            [q_rand - action_dim * math.log(0.5), q_curr - log_pi_curr, q_next - log_pi_next],
            axis=1,
        )
        / temperature
    )
    # jax.nn.logsumexp would be two reductions (the row max, then the sum of exp(x - max)), each
    # reading all five inputs: 0.9 ms. One variadic lax.reduce with the (m, s) monoid reads them
    # once. Each score enters as the pair (x, 1).
    m, s = jax.lax.reduce(
        (scores, jnp.ones_like(scores)),
        (jnp.float32(-jnp.inf), jnp.float32(0.0)),
        _merge_lse,
        (1,),
    )
    soft_max_q = temperature * (m + jnp.log(s))
    # Subtract q_data per row before averaging, so large Q values cancel before the long sum.
    return (alpha * jnp.mean(soft_max_q - q_data)).reshape(1)
