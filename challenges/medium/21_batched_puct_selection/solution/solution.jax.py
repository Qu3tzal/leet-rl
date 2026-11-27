from functools import partial

import jax
import jax.numpy as jnp


# visit_counts, value_sums, priors, legal, fpu_values are arrays on the GPU; return actions
@partial(jax.jit, static_argnames=("B", "A"))
def solve(
    visit_counts: jax.Array,
    value_sums: jax.Array,
    priors: jax.Array,
    legal: jax.Array,
    fpu_values: jax.Array,
    c_puct: float,
    B: int,
    A: int,
) -> jax.Array:
    # The batched-MCTS idiom of DeepMind's mctx: score every child of every node with array ops
    # and take a masked argmax. XLA fuses this into a reduction for the parent count and a second,
    # (value, index) reduction for the argmax: the score matrix never reaches memory.
    n = visit_counts.astype(jnp.float32)
    explore = c_puct * jnp.sqrt(jnp.sum(n, axis=1, keepdims=True))
    q = jnp.where(visit_counts > 0, value_sums / jnp.maximum(n, 1.0), fpu_values[:, None])
    score = jnp.where(legal != 0, q + explore * priors / (n + 1.0), -jnp.inf)
    # jnp.argmax returns the first maximal index: the lowest index wins ties.
    return jnp.argmax(score, axis=1).astype(jnp.int32)
