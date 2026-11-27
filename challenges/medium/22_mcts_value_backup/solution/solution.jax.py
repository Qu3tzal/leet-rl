from functools import partial

import jax
import jax.numpy as jnp


# visit_counts, value_sums, paths, leaf_values are arrays on the GPU; return visit_counts, value_sums
@partial(jax.jit, static_argnames=("M", "B", "D"))
def solve(
    visit_counts: jax.Array,
    value_sums: jax.Array,
    paths: jax.Array,
    leaf_values: jax.Array,
    M: int,
    B: int,
    D: int,
) -> tuple:
    valid = paths >= 0
    leaf = valid.sum(axis=1, keepdims=True) - 1  # L_b
    depth = jnp.arange(D)
    # +v at the leaf and every even number of levels above it, -v elsewhere.
    update = jnp.where((leaf - depth) % 2 == 0, leaf_values[:, None], -leaf_values[:, None])
    # The whole backup is one scatter-add of the B x D (node, update) pairs. JAX, like NumPy,
    # wraps negative indices, so the -1 padding would update node M - 1: send it to index M
    # instead, which is out of bounds and dropped by mode="drop".
    nodes = jnp.where(valid, paths, M)
    value_sums = value_sums.at[nodes].add(update, mode="drop")
    visit_counts = visit_counts.at[nodes].add(valid.astype(jnp.int32), mode="drop")
    return visit_counts, value_sums
