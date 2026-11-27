from functools import partial

import jax
import jax.numpy as jnp


# tree, update_indices, new_priorities, targets are arrays on the GPU; return tree, indices
@partial(jax.jit, static_argnames=("C", "U", "B"))
def solve(
    tree: jax.Array,
    update_indices: jax.Array,
    new_priorities: jax.Array,
    targets: jax.Array,
    C: int,
    U: int,
    B: int,
) -> tuple:
    leaves = tree[C:].at[update_indices].set(new_priorities)
    # JAX arrays are immutable, so rebuild the tree functionally from one prefix sum (int32 is
    # exact: the total is below 2^31). Node i at depth d = floor(log2 i) covers the span = C >> d
    # leaves starting at lo = i * span - C, so it is a difference of two exclusive prefix sums.
    prefix = jnp.cumsum(leaves, dtype=jnp.int32)
    excl = jnp.concatenate([jnp.zeros(1, jnp.int32), prefix])
    i = jnp.arange(1, C, dtype=jnp.int32)
    span = C >> (31 - jax.lax.clz(i))  # 31 - clz(i) = floor(log2 i)
    lo = i * span - C
    internal = excl[lo + span] - excl[lo]
    new_tree = jnp.concatenate([jnp.zeros(1, jnp.int32), internal, leaves])
    # The descent finds the smallest slot whose inclusive prefix sum exceeds the target, which is
    # a right-sided binary search in the prefix sums. The default method runs the log2(C) search
    # steps as a while loop; "scan_unrolled" emits them as straight-line code, which halved the
    # time of the whole solution on the performance test (RTX 4090).
    indices = jnp.searchsorted(prefix, targets, side="right", method="scan_unrolled")
    indices = indices.astype(jnp.int32)
    return new_tree, indices
