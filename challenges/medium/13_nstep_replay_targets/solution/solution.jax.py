from functools import partial

import jax
import jax.numpy as jnp


# rewards, dones, bootstrap_q, indices are arrays on the GPU; return targets
@partial(jax.jit, static_argnames=("n", "C", "B"))
def solve(
    rewards: jax.Array,
    dones: jax.Array,
    bootstrap_q: jax.Array,
    indices: jax.Array,
    n: int,
    gamma: float,
    C: int,
    B: int,
) -> jax.Array:
    # Visit the samples in slot order, so that neighbouring windows share memory sectors.
    starts, perm = jax.lax.sort_key_val(indices, jnp.arange(B, dtype=jnp.int32))
    # The [B, n] window formulation: n is static, so XLA sees fixed shapes and fuses the gathers
    # with the reductions that consume them.
    k = jnp.arange(n, dtype=jnp.int32)
    slots = starts[:, None] + k
    slots = jnp.where(slots >= C, slots - C, slots)  # wrap-around: start < C and k < n <= C
    first_done = jnp.where(dones[slots] != 0, k, n).min(axis=1)  # n if the window has no done
    r = jnp.where(k <= first_done[:, None], rewards[slots], 0.0)
    # gamma^0, ..., gamma^n as a running product: exact to a few ulps, and 0^0 = 1.
    discount = jnp.cumprod(jnp.full((n + 1,), gamma, jnp.float32).at[0].set(1.0))
    q = bootstrap_q[slots[:, -1]]
    g = (r * discount[:n]).sum(axis=1) + jnp.where(first_done == n, discount[n] * q, 0.0)
    # Undo the sort: sample perm[j] was processed at position j.
    return jnp.zeros_like(g).at[perm].set(g)
