from functools import partial

import jax
import jax.numpy as jnp


# Q, states, actions, rewards, next_states, dones are arrays on the GPU; return Q
@partial(jax.jit, static_argnames=("T", "N", "S", "A"))
def solve(
    Q: jax.Array,
    states: jax.Array,
    actions: jax.Array,
    rewards: jax.Array,
    next_states: jax.Array,
    dones: jax.Array,
    alpha: float,
    gamma: float,
    T: int,
    N: int,
    S: int,
    A: int,
) -> jax.Array:
    # One agent, one transition: the textbook update, written for a single [S, A] table.
    def update(q, s, a, r, s2, not_done):
        target = r + gamma * not_done * q[s2].max()
        return q.at[s, a].add(alpha * (target - q[s, a]))

    # vmap runs it for all N agents at once; scan carries the tables through the T steps in order.
    # XLA compiles the scan into a loop on the device (no Python per step) and updates the carried
    # tables in place. Unrolling 4 steps per iteration amortizes the loop's per-iteration cost.
    def step(tables, transition):
        return jax.vmap(update)(tables, *transition), None

    not_done = 1.0 - dones.astype(jnp.float32)
    xs = (states, actions, rewards, next_states, not_done)
    Q, _ = jax.lax.scan(step, Q, xs, unroll=4)
    return Q
