from functools import partial

import jax
import jax.numpy as jnp


def compose(later, earlier):
    # Step t is the affine map x -> d_t + c_t * x. With reverse=True, associative_scan combines
    # the accumulated later part with the next earlier element as fn(later, earlier), so this
    # returns earlier o later: x -> d_e + c_e * (d_l + c_l * x).
    c_l, d_l = later
    c_e, d_e = earlier
    return c_e * c_l, d_e + c_e * d_l


# rewards, values, terminated, truncated, final_values, last_values are arrays on the GPU; return advantages, returns
@partial(jax.jit, static_argnames=("T", "N"))
def solve(
    rewards: jax.Array,
    values: jax.Array,
    terminated: jax.Array,
    truncated: jax.Array,
    final_values: jax.Array,
    last_values: jax.Array,
    gamma: float,
    lam: float,
    T: int,
    N: int,
) -> tuple:
    term = terminated != 0
    trunc = truncated != 0
    next_v = jnp.concatenate([values[1:], last_values[None]], axis=0)
    # Selects, not masks: final_values is garbage (NaN, inf) where truncated = 0, and
    # 0 * NaN = NaN would poison the result. Terminated wins over truncated.
    next_v = jnp.where(term, 0.0, jnp.where(trunc, final_values, next_v))
    d = rewards + gamma * next_v - values
    c = jnp.where(term | trunc, 0.0, gamma * lam)
    # A work-efficient parallel scan along time (XLA's odd/even recursion: O(T) work, O(log T)
    # depth), independent across environments. The scanned d_t is A_t, the composition of the
    # maps of steps t .. T-1 applied to A_T = 0.
    _, advantages = jax.lax.associative_scan(compose, (c, d), reverse=True, axis=0)
    return advantages, advantages + values
