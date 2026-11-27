from functools import partial

import jax
import jax.numpy as jnp


# rewards, values, dones, last_values are arrays on the GPU; return advantages, returns
@partial(jax.jit, static_argnames=("T", "N"))
def solve(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    last_values: jax.Array,
    gamma: float,
    lam: float,
    T: int,
    N: int,
) -> tuple:
    m = 1.0 - dones.astype(jnp.float32)
    next_values = jnp.concatenate([values[1:], last_values[None]], axis=0)
    delta = rewards + gamma * m * next_values - values
    coef = gamma * lam * m

    # Step t is the affine map x -> delta_t + coef_t * x, and A_t applies the maps of steps
    # t, t+1, ..., T-1 to 0. Composing affine maps is associative, so all T compositions can be
    # computed as a parallel scan in O(log T) depth instead of a T-step loop.
    def compose(inner, outer):
        c_in, d_in = inner
        c_out, d_out = outer
        return c_out * c_in, d_out + c_out * d_in

    _, advantages = jax.lax.associative_scan(compose, (coef, delta), reverse=True, axis=0)
    return advantages, advantages + values
