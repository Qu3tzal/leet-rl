from functools import partial

import jax
import jax.numpy as jnp


# behaviour_log_probs, target_log_probs, rewards, values, bootstrap_value, dones are arrays on the GPU; return vs, pg_advantages
@partial(jax.jit, static_argnames=("T", "N"))
def solve(
    behaviour_log_probs: jax.Array,
    target_log_probs: jax.Array,
    rewards: jax.Array,
    values: jax.Array,
    bootstrap_value: jax.Array,
    dones: jax.Array,
    gamma: float,
    rho_bar: float,
    c_bar: float,
    lam: float,
    T: int,
    N: int,
) -> tuple:
    ratio = jnp.exp(target_log_probs - behaviour_log_probs)
    rho = jnp.minimum(ratio, rho_bar)
    c = lam * jnp.minimum(ratio, c_bar)
    discount = gamma * (1.0 - dones.astype(jnp.float32))
    next_values = jnp.concatenate([values[1:], bootstrap_value[None]], axis=0)
    td = rewards + discount * next_values - values

    # Step t is the affine map x -> rho_t td_t + (discount_t c_t) x, and A_t = vs_t - V(x_t)
    # applies the maps of steps t, t+1, ..., T-1 to 0. Composing affine maps is associative, so
    # all T compositions come out of a parallel scan in O(log T) depth. (rlax runs the same
    # recursion with a sequential lax.scan.)
    def compose(inner, outer):
        c_in, d_in = inner
        c_out, d_out = outer
        return c_out * c_in, d_out + c_out * d_in

    _, acc = jax.lax.associative_scan(compose, (discount * c, rho * td), reverse=True, axis=0)

    # pg_t = rho_t (r_t + discount_t vs_{t+1} - V(x_t)) = rho_t (td_t + discount_t A_{t+1}),
    # with A_T = 0 because vs_T = V(x_T).
    acc_next = jnp.concatenate([acc[1:], jnp.zeros_like(bootstrap_value)[None]], axis=0)
    return values + acc, rho * (td + discount * acc_next)
