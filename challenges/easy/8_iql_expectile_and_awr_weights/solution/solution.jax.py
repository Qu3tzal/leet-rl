from functools import partial

import jax
import jax.numpy as jnp


# q1, q2, v are arrays on the GPU; return value_loss, weights
@partial(jax.jit, static_argnames=("B",))
def solve(
    q1: jax.Array,
    q2: jax.Array,
    v: jax.Array,
    tau: float,
    beta: float,
    max_weight: float,
    B: int,
) -> tuple:
    # tau, beta and max_weight are traced (not static), so new values do not recompile.
    u = jnp.minimum(q1, q2) - v
    value_loss = jnp.mean(jnp.where(u < 0, 1.0 - tau, tau) * u * u)
    # exp may overflow to inf; jnp.minimum(inf, max_weight) is max_weight.
    weights = jnp.minimum(jnp.exp(beta * u), max_weight)
    # The plain formulas are enough: XLA fuses the reduction and the elementwise output into one
    # multi-output kernel that reads q1, q2 and v once and returns both the weights and 4,096
    # partial sums. Tiny kernels then compute 1 - tau, add up the partials and divide by B.
    return value_loss.reshape(1), weights
