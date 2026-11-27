from functools import partial

import jax
import jax.numpy as jnp


# q_pi, dq_da, pi_actions, data_actions are arrays on the GPU; return loss, grad_actions
@partial(jax.jit, static_argnames=("B", "D"))
def solve(
    q_pi: jax.Array,
    dq_da: jax.Array,
    pi_actions: jax.Array,
    data_actions: jax.Array,
    alpha: float,
    B: int,
    D: int,
) -> tuple:
    # The gradient is written in closed form, so nothing here is differentiated and lambda needs
    # no stop_gradient. (Through jax.grad, the official .detach() would be jax.lax.stop_gradient.)
    lmbda = alpha / jnp.mean(jnp.abs(q_pi))
    diff = pi_actions - data_actions
    loss = -lmbda * jnp.mean(q_pi) + jnp.mean(diff * diff)
    grad = (2.0 / (B * D)) * diff - (lmbda / B) * dq_da
    # XLA fuses this into the ideal plan: one reduction over q_pi, then a single multi-output
    # kernel that reads dq_da, pi_actions and data_actions once, writes grad and reduces diff^2.
    return loss.reshape(1), grad
