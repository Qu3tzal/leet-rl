import math
from functools import partial

import jax
import jax.numpy as jnp

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


# mean, log_std, actions, returns, values, q_data, q_pi are arrays on the GPU; return weights, loss
@partial(jax.jit, static_argnames=("mode", "B", "D", "M"))
def solve(
    mean: jax.Array,
    log_std: jax.Array,
    actions: jax.Array,
    returns: jax.Array,
    values: jax.Array,
    q_data: jax.Array,
    q_pi: jax.Array,
    beta: float,
    max_weight: float,
    mode: int,
    B: int,
    D: int,
    M: int,
) -> tuple:
    # The textbook expressions: XLA fuses the elementwise math into the row reductions, so the
    # [B, D] tensors are read once, and the batch softmax becomes a few small reductions.
    z = (actions - mean) * jnp.exp(-log_std)
    log_prob = jnp.sum(-0.5 * z * z - log_std, axis=1) - D * HALF_LOG_2PI
    # `mode` is static, so each jit specialization contains only one branch.
    if mode == 0:
        weights = jnp.exp(jnp.minimum((returns - values) / beta, jnp.log(max_weight)))
    else:
        # jax.nn.softmax subtracts the max before exponentiating, so it cannot overflow.
        weights = B * jax.nn.softmax((q_data - jnp.mean(q_pi, axis=1)) / beta)
    # In a training step the weights are constants: only log_prob carries gradient to the
    # policy. stop_gradient changes nothing in this forward pass, but it belongs in real code.
    weights = jax.lax.stop_gradient(weights)
    loss = -jnp.mean(weights * log_prob)
    return weights, loss.reshape(1)
