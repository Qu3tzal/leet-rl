import math
from functools import partial

import jax
import jax.numpy as jnp

LOG_2 = math.log(2.0)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


# mean, log_std, noise, action_scale, action_bias are arrays on the GPU; return actions, log_probs
@partial(jax.jit, static_argnames=("B", "D"))
def solve(
    mean: jax.Array,
    log_std: jax.Array,
    noise: jax.Array,
    action_scale: jax.Array,
    action_bias: jax.Array,
    log_std_min: float,
    log_std_max: float,
    B: int,
    D: int,
) -> tuple:
    # Plain math: XLA fuses the elementwise chain and the row sum into one multi-output fusion,
    # so the inputs are read once and both outputs are written once.
    ls = jnp.clip(log_std, log_std_min, log_std_max)
    u = mean + jnp.exp(ls) * noise
    actions = jnp.tanh(u) * action_scale + action_bias
    # -log(1 - tanh(u)^2) = 2 (|u| + log(1 + exp(-2|u|)) - log 2): finite where 1 - tanh^2
    # rounds to 0. (u - mean) / std is the noise itself, so the Gaussian term uses it directly.
    abs_u = jnp.abs(u)
    neg_log_dtanh = 2.0 * (abs_u + jnp.log1p(jnp.exp(-2.0 * abs_u)) - LOG_2)
    per_dim = neg_log_dtanh - 0.5 * noise * noise - ls
    constant = jnp.sum(jnp.log(action_scale) + HALF_LOG_2PI)
    return actions, jnp.sum(per_dim, axis=1) - constant
