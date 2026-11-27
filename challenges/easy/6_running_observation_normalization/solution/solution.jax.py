from functools import partial

import jax
import jax.numpy as jnp


# obs, mean, var, count are arrays on the GPU; return mean, var, count, normalized
@partial(jax.jit, static_argnames=("B", "D"))
def solve(
    obs: jax.Array,
    mean: jax.Array,
    var: jax.Array,
    count: jax.Array,
    clip: float,
    eps: float,
    B: int,
    D: int,
) -> tuple:
    # jnp.var is a true two-pass variance (mean first, then mean squared deviation), so it is
    # stable at large offsets; ddof defaults to 0, the population variance.
    batch_mean = jnp.mean(obs, axis=0)
    batch_var = jnp.var(obs, axis=0)
    # Chan et al.'s merge on [D]-sized vectors (count has shape [1] and broadcasts).
    delta = batch_mean - mean
    total = count + B
    new_mean = mean + delta * (B / total)
    new_var = (var * count + batch_var * B + delta * delta * (count * B / total)) / total
    # XLA fuses the subtraction, scaling and clip into a single pass that writes the output.
    normalized = jnp.clip((obs - new_mean) * jax.lax.rsqrt(new_var + eps), -clip, clip)
    return new_mean, new_var, total, normalized
