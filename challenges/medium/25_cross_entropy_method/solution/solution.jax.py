from functools import partial

import jax
import jax.numpy as jnp


# samples, returns, mean, std are arrays on the GPU; return mean, std
@partial(jax.jit, static_argnames=("k", "P", "S", "H", "D"))
def solve(
    samples: jax.Array,
    returns: jax.Array,
    mean: jax.Array,
    std: jax.Array,
    k: int,
    momentum: float,
    P: int,
    S: int,
    H: int,
    D: int,
) -> tuple:
    # lax.top_k works on the last axis, independently for every planner, and needs a static k:
    # that is why k is in static_argnames (JAX recompiles for every new k).
    _, elite_idx = jax.lax.top_k(returns, k)  # [P, k]
    # Gather only the elite sequences: [P, k, H, D].
    elites = jnp.take_along_axis(samples, elite_idx[:, :, None, None], axis=1)
    elite_mean = elites.mean(axis=1)
    # Population std, from deviations to the mean (jnp.std would do the same with ddof=0).
    elite_std = jnp.sqrt(jnp.mean(jnp.square(elites - elite_mean[:, None]), axis=1))
    # XLA fuses the gather, the reductions and the blends into very few kernels.
    new_mean = momentum * mean + (1.0 - momentum) * elite_mean
    new_std = momentum * std + (1.0 - momentum) * elite_std
    return new_mean, new_std
