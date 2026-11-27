from functools import partial

import jax
import jax.numpy as jnp


# log_probs, behavior_log_probs, episode_returns, lengths are arrays on the GPU; return weights, ess, loss
@partial(jax.jit, static_argnames=("N", "T"))
def solve(
    log_probs: jax.Array,
    behavior_log_probs: jax.Array,
    episode_returns: jax.Array,
    lengths: jax.Array,
    N: int,
    T: int,
) -> tuple:
    # Select the real steps (t < L_n); multiplying by a 0/1 mask would turn the inf that
    # log pi - log mu reaches on the huge padding values into NaN.
    valid = jnp.arange(T)[None, :] < lengths[:, None]
    # XLA fuses the comparison, the subtraction and both row sums into one reduction that reads
    # each [N, T] input once: the same single pass a hand-written kernel makes.
    log_w = jnp.where(valid, log_probs - behavior_log_probs, 0.0).sum(axis=1)
    log_lik = jnp.where(valid, log_probs, 0.0).sum(axis=1)
    w = jax.nn.softmax(log_w)  # subtracts the max: no overflow, no 0 / 0
    ess = 1.0 / jnp.sum(w * w)
    loss = -jnp.sum(w * episode_returns * log_lik)
    return w, ess.reshape(1), loss.reshape(1)
