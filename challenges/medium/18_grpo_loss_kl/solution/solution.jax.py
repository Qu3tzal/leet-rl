from functools import partial

import jax
import jax.numpy as jnp


# eps_low, eps_high and beta are fixed hyperparameters of a training run, so they are static
# too: compiled in as constants, instead of being copied from the host to the GPU on every call
# (three small transfers plus the tiny kernels that consume them: ~0.15 ms per call here). The
# price is one compilation per distinct value, which a training run pays once.
# log_probs, old_log_probs, ref_log_probs, advantages, mask are arrays on the GPU; return loss
@partial(jax.jit, static_argnames=("eps_low", "eps_high", "beta", "aggregation", "B", "L"))
def solve(
    log_probs: jax.Array,
    old_log_probs: jax.Array,
    ref_log_probs: jax.Array,
    advantages: jax.Array,
    mask: jax.Array,
    eps_low: float,
    eps_high: float,
    beta: float,
    aggregation: int,
    B: int,
    L: int,
) -> jax.Array:
    # Written as plain array math: XLA fuses the elementwise producers into the row reductions
    # that consume them (one "input_reduce_fusion" kernel), so no [B, L] temporary is ever
    # written to memory. aggregation is a Python branch, taken at trace time.
    valid = mask != 0
    adv = advantages[:, None]
    ratio = jnp.exp(log_probs - old_log_probs)
    clipped = jnp.clip(ratio, 1.0 - eps_low, 1.0 + eps_high)
    surrogate = jnp.minimum(ratio * adv, clipped * adv)
    log_rho = ref_log_probs - log_probs
    kl = jnp.exp(log_rho) - log_rho - 1.0
    # Select, do not multiply: padding may hold values whose exp overflows (0 * inf = NaN).
    token_loss = jnp.where(valid, beta * kl - surrogate, 0.0)
    row_sum = token_loss.sum(axis=1)
    row_count = valid.sum(axis=1, dtype=jnp.float32)
    if aggregation == 0:  # GRPO: mean over sequences of each sequence's token mean
        loss = jnp.mean(row_sum / row_count)
    else:  # DAPO token-level: total over all response tokens / their number
        loss = row_sum.sum() / row_count.sum()
    return loss.reshape(1)
