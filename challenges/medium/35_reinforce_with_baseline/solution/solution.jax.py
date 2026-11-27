from functools import partial

import jax
import jax.numpy as jnp


# rewards, values, log_probs, lengths are arrays on the GPU; return returns, policy_loss, value_loss
@partial(jax.jit, static_argnames=("N", "T"))
def solve(
    rewards: jax.Array,
    values: jax.Array,
    log_probs: jax.Array,
    lengths: jax.Array,
    gamma: float,
    eps: float,
    N: int,
    T: int,
) -> tuple:
    valid = jnp.arange(T)[None, :] < lengths[:, None]
    # Select, never multiply: zeros replace the padding garbage, so the returns there come out 0.
    r = jnp.where(valid, rewards, 0.0)

    # A segment of steps maps "the return just after it" x to s + decay * x. Composition is
    # associative, so all returns-to-go come from one parallel scan along each row (axis 1, the
    # time axis of the batch-major layout). In a reverse scan the later segment comes first.
    def compose(later, earlier):
        later_decay, later_sum = later
        decay, s = earlier
        return decay * later_decay, s + decay * later_sum

    _, returns = jax.lax.associative_scan(
        compose, (jnp.full_like(r, gamma), r), reverse=True, axis=1
    )

    # Batch statistics over the K valid steps, centered in two passes (XLA fuses each pass into
    # one reduction kernel). JAX has no float64 by default; centered float32 sums are accurate.
    K = lengths.sum().astype(jnp.float32)
    A = jnp.where(valid, returns - values, 0.0)
    mean = A.sum() / K
    D = jnp.where(valid, A - mean, 0.0)
    var = (D * D).sum() / K  # population variance
    lp = jnp.where(valid, log_probs, 0.0)
    policy_loss = -(lp * D).sum() / (K * (jnp.sqrt(var) + eps))
    value_loss = var + mean * mean  # mean of A^2
    return returns, policy_loss.reshape(1), value_loss.reshape(1)
