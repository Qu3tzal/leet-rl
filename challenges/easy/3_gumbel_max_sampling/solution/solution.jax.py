from functools import partial

import jax
import jax.numpy as jnp


# logits, gumbel are arrays on the GPU; return actions, log_probs
@partial(jax.jit, static_argnames=("B", "A"))
def solve(logits: jax.Array, gumbel: jax.Array, B: int, A: int) -> tuple:
    # This is exactly how jax.random.categorical samples: argmax of logits plus Gumbel noise.
    # jnp.argmax returns the first maximal index, and int32 without 64-bit mode.
    actions = jnp.argmax(logits + gumbel, axis=1)
    # Numerically stable log-softmax at the sampled action: subtract the row max m before exp,
    # so logits of +-1,000 neither overflow nor underflow, and compute (x[a] - m) - log(sum)
    # rather than x[a] - jax.nn.logsumexp(x), which first rounds m + log(sum) to an ulp of |m|.
    # XLA fuses the add into the argmax reduction and the max and exp-sum into reductions over
    # the same rows, so no [B, A] temporary is written.
    m = jnp.max(logits, axis=1)
    log_z = jnp.log(jnp.sum(jnp.exp(logits - m[:, None]), axis=1))
    picked = jnp.take_along_axis(logits, actions[:, None], axis=1)[:, 0]
    return actions.astype(jnp.int32), (picked - m) - log_z
