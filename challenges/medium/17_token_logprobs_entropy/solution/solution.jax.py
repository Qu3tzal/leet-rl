from functools import partial

import jax
import jax.numpy as jnp

# Identity of the merge below: merging it with any state returns that state exactly. A finite
# maximum, not -inf, because (-inf) - (-inf) = NaN when two empty states meet.
EMPTY = -1e30


def merge(a, b):
    """Combines the online-softmax states of two disjoint sets of logits. A state is (m, z, s):
    the maximum m, z = sum exp(x - m) and s = sum exp(x - m) * (x - m). Moving a state to the
    larger maximum M scales both sums by exp(m - M), and s also gains (m - M) * z."""
    am, az, a_s = a
    bm, bz, b_s = b
    M = jnp.maximum(am, bm)
    ea, eb = jnp.exp(am - M), jnp.exp(bm - M)
    return M, ea * az + eb * bz, ea * (a_s + (am - M) * az) + eb * (b_s + (bm - M) * bz)


# logits, tokens are arrays on the GPU; return log_probs, entropy
@partial(jax.jit, static_argnames=("N", "V"))
def solve(logits: jax.Array, tokens: jax.Array, temperature: float, N: int, V: int) -> tuple:
    x = logits.astype(jnp.float32) * (1.0 / temperature)
    # merge is associative, so the whole row reduces in ONE variadic lax.reduce: each element
    # starts as the state (x, 1, 0) and XLA combines states in whatever tree order it likes,
    # reading the bf16 logits once. (Written as max, then two sums of exp(x - m), XLA needs a
    # second pass over the logits for the sums: about 40% slower here.)
    m, z, s = jax.lax.reduce(
        (x, jnp.ones_like(x), jnp.zeros_like(x)),
        (jnp.float32(EMPTY), jnp.float32(0.0), jnp.float32(0.0)),
        merge,
        (1,),
    )
    log_z = jnp.log(z)  # z >= 1: the maximum contributes exp(0)
    # The token's logit straight from the bf16 input, scaled exactly like the rest.
    x_tok = jnp.take_along_axis(logits, tokens[:, None], axis=-1)[:, 0].astype(jnp.float32)
    x_tok = x_tok * (1.0 / temperature)
    # H = log z - E[x - m]: both terms are >= 0, so nothing cancels for peaked rows.
    return (x_tok - m) - log_z, log_z - s / z
