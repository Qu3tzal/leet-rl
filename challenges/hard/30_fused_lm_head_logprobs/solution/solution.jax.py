from functools import partial

import jax
import jax.numpy as jnp


# hidden, weight, tokens are arrays on the GPU; return log_probs, entropy
@partial(jax.jit, static_argnames=("N", "H", "V"))
def solve(
    hidden: jax.Array,
    weight: jax.Array,
    tokens: jax.Array,
    temperature: float,
    N: int,
    H: int,
    V: int,
) -> tuple:
    # The fused kernel's loop, one level up: scan over vocabulary chunks, carrying the running
    # (max, sum of exps, sum of (z - max) exps) of every token. Only one [N, C] chunk of logits
    # exists at a time (64 MB for the performance test) instead of all [N, V] (512 MB).
    C = min(V, max(128, 2**24 // N))
    n_chunks = -(-V // C)
    # Pad the vocabulary to whole chunks (a no-op when C divides V); the padding is masked below.
    w = jnp.pad(weight, ((0, n_chunks * C - V), (0, 0))).reshape(n_chunks, C, H)
    inv_temp = 1.0 / temperature

    def step(carry, chunk):
        m, s, u = carry
        w_c, first = chunk
        # bf16 operands, float32 accumulation and result: the tensor-core GEMM of one chunk.
        z = jnp.dot(hidden, w_c.T, preferred_element_type=jnp.float32) * inv_temp
        valid = (first + jnp.arange(C)) < V
        z = jnp.where(valid, z, -jnp.inf)  # padding columns must not count
        m_new = jnp.maximum(m, z.max(axis=1))
        alpha = jnp.exp(m - m_new)  # rescales the old sums to the new max
        d = z - m_new[:, None]
        e = jnp.exp(d)
        u = alpha * (u + (m - m_new) * s) + jnp.where(valid, d * e, 0.0).sum(axis=1)
        s = alpha * s + e.sum(axis=1)
        return (m_new, s, u), None

    zeros = jnp.zeros((N,), jnp.float32)
    # m starts at a finite -1e30: with -inf the first rescale would compute 0 * -inf = NaN.
    init = (jnp.full((N,), -1e30, jnp.float32), zeros, zeros)
    (m, s, u), _ = jax.lax.scan(step, init, (w, jnp.arange(n_chunks) * C))

    # The target logit is one dot product per token: gather its weight row instead of
    # searching every chunk for it.
    tgt = (
        jnp.einsum("nh,nh->n", hidden, weight[tokens], preferred_element_type=jnp.float32)
        * inv_temp
    )
    log_s = jnp.log(s)
    return tgt - m - log_s, log_s - u / s
