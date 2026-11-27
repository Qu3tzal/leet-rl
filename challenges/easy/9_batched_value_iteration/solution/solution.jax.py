from functools import partial

import jax
import jax.numpy as jnp

# Half of the RTX 4090's 72 MB L2 cache: a chunk of MDPs this size stays in L2 across backups.
CHUNK_BYTES = 36 << 20


def value_iteration(P, R, gamma, K):
    """K synchronous backups of a batch of MDPs. fori_loop keeps the loop on the device."""

    def backup(_, v):
        return jnp.max(R + gamma * jnp.einsum("msan,mn->msa", P, v), axis=2)

    return jax.lax.fori_loop(0, K, backup, jnp.zeros(P.shape[:2], jnp.float32))


# P, R are arrays on the GPU; return V
@partial(jax.jit, static_argnames=("K", "M", "S", "A"))
def solve(P: jax.Array, R: jax.Array, gamma: float, K: int, M: int, S: int, A: int) -> jax.Array:
    # Every backup reads all of P. lax.map solves the MDPs one L2-sized chunk at a time, so the
    # K - 1 re-reads of a chunk come from L2 rather than DRAM. The remainder is one more call.
    chunk = max(1, min(M, CHUNK_BYTES // (S * A * S * 4)))
    n = M // chunk
    head = jax.lax.map(
        lambda pr: value_iteration(pr[0], pr[1], gamma, K),
        (P[: n * chunk].reshape(n, chunk, S, A, S), R[: n * chunk].reshape(n, chunk, S, A)),
    ).reshape(n * chunk, S)
    if n * chunk == M:
        return head
    return jnp.concatenate([head, value_iteration(P[n * chunk :], R[n * chunk :], gamma, K)])
