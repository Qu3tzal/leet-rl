from functools import partial

import jax
import jax.numpy as jnp


# agent_qs, states, hyper_w1_weight, hyper_w1_bias, hyper_b1_weight, hyper_b1_bias, hyper_wf_weight, hyper_wf_bias, v1_weight, v1_bias, v2_weight, v2_bias are arrays on the GPU; return q_tot
@partial(jax.jit, static_argnames=("B", "A", "S", "E"))
def solve(
    agent_qs: jax.Array,
    states: jax.Array,
    hyper_w1_weight: jax.Array,
    hyper_w1_bias: jax.Array,
    hyper_b1_weight: jax.Array,
    hyper_b1_bias: jax.Array,
    hyper_wf_weight: jax.Array,
    hyper_wf_bias: jax.Array,
    v1_weight: jax.Array,
    v1_bias: jax.Array,
    v2_weight: jax.Array,
    v2_bias: jax.Array,
    B: int,
    A: int,
    S: int,
    E: int,
) -> jax.Array:
    # The four hypernetworks read the same state, so they are one [S, A*E + 3E] layer.
    w_cat = jnp.concatenate([hyper_w1_weight, hyper_b1_weight, hyper_wf_weight, v1_weight], 1)
    b_cat = jnp.concatenate([hyper_w1_bias, hyper_b1_bias, hyper_wf_bias, v1_bias])

    # The mixing network of a single sample, exactly as in the paper: q is [A], s is [S].
    def mix(q, s):
        out = s @ w_cat + b_cat
        w1 = jnp.abs(out[: A * E]).reshape(A, E)
        hidden = jax.nn.elu(q @ w1 + out[A * E : (A + 1) * E])
        w_final = jnp.abs(out[(A + 1) * E : (A + 2) * E])
        v = jax.nn.relu(out[(A + 2) * E :]) @ v2_weight + v2_bias[0]
        return hidden @ w_final + v

    # vmap turns the per-sample matrix-vector product with w_cat into one [B, S] x [S, N] GEMM
    # and the per-sample [A] x [A, E] contraction into a batched one; XLA fuses the rest.
    return jax.vmap(mix)(agent_qs, states)
