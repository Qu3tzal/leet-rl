from functools import partial

import jax
import jax.numpy as jnp


# states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2 are arrays on the GPU; return actor_loss, grad_Wa1, grad_ba1, grad_Wa2, grad_ba2
@partial(jax.jit, static_argnames=("B", "S", "D", "H"))
def solve(
    states: jax.Array,
    Wa1: jax.Array,
    ba1: jax.Array,
    Wa2: jax.Array,
    ba2: jax.Array,
    Wq1: jax.Array,
    bq1: jax.Array,
    wq2: jax.Array,
    bq2: jax.Array,
    max_action: float,
    B: int,
    S: int,
    D: int,
    H: int,
) -> tuple:
    # The idiomatic JAX actor update (as in CleanRL's ddpg_continuous_action_jax.py): write the
    # loss as a function of the actor's parameters only and let value_and_grad derive the
    # backward pass. The critic's parameters are closed over as constants, so no gradient is
    # computed for them, but the gradient still flows through the critic into the action.
    def loss_fn(actor):
        w1, b1, w2, b2 = actor
        a = max_action * jnp.tanh(jax.nn.relu(states @ w1 + b1) @ w2 + b2)
        # [s, a] @ Wq1 without the concatenation (XLA would fuse it anyway; this is clearer).
        q = jax.nn.relu(states @ Wq1[:S] + a @ Wq1[S:] + bq1) @ wq2 + bq2[0]
        return -jnp.mean(q)

    # jit compiles forward and backward into one XLA program: the elementwise epilogues (relu
    # masks, tanh', the 1/B scale) fuse into the neighboring matmuls' inputs and outputs.
    # jax.nn.relu's derivative at 0 is 0, as in PyTorch.
    loss, grads = jax.value_and_grad(loss_fn)((Wa1, ba1, Wa2, ba2))
    return (loss[None], *grads)
