from functools import partial

import jax
import jax.numpy as jnp


# next_states, noise, rewards, dones, actor_w1, actor_b1, actor_w2, actor_b2, q1_w1, q1_b1, q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2 are arrays on the GPU; return targets
@partial(jax.jit, static_argnames=("B", "S", "D", "H"))
def solve(
    next_states: jax.Array,
    noise: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    actor_w1: jax.Array,
    actor_b1: jax.Array,
    actor_w2: jax.Array,
    actor_b2: jax.Array,
    q1_w1: jax.Array,
    q1_b1: jax.Array,
    q1_w2: jax.Array,
    q1_b2: jax.Array,
    q2_w1: jax.Array,
    q2_b1: jax.Array,
    q2_w2: jax.Array,
    q2_b2: jax.Array,
    noise_clip: float,
    max_action: float,
    gamma: float,
    B: int,
    S: int,
    D: int,
    H: int,
) -> jax.Array:
    hidden = jax.nn.relu(next_states @ actor_w1 + actor_b1)
    mu = max_action * jnp.tanh(hidden @ actor_w2 + actor_b2)
    next_actions = jnp.clip(mu + jnp.clip(noise, -noise_clip, noise_clip), -max_action, max_action)
    x = jnp.concatenate([next_states, next_actions], axis=1)

    def critic(w1, b1, w2, b2):
        return jax.nn.relu(x @ w1 + b1) @ w2 + b2[0]

    # The twin critics are an ensemble of two identical networks: stack their parameters and
    # vmap one critic over the stack, the usual JAX idiom for critic ensembles. Each layer of
    # both critics becomes a single batched matrix product, and XLA fuses the elementwise work
    # around them, but, like torch.compile, it still writes each [B, H] activation to memory
    # between the matrix products.
    params = [
        jnp.stack(p) for p in ((q1_w1, q2_w1), (q1_b1, q2_b1), (q1_w2, q2_w2), (q1_b2, q2_b2))
    ]
    q = jax.vmap(critic)(*params)  # [2, B]
    return rewards + gamma * (1.0 - dones.astype(jnp.float32)) * q.min(axis=0)
