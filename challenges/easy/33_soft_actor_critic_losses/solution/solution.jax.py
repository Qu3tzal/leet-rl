from functools import partial

import jax
import jax.numpy as jnp


# q1, q2, q1_next_target, q2_next_target, next_log_probs, q1_pi, q2_pi, log_probs_pi, rewards, dones, log_alpha are arrays on the GPU; return targets, critic_loss, actor_loss, alpha_loss
@partial(jax.jit, static_argnames=("B",))
def solve(
    q1: jax.Array,
    q2: jax.Array,
    q1_next_target: jax.Array,
    q2_next_target: jax.Array,
    next_log_probs: jax.Array,
    q1_pi: jax.Array,
    q2_pi: jax.Array,
    log_probs_pi: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    log_alpha: jax.Array,
    target_entropy: float,
    gamma: float,
    B: int,
) -> tuple:
    # Written exactly like the math: under jit, XLA fuses the elementwise target computation and
    # the reductions that consume it into a few kernels, without materializing intermediates.
    # gamma and target_entropy are traced, so new values do not trigger a recompile.
    alpha = jnp.exp(log_alpha)  # [1]
    not_done = 1.0 - dones.astype(jnp.float32)
    soft_value = jnp.minimum(q1_next_target, q2_next_target) - alpha * next_log_probs
    targets = rewards + gamma * not_done * soft_value
    critic_loss = jnp.mean((q1 - targets) ** 2) + jnp.mean((q2 - targets) ** 2)
    mean_log_prob = jnp.mean(log_probs_pi)
    actor_loss = alpha * mean_log_prob - jnp.mean(jnp.minimum(q1_pi, q2_pi))
    alpha_loss = -alpha * (mean_log_prob + target_entropy)
    return targets, critic_loss.reshape(1), actor_loss, alpha_loss
