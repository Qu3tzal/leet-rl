from functools import partial

import jax
import jax.numpy as jnp


def td_error(q, action, reward, done, q_next_online, q_next_target, gamma):
    """The Double DQN TD error of one transition: q, q_next_online, q_next_target are [A]."""
    # jnp.argmax returns the first maximal index: ties go to the lowest action.
    next_action = jnp.argmax(q_next_online)
    y = reward + gamma * (1.0 - done.astype(jnp.float32)) * q_next_target[next_action]
    return q[action] - y


# gamma and kappa are static too: a Python float passed to a jitted function is copied to the GPU
# on every call (two small host-to-device transfers here), while a static one is baked into the
# compiled kernels. A training run uses one gamma and one kappa, so that is still one compile.
# q, actions, rewards, dones, q_next_online, q_next_target are arrays on the GPU; return td_errors, loss
@partial(jax.jit, static_argnames=("gamma", "kappa", "B", "A"))
def solve(
    q: jax.Array,
    actions: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    q_next_online: jax.Array,
    q_next_target: jax.Array,
    gamma: float,
    kappa: float,
    B: int,
    A: int,
) -> tuple:
    # Write the math for one transition and vmap it over the batch, as rlax does
    # (rlax.double_q_learning). Under jit, XLA turns the per-row argmax and indexing into a row
    # reduction and two gathers, and compiles everything into two fused kernels: the argmax over
    # the online rows, then the gathers, the elementwise math and the mean. Two passes instead of
    # one: the next actions make a round trip through memory, and the streaming read of the online
    # rows no longer overlaps with the scattered gathers.
    td = jax.vmap(td_error, in_axes=(0, 0, 0, 0, 0, 0, None))(
        q, actions, rewards, dones, q_next_online, q_next_target, gamma
    )
    abs_td = jnp.abs(td)
    huber = jnp.where(abs_td <= kappa, 0.5 * td * td, kappa * (abs_td - 0.5 * kappa))
    return td, jnp.mean(huber).reshape(1)
