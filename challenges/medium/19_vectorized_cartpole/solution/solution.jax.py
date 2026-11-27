from functools import partial

import jax
import jax.numpy as jnp

# Gymnasium CartPole-v1 constants.
GRAVITY = 9.8
MASSPOLE = 0.1
TOTAL_MASS = 1.1  # masscart + masspole
LENGTH = 0.5  # half the pole's length
POLEMASS_LENGTH = 0.05  # masspole * length
FORCE_MAG = 10.0
TAU = 0.02
X_THRESHOLD = 2.4
THETA_THRESHOLD = 12 * 2 * 3.141592653589793 / 360


def step_one(s, steps, action, reset_state, max_steps):
    """One environment, written like a CPU environment's step() (the gymnax style)."""
    x, x_dot, theta, theta_dot = s
    force = jnp.where(action == 1, FORCE_MAG, -FORCE_MAG)
    sintheta, costheta = jnp.sin(theta), jnp.cos(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot**2 * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (
        LENGTH * (4.0 / 3.0 - MASSPOLE * costheta**2 / TOTAL_MASS)
    )
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    # Explicit Euler: both positions advance with the OLD velocities.
    nxt = jnp.stack(
        [x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc]
    )
    term = (jnp.abs(nxt[0]) > X_THRESHOLD) | (jnp.abs(nxt[2]) > THETA_THRESHOLD)
    trunc = ~term & (steps + 1 >= max_steps)  # terminated wins
    done = term | trunc
    # Under jit there is no per-environment branch: `where` is a select, as in gymnax.
    return (
        jnp.where(done, reset_state, nxt),
        jnp.where(done, 0, steps + 1),
        nxt,
        jnp.float32(1.0),
        term.astype(jnp.uint8),
        trunc.astype(jnp.uint8),
    )


# state, steps, actions, reset_states are arrays on the GPU; return state, steps, final_state, rewards, terminated, truncated
@partial(jax.jit, static_argnames=("max_steps", "N"))
def solve(
    state: jax.Array,
    steps: jax.Array,
    actions: jax.Array,
    reset_states: jax.Array,
    max_steps: int,
    N: int,
) -> tuple:
    # vmap turns the single-environment step into a batched one. XLA fuses it into 4 kernels,
    # not 1: the [N] values (flags, counters), the stacked [N, 4] next state (a concatenate), the
    # [N, 4] reset select and the broadcast rewards each get their own fusion.
    return jax.vmap(step_one, in_axes=(0, 0, 0, 0, None))(
        state, steps, actions, reset_states, max_steps
    )
