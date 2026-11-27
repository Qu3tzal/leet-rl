import torch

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


# Written eagerly, this step is ~40 small kernels, each a full pass over N environments. Compiled,
# Inductor fuses the elementwise chains into 5 Triton kernels. It cannot reach one kernel,
# because it only fuses ops over the same iteration space, and this step mixes per-environment
# [N] values (accelerations, flags, step counters) with [N, 4] rows (the stacked next state, the
# reset select). dynamic=True compiles one kernel set for every N instead of one per size.
@torch.compile(dynamic=True, fullgraph=True)
def cartpole_step(
    state, steps, actions, reset_states, final_state, rewards, terminated, truncated, max_steps
):
    x, x_dot, theta, theta_dot = state.unbind(1)
    force = torch.where(actions == 1, FORCE_MAG, -FORCE_MAG)
    sintheta, costheta = torch.sin(theta), torch.cos(theta)
    temp = (force + POLEMASS_LENGTH * theta_dot * theta_dot * sintheta) / TOTAL_MASS
    thetaacc = (GRAVITY * sintheta - costheta * temp) / (
        LENGTH * (4.0 / 3.0 - MASSPOLE * costheta * costheta / TOTAL_MASS)
    )
    xacc = temp - POLEMASS_LENGTH * thetaacc * costheta / TOTAL_MASS
    # Explicit Euler: both positions advance with the OLD velocities.
    nxt = torch.stack(
        [x + TAU * x_dot, x_dot + TAU * xacc, theta + TAU * theta_dot, theta_dot + TAU * thetaacc],
        dim=1,
    )
    term = (nxt[:, 0].abs() > X_THRESHOLD) | (nxt[:, 2].abs() > THETA_THRESHOLD)
    k = steps + 1
    trunc = ~term & (k >= max_steps)  # terminated wins
    done = term | trunc
    # In-place writes into the caller's buffers; Inductor turns them into the kernels' stores.
    final_state.copy_(nxt)
    rewards.fill_(1.0)
    terminated.copy_(term)
    truncated.copy_(trunc)
    # Branch-free autoreset: a select per environment instead of `if done: reset()`.
    state.copy_(torch.where(done[:, None], reset_states, nxt))
    steps.copy_(torch.where(done, 0, k))


# state, steps, actions, reset_states, final_state, rewards, terminated, truncated are tensors on the GPU
def solve(
    state: torch.Tensor,
    steps: torch.Tensor,
    actions: torch.Tensor,
    reset_states: torch.Tensor,
    final_state: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    max_steps: int,
    N: int,
):
    cartpole_step(
        state, steps, actions, reset_states, final_state, rewards, terminated, truncated, max_steps
    )
