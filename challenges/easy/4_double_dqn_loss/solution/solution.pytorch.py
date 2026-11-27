import torch
import torch.nn.functional as F

# dynamic=False (below) compiles one version per (B, A, gamma, kappa): Dynamo guards on the shapes
# and on the Python floats. A training run uses one of each, so that is one compile; the tests use
# about 20 combinations. With the default limit of 8 compiled variants, Dynamo would silently fall
# back to eager for the later ones.
torch._dynamo.config.recompile_limit = 64


# The definition, written once in float32. Eagerly this is about 20 kernels: an argmax, two
# gathers, dtype casts, a dozen elementwise ops and a mean, each a separate pass over memory.
# Compiled, Inductor fuses the argmax over each row, both gathers (as indirect loads of a single
# element) and all the elementwise math into one kernel, followed by a small reduction for the
# mean. dynamic=False specializes each shape: with dynamic shapes Inductor cannot tune its
# reductions for B, and after a first compile on a small test, the kernel holding the mean took
# about 70 ms instead of 0.2 ms at B = 2^20.
@torch.compile(fullgraph=True, dynamic=False)
def double_dqn_loss(
    q, actions, rewards, dones, q_next_online, q_next_target, td_errors, loss, gamma, kappa
):
    # Double DQN: the online network picks the next action (argmax returns the first maximum, so
    # ties go to the lowest index), the target network evaluates it.
    next_actions = q_next_online.argmax(dim=1, keepdim=True)
    q_next = q_next_target.gather(1, next_actions).squeeze(1)
    q_taken = q.gather(1, actions.long().unsqueeze(1)).squeeze(1)
    y = rewards + gamma * (1.0 - dones.float()) * q_next
    td_errors.copy_(q_taken - y)  # Inductor stores straight into the output buffer
    # huber_loss(input, target) is the Huber function of input - target = the TD error.
    loss.copy_(F.huber_loss(q_taken, y, delta=kappa))


# q, actions, rewards, dones, q_next_online, q_next_target, td_errors, loss are tensors on the GPU
def solve(
    q: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    q_next_online: torch.Tensor,
    q_next_target: torch.Tensor,
    td_errors: torch.Tensor,
    loss: torch.Tensor,
    gamma: float,
    kappa: float,
    B: int,
    A: int,
):
    double_dqn_loss(
        q, actions, rewards, dones, q_next_online, q_next_target, td_errors, loss, gamma, kappa
    )
