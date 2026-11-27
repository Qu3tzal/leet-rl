import torch


# torch.compile traces the whole target computation into one graph. Inductor still calls cuBLAS
# for the matrix products, but fuses everything around them: the bias + relu after each first
# layer, the tanh / noise clip / action clip / concatenation of the actor's output, and, in a
# single reduction kernel, both critics' output layers, the minimum and the TD target. That turns
# the reference's ~28 kernels into 8, and removes most of its passes over the [B, H] activations.
# What it cannot remove is the GEMMs writing those activations to memory and the next kernel
# reading them back: with K = S + D ~ 23, each first layer is bound by its [B, H] output, not by
# its arithmetic. Only a hand-fused kernel (solution.cu) keeps them on-chip.
# dynamic=True compiles one graph for all batch and layer sizes instead of one per test shape.
@torch.compile(dynamic=True, fullgraph=True)
def td3_target(
    next_states,
    noise,
    rewards,
    dones,
    actor_w1,
    actor_b1,
    actor_w2,
    actor_b2,
    q1_w1,
    q1_b1,
    q1_w2,
    q1_b2,
    q2_w1,
    q2_b1,
    q2_w2,
    q2_b2,
    noise_clip,
    max_action,
    gamma,
):
    hidden = torch.relu(next_states @ actor_w1 + actor_b1)
    mu = max_action * torch.tanh(hidden @ actor_w2 + actor_b2)
    next_actions = (mu + noise.clamp(-noise_clip, noise_clip)).clamp(-max_action, max_action)
    x = torch.cat([next_states, next_actions], dim=1)
    # The output layers as multiply + sum (not a [B, H] x [H] matrix-vector product), so that
    # Inductor can fuse them with the relu into one pass over each critic's activations.
    q1 = (torch.relu(x @ q1_w1 + q1_b1) * q1_w2).sum(dim=1) + q1_b2
    q2 = (torch.relu(x @ q2_w1 + q2_b1) * q2_w2).sum(dim=1) + q2_b2
    return rewards + gamma * (1.0 - dones.float()) * torch.minimum(q1, q2)


# next_states, noise, rewards, dones, actor_w1, actor_b1, actor_w2, actor_b2, q1_w1, q1_b1, q1_w2, q1_b2, q2_w1, q2_b1, q2_w2, q2_b2, targets are tensors on the GPU
def solve(
    next_states: torch.Tensor,
    noise: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    actor_w1: torch.Tensor,
    actor_b1: torch.Tensor,
    actor_w2: torch.Tensor,
    actor_b2: torch.Tensor,
    q1_w1: torch.Tensor,
    q1_b1: torch.Tensor,
    q1_w2: torch.Tensor,
    q1_b2: torch.Tensor,
    q2_w1: torch.Tensor,
    q2_b1: torch.Tensor,
    q2_w2: torch.Tensor,
    q2_b2: torch.Tensor,
    targets: torch.Tensor,
    noise_clip: float,
    max_action: float,
    gamma: float,
    B: int,
    S: int,
    D: int,
    H: int,
):
    targets.copy_(
        td3_target(
            next_states,
            noise,
            rewards,
            dones,
            actor_w1,
            actor_b1,
            actor_w2,
            actor_b2,
            q1_w1,
            q1_b1,
            q1_w2,
            q1_b2,
            q2_w1,
            q2_b1,
            q2_w2,
            q2_b2,
            noise_clip,
            max_action,
            gamma,
        )
    )
