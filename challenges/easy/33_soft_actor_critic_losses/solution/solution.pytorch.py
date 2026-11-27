import torch

# A training run compiles once: it has one minibatch size, one gamma and one target_entropy. The
# tests use 17 combinations of the three, each a compiled variant (see below), and past the
# default limit of 8 variants Dynamo would silently fall back to eager for the later ones.
torch._dynamo.config.recompile_limit = 64


# The math in float32, written once. torch.compile (Inductor) fuses the ~20 elementwise ops and
# the three reductions into a few generated Triton kernels that read each input once and write the
# outputs in place. gamma and target_entropy are Python floats, which Dynamo specializes here:
# their values are baked into the kernels as constants, and a new value compiles a new variant.
# dynamic=False compiles one specialized version per batch size, and that matters here: with
# dynamic shapes, Inductor chooses the reduction strategy from the first sizes it sees (about
# 1,000), and its single-block reductions are then 20x slower at B = 4M. A static size lets it
# split each reduction across the whole GPU.
@torch.compile(fullgraph=True, dynamic=False)
def sac_losses(
    q1,
    q2,
    q1_next_target,
    q2_next_target,
    next_log_probs,
    q1_pi,
    q2_pi,
    log_probs_pi,
    rewards,
    dones,
    log_alpha,
    targets,
    critic_loss,
    actor_loss,
    alpha_loss,
    target_entropy,
    gamma,
):
    alpha = log_alpha.exp()  # [1], stays on the GPU: alpha.item() would be a host sync
    not_done = 1.0 - dones.float()
    y = rewards + gamma * not_done * (
        torch.minimum(q1_next_target, q2_next_target) - alpha * next_log_probs
    )
    targets.copy_(y)  # Inductor stores straight into the output buffer
    critic_loss.copy_(((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean())
    mean_log_prob = log_probs_pi.mean()
    actor_loss.copy_(alpha * mean_log_prob - torch.minimum(q1_pi, q2_pi).mean())
    alpha_loss.copy_(-alpha * (mean_log_prob + target_entropy))


# q1, q2, q1_next_target, q2_next_target, next_log_probs, q1_pi, q2_pi, log_probs_pi, rewards, dones, log_alpha, targets, critic_loss, actor_loss, alpha_loss are tensors on the GPU
def solve(
    q1: torch.Tensor,
    q2: torch.Tensor,
    q1_next_target: torch.Tensor,
    q2_next_target: torch.Tensor,
    next_log_probs: torch.Tensor,
    q1_pi: torch.Tensor,
    q2_pi: torch.Tensor,
    log_probs_pi: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    log_alpha: torch.Tensor,
    targets: torch.Tensor,
    critic_loss: torch.Tensor,
    actor_loss: torch.Tensor,
    alpha_loss: torch.Tensor,
    target_entropy: float,
    gamma: float,
    B: int,
):
    sac_losses(
        q1,
        q2,
        q1_next_target,
        q2_next_target,
        next_log_probs,
        q1_pi,
        q2_pi,
        log_probs_pi,
        rewards,
        dones,
        log_alpha,
        targets,
        critic_loss,
        actor_loss,
        alpha_loss,
        target_entropy,
        gamma,
    )
