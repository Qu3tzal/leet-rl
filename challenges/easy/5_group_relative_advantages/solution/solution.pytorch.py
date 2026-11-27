import torch


# rewards, grpo_advantages, rloo_advantages are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    grpo_advantages: torch.Tensor,
    rloo_advantages: torch.Tensor,
    eps: float,
    P: int,
    G: int,
):
    # One read of the rewards gives both statistics. var_mean uses Welford's update, which stays
    # accurate when the spread is small next to the mean (E[r^2] - E[r]^2 would not), and returns
    # a constant group's value exactly as its mean.
    var, mean = torch.var_mean(rewards, dim=1, correction=1, keepdim=True)
    denom = var.sqrt_().add_(eps)  # std + eps, one value per prompt
    # GRPO: (r - mean) / denom, computed as r / denom - mean / denom so that it is a single
    # elementwise kernel (read the rewards, write the output) instead of a subtract and a divide.
    # When r == mean the two quotients round identically and the result is exactly 0. Avoid
    # r * inv - mean * inv: the compiler fuses it into an FMA that keeps the rounding error of
    # r * inv, which a constant group's inv = 1 / eps blows up.
    torch.addcdiv(-mean / denom, rewards, denom, out=grpo_advantages)
    # RLOO: r - (sum - r) / (G - 1) = G / (G - 1) * (r - mean), again one kernel: k * r - k * mean.
    k = G / (G - 1)
    torch.add(mean * -k, rewards, alpha=k, out=rloo_advantages)
