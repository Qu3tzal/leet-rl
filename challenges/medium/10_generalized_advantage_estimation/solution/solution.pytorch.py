import torch


# rewards, values, dones, last_values, advantages, returns are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    gamma: float,
    lam: float,
    T: int,
    N: int,
):
    not_done = 1.0 - dones.float()
    next_values = torch.cat([values[1:], last_values[None]])
    # The parallel part: every TD error at once, written straight into the output buffer.
    torch.sub(rewards, values, out=advantages)
    advantages.addcmul_(not_done, next_values, value=gamma)
    coef = not_done.mul_(gamma * lam)
    # The sequential part: one fused multiply-add kernel per step instead of half a dozen.
    for t in range(T - 2, -1, -1):
        advantages[t].addcmul_(coef[t], advantages[t + 1])
    torch.add(advantages, values, out=returns)
