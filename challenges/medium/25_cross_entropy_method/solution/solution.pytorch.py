import torch


# samples, returns, mean, std are tensors on the GPU
def solve(
    samples: torch.Tensor,
    returns: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    k: int,
    momentum: float,
    P: int,
    S: int,
    H: int,
    D: int,
):
    # Select first. topk runs a radix select on each row: it finds the k best returns without
    # sorting the other S - k, and the order of the elites does not matter for their statistics.
    elite_idx = torch.topk(returns, k, dim=1, sorted=False).indices  # [P, k]
    # Read later: gather only the k elite sequences, k / S of the samples. Each one is a
    # contiguous block of H * D floats, so the gather reads whole cache lines.
    planners = torch.arange(P, device=samples.device)[:, None]
    elites = samples[planners, elite_idx]  # [P, k, H, D]
    # Both statistics in one kernel. correction=0 is the population std (divide by k); torch
    # accumulates deviations from a running mean (Welford), which is accurate in float32.
    elite_std, elite_mean = torch.std_mean(elites, dim=1, correction=0)
    # lerp(old, new, w) = old + w * (new - old) = momentum * old + (1 - momentum) * new, in place.
    mean.lerp_(elite_mean, 1.0 - momentum)
    std.lerp_(elite_std, 1.0 - momentum)
