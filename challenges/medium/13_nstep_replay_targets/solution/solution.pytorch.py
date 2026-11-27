import torch


@torch.compile(dynamic=True)
def window_targets(rewards, dones, bootstrap_q, starts, discount, C: int):
    # Written like the definition, but compiled: Inductor fuses the gathers, the first-done
    # reduction and the discounted sum into a fused kernel or two that keep each [n] window in
    # registers, instead of materializing [B, n] index matrices and float64 temporaries in memory.
    n = discount.shape[0] - 1
    k = torch.arange(n, device=starts.device, dtype=torch.int32)
    slots = starts[:, None] + k
    slots = torch.where(slots >= C, slots - C, slots)  # wrap-around: start < C and k < n <= C
    first_done = torch.where(dones[slots] != 0, k, n).amin(dim=1)  # n if the window has no done
    r = torch.where(k <= first_done[:, None], rewards[slots], 0.0)
    g = (r * discount[:n]).sum(dim=1)
    q = bootstrap_q[slots[:, -1]]
    return g + torch.where(first_done == n, discount[n] * q, 0.0)


# rewards, dones, bootstrap_q, indices, targets are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    bootstrap_q: torch.Tensor,
    indices: torch.Tensor,
    targets: torch.Tensor,
    n: int,
    gamma: float,
    C: int,
    B: int,
):
    # gamma^0, ..., gamma^n, computed on the GPU (no host-to-device copy). Passing them as a tensor
    # whose length carries n keeps torch.compile from recompiling for every new gamma or n.
    discount = gamma ** torch.arange(n + 1, device=indices.device, dtype=torch.float32)
    # Visit the samples in slot order: neighbouring samples then share 32-byte sectors and DRAM
    # pages, instead of each paying for three random sector reads. Scatter the results back.
    starts, perm = torch.sort(indices)
    targets[perm] = window_targets(rewards, dones, bootstrap_q, starts, discount, C)
