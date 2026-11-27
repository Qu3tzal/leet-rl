import math

import torch


# rewards, dones, bootstrap_values, returns are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    bootstrap_values: torch.Tensor,
    returns: torch.Tensor,
    gamma: float,
    T: int,
    N: int,
):
    # Every step is the affine map G -> r_t + disc_t * G, with disc_t = gamma * (1 - done_t).
    disc = torch.where(dones.bool(), 0.0, gamma)

    # A plain time loop costs one kernel launch per step: 2,048 launches of a few microseconds
    # each, for 8,192 numbers apiece. Instead, cut time into C chunks of K steps and run 3
    # passes of about sqrt(T) launches each. Passes 1 and 3 handle all chunks at once.
    K = max(1, math.isqrt(T // 2))
    C = T // K

    # The last T - C*K (< K) steps do not fill a chunk: scan them directly, starting from G_T.
    G = bootstrap_values
    for t in range(T - 1, C * K - 1, -1):
        torch.addcmul(rewards[t], disc[t], G, out=returns[t])
        G = returns[t]

    # Chunk c covers steps c*K ... c*K + K - 1. Unbinding dim 1 gives, for each offset j inside a
    # chunk, a [C, N] view holding step j of every chunk. (Views are cheap but not free: each
    # costs ~0.3 us of CPU, so unbinding all 2,048 rows of three tensors would cost ~2 ms.)
    r = rewards[: C * K].view(C, K, N).unbind(1)
    d = disc[: C * K].view(C, K, N)
    out = returns[: C * K].view(C, K, N).unbind(1)
    d_rows = d.unbind(1)

    # Pass 1 (all chunks in parallel): a chunk is itself one affine map G_start = first + decay *
    # G_after. `first` is the chunk's return at its first step if G_after were 0, and `decay` is
    # the product of its discounts (0 as soon as an episode ends inside the chunk).
    first = r[K - 1].clone()
    for j in range(K - 2, -1, -1):
        torch.addcmul(r[j], d_rows[j], first, out=first)
    decay = d.prod(dim=1)

    # Pass 2 (sequential, C steps on [N] vectors): carry[c] is the true G at step c*K, the first
    # step of chunk c, so chunk c rescans from carry[c + 1], the true G right after it.
    carry = torch.empty(C + 1, N, device=rewards.device)
    carry[C] = G
    for c in range(C - 1, -1, -1):
        torch.addcmul(first[c], decay[c], carry[c + 1], out=carry[c])

    # Pass 3 (all chunks in parallel): rescan every chunk, starting from its true carry.
    torch.addcmul(r[K - 1], d_rows[K - 1], carry[1:], out=out[K - 1])
    for j in range(K - 2, -1, -1):
        torch.addcmul(r[j], d_rows[j], out[j + 1], out=out[j])
