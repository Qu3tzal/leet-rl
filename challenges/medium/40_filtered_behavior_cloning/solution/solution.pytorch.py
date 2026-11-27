import torch


# rewards, dones, log_probs, keep, loss are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    log_probs: torch.Tensor,
    keep: torch.Tensor,
    loss: torch.Tensor,
    percent: float,
    T: int,
):
    # Episode boundaries. This is the one host synchronization: E decides every later shape.
    ends = torch.nonzero(dones).squeeze(1)
    E = ends.numel()
    offsets = torch.cat([ends.new_zeros(1), ends + 1])  # episode e is [offsets[e], offsets[e+1])

    # Segmented sums, one CUB-backed launch each. In float32 the returns are exact whatever the
    # summation order, because every partial sum of an episode is a multiple of 1/64 below 2^18.
    # The log-probability sums per episode let the loss be computed over E numbers, not T.
    returns = torch.segment_reduce(rewards, "sum", offsets=offsets, unsafe=True)
    logp_sums = torch.segment_reduce(log_probs, "sum", offsets=offsets, unsafe=True)

    # Select the top K. Sorting E = 16k keys is cheap; the stable sort keeps tied episodes in
    # buffer order, which is the required tie-break.
    bp = round(percent * 100)  # basis points: percent has at most two decimals
    K = (bp * E + 9999) // 10000  # ceil(bp * E / 10,000) in exact integer arithmetic
    order = torch.sort(returns, descending=True, stable=True).indices
    kept = torch.zeros(E, dtype=torch.int8, device=rewards.device)
    kept[order[:K]] = 1

    # Broadcast back to transitions without an index tensor of size T: put +1 where a run of kept
    # episodes starts and -1 where it stops, at the episode starts, and take the prefix sum.
    # Two passes over T bytes instead of building and gathering a [T] array of episode ids.
    marks = torch.zeros(T, dtype=torch.int8, device=rewards.device)
    marks[offsets[:-1]] = kept - torch.cat([kept.new_zeros(1), kept[:-1]])
    torch.cumsum(marks, 0, dtype=torch.int8, out=keep.view(torch.int8))

    # Masked mean over the kept transitions, from per-episode sums (float64 for the last step).
    lengths = offsets[1:] - offsets[:-1]
    total = torch.where(kept.bool(), logp_sums.double(), 0.0).sum()
    count = torch.where(kept.bool(), lengths, 0).sum()
    loss[0] = -total / count
