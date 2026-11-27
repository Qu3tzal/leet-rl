import torch

# Steps per chunk. Each level of the scan below costs about 2 * CHUNK kernel launches and shrinks
# the problem by CHUNK, so 16-32 balances launch count against the number of levels.
CHUNK = 32


def suffix_scan_(c: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """In place along dim 0: d[t] <- A_t = (f_t o f_{t+1} o ... o f_{last})(0), where
    f_t(x) = d[t] + c[t] * x. c is used as scratch. Returns d."""
    T = c.shape[0]
    if T <= CHUNK:  # short enough to walk step by step
        for t in range(T - 2, -1, -1):
            d[t].addcmul_(c[t], d[t + 1])
        return d
    # 1. Cut time into B chunks of CHUNK steps. Padding with d = 0 maps (the value after the last
    #    step) changes nothing. Then scan every chunk at once, one step per launch: after the
    #    loop, (c[b, i], d[b, i]) is the composition of the maps i .. CHUNK - 1 of chunk b.
    B = -(-T // CHUNK)
    pad = B * CHUNK - T
    cp = torch.cat([c, c.new_zeros((pad,) + c.shape[1:])]) if pad else c
    dp = torch.cat([d, d.new_zeros((pad,) + d.shape[1:])]) if pad else d
    cb = cp.view((B, CHUNK) + c.shape[1:])
    db = dp.view((B, CHUNK) + d.shape[1:])
    for i in range(CHUNK - 2, -1, -1):
        db[:, i].addcmul_(cb[:, i], db[:, i + 1])
        cb[:, i].mul_(cb[:, i + 1])
    # 2. Row 0 of each chunk summarizes it. Scanning the B summaries (recursively, CHUNK times
    #    fewer steps) gives A at the first row of every chunk.
    first = suffix_scan_(cb[:, 0].clone(), db[:, 0].clone())
    # 3. Fix-up: every row of chunk b receives the advantage flowing in from chunk b + 1.
    db[:-1].addcmul_(cb[:-1], first[1:, None])
    if pad:
        d.copy_(dp[:T])
    return d


# rewards, values, terminated, truncated, final_values, last_values, advantages, returns are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    final_values: torch.Tensor,
    last_values: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    gamma: float,
    lam: float,
    T: int,
    N: int,
):
    term, trunc = terminated.bool(), truncated.bool()
    # V'_t with selects, not multiplications by a mask: final_values is garbage (NaN, inf) where
    # truncated = 0, and 0 * NaN = NaN. Terminated wins over truncated.
    next_v = torch.cat([values[1:], last_values[None]])
    next_v = torch.where(trunc, final_values, next_v).masked_fill_(term, 0.0)
    # The TD errors d_t, straight into the output buffer, and the carry coefficients c_t.
    torch.sub(rewards, values, out=advantages)
    advantages.add_(next_v, alpha=gamma)
    c = (~(term | trunc)).float().mul_(gamma * lam)
    # The backward recurrence A_t = d_t + c_t * A_{t+1}, as a chunked scan over time.
    suffix_scan_(c, advantages)
    torch.add(advantages, values, out=returns)
