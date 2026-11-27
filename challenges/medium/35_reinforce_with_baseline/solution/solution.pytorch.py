import torch
import torch.nn.functional as F

CHUNK = 64  # steps per chunk of the matmul scan


@torch.compile(dynamic=True)
def masked_rewards(rewards: torch.Tensor, lengths: torch.Tensor, padded_T: int):
    # Select (never multiply): the padding becomes exact zeros, whatever garbage it held. The rows
    # are also padded with zeros up to a whole number of chunks. One fused kernel, and the [N, T]
    # validity mask is computed on the fly instead of being stored.
    valid = torch.arange(rewards.shape[1], device=rewards.device) < lengths[:, None]
    return F.pad(torch.where(valid, rewards, 0.0), (0, padded_T - rewards.shape[1]))


@torch.compile(dynamic=True)
def returns_and_losses(local, heads, tail, values, log_probs, lengths, returns, eps: float):
    N, n_chunks, C = local.shape
    T = returns.shape[1]
    # Return at the first step of the next chunk (0 after the last one), discounted back to every
    # step of this chunk, completes the in-chunk sums.
    next_head = F.pad(heads[:, 1:], (0, 1))
    G = (local + tail * next_head[:, :, None]).view(N, n_chunks * C)[:, :T]
    returns.copy_(G)

    # Per-episode statistics, centered at each episode's own mean (row reductions, which Inductor
    # fuses with the line above into one kernel), then merged in float64 over the N episodes.
    valid = torch.arange(T, device=returns.device) < lengths[:, None]
    A = torch.where(valid, G - values, 0.0)
    ep_mean = A.sum(1) / lengths
    D = torch.where(valid, A - ep_mean[:, None], 0.0)
    lp = torch.where(valid, log_probs, 0.0)
    ep_m2, ep_lp, ep_lp_d = (D * D).sum(1), lp.sum(1), (lp * D).sum(1)

    L = lengths.double()
    K = L.sum()
    mean = (L * ep_mean.double()).sum() / K
    shift = ep_mean.double() - mean
    var = (ep_m2.double() + L * shift * shift).sum() / K  # population variance over K steps
    lp_d = (ep_lp_d.double() + shift * ep_lp.double()).sum()  # sum of log_pi * (A - mean)
    policy_loss = -lp_d / (K * (var.sqrt() + eps))
    value_loss = var + mean * mean  # mean of A^2
    return policy_loss.float().view(1), value_loss.float().view(1)


def discount_matrix(gamma: float, size: int, stride: int, device):
    # M[k, t] = gamma^(stride * (k - t)) for k >= t, else 0: x @ M is a discounted suffix sum.
    i = torch.arange(size, device=device)
    lag = (i[:, None] - i[None, :]).clamp(min=0)
    return torch.pow(gamma, (stride * lag).float()).tril_()


# rewards, values, log_probs, lengths, returns, policy_loss, value_loss are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    values: torch.Tensor,
    log_probs: torch.Tensor,
    lengths: torch.Tensor,
    returns: torch.Tensor,
    policy_loss: torch.Tensor,
    value_loss: torch.Tensor,
    gamma: float,
    eps: float,
    N: int,
    T: int,
):
    # Returns-to-go are linear in the rewards: G = r @ M with a triangular T x T matrix of
    # discounts. One matmul replaces the T-step loop, but costs O(T^2) per episode. Chunking
    # brings that down to O(T * CHUNK): a CHUNK x CHUNK matmul inside every chunk, then a small
    # matmul over the chunk totals to carry returns from later chunks into earlier ones.
    n_chunks = (T + CHUNK - 1) // CHUNK
    r = masked_rewards(rewards, lengths, n_chunks * CHUNK).view(N, n_chunks, CHUNK)
    local = r @ discount_matrix(gamma, CHUNK, 1, rewards.device)  # in-chunk returns
    # Return at the first step of every chunk: its own in-chunk total plus the later chunks'.
    heads = local[:, :, 0] @ discount_matrix(gamma, n_chunks, CHUNK, rewards.device)
    tail = torch.pow(gamma, (CHUNK - torch.arange(CHUNK, device=rewards.device)).float())
    pl, vl = returns_and_losses(local, heads, tail, values, log_probs, lengths, returns, eps)
    policy_loss.copy_(pl)
    value_loss.copy_(vl)
