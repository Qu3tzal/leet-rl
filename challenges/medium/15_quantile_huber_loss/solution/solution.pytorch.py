import torch


def quantile_huber(pred, taus, target, loss, kappa, B, M):
    # Written as [B, N, M] broadcasts, exactly like the definition. Eagerly, every line would be a
    # separate pass over a 328 MB tensor; compiled, Inductor fuses them all into the reduction over
    # the targets, so each pair is computed in registers and summed without ever being stored.
    u = target[:, None, :] - pred[:, :, None]
    a = u.abs()
    # Branch-free Huber: with q = min(|u|, kappa), q * (|u| - q / 2) is u^2 / 2 when |u| <= kappa
    # and kappa * (|u| - kappa / 2) otherwise.
    q = a.clamp(max=kappa)
    huber = q * (a - 0.5 * q)
    weight = torch.where(u < 0, 1.0 - taus[:, :, None], taus[:, :, None])
    # Sum over the targets first: one short reduction per (b, i) that loads pred and taus once and
    # reads a contiguous target row. A single flat .sum() over all B * N * M pairs is about 2x
    # slower: every element must recover b, i and j from a flat index and reload pred and taus.
    per_quantile = (weight * huber).sum(dim=2)
    loss.copy_(per_quantile.sum() / (kappa * M * B))


# Static shapes: each new (B, N, M, kappa) compiles a kernel specialized and tuned for it. Training
# uses one shape and one kappa, so that is one compile; the tests use about 20 combinations, hence
# the higher recompile limit. dynamic=True would compile a single kernel for all shapes, but tune it
# for the first shape it sees: here a tiny test, which makes the performance test about 7x slower.
torch._dynamo.config.recompile_limit = 64
compiled = torch.compile(quantile_huber, dynamic=False)


# pred, taus, target, loss are tensors on the GPU
def solve(
    pred: torch.Tensor,
    taus: torch.Tensor,
    target: torch.Tensor,
    loss: torch.Tensor,
    kappa: float,
    B: int,
    N: int,
    M: int,
):
    compiled(pred, taus, target, loss, kappa, B, M)
