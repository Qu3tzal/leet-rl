import torch


# next_probs, rewards, dones, log_probs, projected, loss are tensors on the GPU
def solve(
    next_probs: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    log_probs: torch.Tensor,
    projected: torch.Tensor,
    loss: torch.Tensor,
    gamma: float,
    v_min: float,
    v_max: float,
    B: int,
    K: int,
):
    dz = (v_max - v_min) / (K - 1)
    # Measured in atoms, the Bellman update is affine in the atom index j:
    #   b_j = (r + g (v_min + j dz) - v_min) / dz = c + g j,   c = (r - (1 - g) v_min) / dz,
    # with g = gamma (1 - done). Clipping Tz to [v_min, v_max] is clipping b to [0, K - 1].
    # So the [B, K] work starts with a single fused multiply-add from two [B] vectors.
    g = (1.0 - dones.float()).mul_(gamma)
    c = torch.add(rewards, g, alpha=v_min).sub_(v_min).div_(dz)
    j = torch.arange(K, device=next_probs.device, dtype=torch.float32)
    b = torch.addcmul(c[:, None], g[:, None], j).clamp_(0, K - 1)

    # Split each source between atoms l and l + 1 with l = min(floor(b), K - 2). When b is an
    # integer, frac = 0 sends the whole mass to l: there is no l == u special case to forget.
    # At b = K - 1, l = K - 2 and frac = 1. Both indices are always inside the row.
    lower = b.floor().clamp_(max=K - 2)
    frac = b.sub_(lower)
    to_upper = next_probs * frac
    to_lower = torch.sub(next_probs, to_upper)

    # scatter_add_ along dim 1 indexes within each row, so no flattened row offsets are needed.
    index = lower.long()
    projected.zero_()
    projected.scatter_add_(1, index, to_lower)
    projected.scatter_add_(1, index.add_(1), to_upper)

    # The loss is a single dot product over all B * K elements: no [B, K] product is
    # materialized, and nothing is copied to the host.
    loss.copy_(torch.dot(projected.view(-1), log_probs.view(-1))).mul_(-1.0 / B)
