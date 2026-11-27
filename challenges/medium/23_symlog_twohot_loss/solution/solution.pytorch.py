import torch

# Every new (B, K), and every new (low, high) since Dynamo specializes on those Python floats here,
# compiles a new kernel. The default limit of 8 recompilations per function would make later
# inputs silently fall back to eager mode. (A training run calls it with one shape and one range.)
torch._dynamo.config.recompile_limit = 64


# dynamic=False: a kernel specialized for K = 255 keeps each row in registers (a "persistent"
# reduction).
@torch.compile(dynamic=False)
def twohot_loss(logits, targets, loss, prediction, low: float, high: float):
    K = logits.shape[1]
    delta = (high - low) / (K - 1)

    # Two-hot without the [B, K] two-hot tensor: the target's position u on the bin grid (in bins,
    # clamped to the range), the bin k at or below it and the weight w of bin k + 1.
    y = torch.sign(targets) * torch.log1p(targets.abs())
    u = ((y - low) / delta).clamp(0, K - 1)
    k = u.floor().clamp(max=K - 2)
    w = u - k
    idx = k.long()[:, None]
    x_lo = logits.gather(1, idx).squeeze(1)
    x_hi = logits.gather(1, idx + 1).squeeze(1)

    # Softmax statistics without the [B, K] softmax tensor: Inductor fuses the max, the exp and the
    # two sums into one kernel that reads each row once.
    m = logits.amax(dim=1, keepdim=True)
    e = torch.exp(logits - m)
    s = e.sum(dim=1)
    t = (e * torch.arange(K, device=logits.device, dtype=torch.float32)).sum(dim=1)

    # CE = logsumexp(x) - ((1 - w) x_k + w x_{k+1}), since the two weights sum to 1.
    loss.copy_((m.squeeze(1) - (x_lo + w * (x_hi - x_lo))) + torch.log(s))
    mean = low + delta * (t / s)  # expected bin value, in symlog space
    prediction.copy_(torch.sign(mean) * torch.expm1(mean.abs()))


# logits, targets, loss, prediction are tensors on the GPU
def solve(
    logits: torch.Tensor,
    targets: torch.Tensor,
    loss: torch.Tensor,
    prediction: torch.Tensor,
    low: float,
    high: float,
    B: int,
    K: int,
):
    twohot_loss(logits, targets, loss, prediction, low, high)
