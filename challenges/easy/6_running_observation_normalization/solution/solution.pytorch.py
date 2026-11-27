import torch


def _update_and_normalize(obs, mean, var, count, normalized, clip, eps, B):
    # Pass 1 over obs. var_mean computes both moments in one fused, Welford-style reduction, so
    # there is no E[x^2] - E[x]^2 cancellation. correction=0 gives the population variance.
    batch_var, batch_mean = torch.var_mean(obs, dim=0, correction=0)

    # Chan et al.'s merge with the running statistics: a few operations on [D]-sized vectors,
    # all on the GPU (count stays a tensor, so nothing waits for a copy back to the host).
    delta = batch_mean - mean
    total = count + B
    m2 = var * count + batch_var * B + delta.square() * (count * B / total)
    mean.add_(delta * (B / total))
    var.copy_(m2 / total)
    count.copy_(total)

    # Pass 2 over obs: normalize with the *updated* statistics and clip. In eager mode this
    # would be a subtraction, a multiplication and a clamp, each one a full read and write of a
    # [B, D] tensor; torch.compile fuses them into one kernel that writes `normalized` directly.
    normalized.copy_(((obs - mean) * torch.rsqrt(var + eps)).clamp(-clip, clip))


# Compile for the exact shape: Inductor then splits the reduction over the rows across many
# blocks. With symbolic sizes (dynamic=True) it emits a single unsplit reduction kernel instead,
# and the whole function runs ~15x slower on the performance test. clip and eps get specialized
# too: Dynamo bakes their values into the graph and recompiles if one changes, which a training
# run (one clip, one eps) never does.
_compiled = torch.compile(_update_and_normalize, dynamic=False)


# obs, mean, var, count, normalized are tensors on the GPU
def solve(
    obs: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    count: torch.Tensor,
    normalized: torch.Tensor,
    clip: float,
    eps: float,
    B: int,
    D: int,
):
    # Small batches are bound by launch overhead, not memory, so fusion gains little there and a
    # compilation per shape would cost far more than it saves: run the same code eagerly.
    fn = _compiled if B * D >= 2**20 else _update_and_normalize
    fn(obs, mean, var, count, normalized, clip, eps, B)
