import torch

# Every new (B, L) compiles a kernel specialized for that shape. The default limit of 8
# recompilations per function would make later shapes silently fall back to eager mode.
torch._dynamo.config.recompile_limit = 64


# dynamic=False: with symbolic shapes, Inductor tunes the reduction for the first shape it
# sees (here a tiny test) and the large performance shape then runs ~5x slower.
@torch.compile(dynamic=False)
def grpo_loss(
    log_probs,
    old_log_probs,
    ref_log_probs,
    advantages,
    mask,
    eps_low,
    eps_high,
    beta,
    aggregation: int,
):
    # In eager mode each line below is one or two kernels that write a full [B, L] temporary.
    # Compiled, Inductor fuses the elementwise math into the row reductions that consume it:
    # one kernel reads the four inputs once and writes only the B row sums and counts.
    valid = mask != 0
    adv = advantages[:, None]
    ratio = torch.exp(log_probs - old_log_probs)
    clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    surrogate = torch.minimum(ratio * adv, clipped * adv)
    log_rho = ref_log_probs - log_probs
    kl = torch.exp(log_rho) - log_rho - 1.0
    # Select, do not multiply: padding may hold values whose exp overflows (0 * inf = NaN).
    token_loss = torch.where(valid, beta * kl - surrogate, 0.0)
    row_sum = token_loss.sum(dim=1)
    row_count = valid.sum(dim=1, dtype=torch.float32)
    if aggregation == 0:  # GRPO: mean over sequences of each sequence's token mean
        return (row_sum / row_count).mean().reshape(1)
    return (row_sum.sum() / row_count.sum()).reshape(1)  # DAPO token-level mean


# log_probs, old_log_probs, ref_log_probs, advantages, mask, loss are tensors on the GPU
def solve(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    loss: torch.Tensor,
    eps_low: float,
    eps_high: float,
    beta: float,
    aggregation: int,
    B: int,
    L: int,
):
    loss.copy_(
        grpo_loss(
            log_probs,
            old_log_probs,
            ref_log_probs,
            advantages,
            mask,
            eps_low,
            eps_high,
            beta,
            aggregation,
        )
    )
