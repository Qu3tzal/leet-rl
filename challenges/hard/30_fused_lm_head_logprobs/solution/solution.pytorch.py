import torch
import torch._dynamo

# The epilogue below is compiled once per chunk shape. With static shapes Inductor turns it into
# one fused reduction kernel; the dynamic-shape version it would switch to after the first shape
# change (without dynamic=False) is ~9x slower. A run sees about 20 shapes, more than dynamo's
# default limit of 8 specializations.
torch._dynamo.config.recompile_limit = 64


@torch.compile(dynamic=False)
def _log_probs_entropy(z, tokens):
    """z: [rows, V] float32 logits, already divided by the temperature."""
    m = z.amax(1, keepdim=True)
    d = z - m  # <= 0, so exp(d) cannot overflow, and the largest term is exactly 1
    e = d.exp()
    s = e.sum(1)
    u = (d * e).sum(1)  # sum of (z - m) e^(z - m): every term lies in [-1/e, 0]
    log_s = s.log()
    # log p_v = d_v - log s, and entropy = -sum p log p = log s - u / s. Neither takes the log
    # of a probability, so probabilities that underflow to 0 contribute exactly 0.
    return d.gather(1, tokens[:, None])[:, 0] - log_s, log_s - u / s


# hidden, weight, tokens, log_probs, entropy are tensors on the GPU
def solve(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    tokens: torch.Tensor,
    log_probs: torch.Tensor,
    entropy: torch.Tensor,
    temperature: float,
    N: int,
    H: int,
    V: int,
):
    # Chunk the tokens (as Liger Kernel's fused linear cross-entropy does) so that only a
    # [rows, V] slice of the logits, at most 128 MB, ever exists; one buffer serves every chunk.
    rows = max(1, min(N, 2**25 // V))
    buf = torch.empty(rows, V, device=hidden.device, dtype=torch.float32)
    for i in range(0, N, rows):
        j = min(i + rows, N)
        z = buf[: j - i]
        # bf16 tensor cores with float32 accumulation and a float32 result (out_dtype): a plain
        # bf16 matmul would round every logit to bf16, ~0.4% of its value. alpha applies
        # 1 / temperature in the GEMM epilogue for free; beta = 0 ignores z's old contents.
        torch.addmm(
            z,
            hidden[i:j],
            weight.T,
            beta=0,
            alpha=1.0 / temperature,
            out_dtype=torch.float32,
            out=z,
        )
        lp, ent = _log_probs_entropy(z, tokens[i:j].long())
        log_probs[i:j] = lp
        entropy[i:j] = ent
