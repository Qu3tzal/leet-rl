import torch

# One specialized kernel per (N, V): see the note on dynamic=False below. The default limit (8)
# would make Dynamo fall back to slow eager mode after the 8th new shape.
torch._dynamo.config.recompile_limit = 64


# The whole computation as one graph, written so that TorchInductor can fuse it into a single
# reduction kernel per row: bf16 load -> scale -> max -> exp -> two sums. No [N, V]
# intermediate is ever written to memory; each row is read from DRAM once (the second loop of
# the generated kernel re-reads it from L2).
#
# dynamic=False: Inductor autotunes a reduction kernel's block sizes on its first launch and
# keeps them. A single shape-generic kernel (dynamic=True) is tuned on whichever shape comes
# first; tuned on a 3 x 4 example it accumulates long rows a few elements per lane, which is 9x
# slower on 4,096 x 32,768 and 10x less accurate. A kernel per shape is tuned for its own size.
@torch.compile(dynamic=False)
def _logprob_entropy(logits, tokens, inv_temp):
    x = logits.float() * inv_temp
    m = x.amax(dim=-1)
    # Sums relative to the row maximum: exp cannot overflow, and with y = x - m <= 0 both terms
    # of the entropy below are >= 0, so it does not cancel for peaked rows.
    y = x - m[:, None]
    e = y.exp()
    z = e.sum(dim=-1)  # Z = sum exp(x - m) >= 1
    s = (e * y).sum(dim=-1)  # sum exp(x - m) * (x - m) <= 0
    log_z = z.log()
    # Gather the token's logit from the bf16 input, not from y: in a shape-generic build,
    # gathering from y made Inductor write all of y ([N, V] float32) to memory just so that N
    # elements could be read back (5x slower).
    x_tok = logits.gather(1, tokens[:, None].long()).squeeze(1).float() * inv_temp
    return (x_tok - m) - log_z, log_z - s / z


# logits, tokens, log_probs, entropy are tensors on the GPU
def solve(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    log_probs: torch.Tensor,
    entropy: torch.Tensor,
    temperature: float,
    N: int,
    V: int,
):
    lp, ent = _logprob_entropy(logits, tokens, 1.0 / temperature)
    log_probs.copy_(lp)
    entropy.copy_(ent)
