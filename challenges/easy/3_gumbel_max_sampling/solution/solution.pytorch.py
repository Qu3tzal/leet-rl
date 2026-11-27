import torch

# torch.compile specializes the kernel to each (B, A) it sees (dynamic=False, see below), and the
# tests use about 15 shapes. The default limit of 8 recompilations would send the performance
# test, which comes last, back to (slow) eager mode.
torch._dynamo.config.recompile_limit = 64


# Run eagerly, this is half a dozen kernels and several [B, A] temporaries: the scores x + g, the
# shifted logits x - m, their exponentials. Compiled, TorchInductor fuses the add, the argmax and
# the log-sum-exp into one reduction kernel per row (for A <= 1,024, a "persistent" reduction
# that holds the whole row in registers), so logits and noise are read from DRAM once and only B
# indices and B log-probs are written.
#
# dynamic=False: a shape-generic kernel is tuned for whichever shape it sees first (a 3 x 4
# example), which is a poor fit for 65,536 x 1,024; a kernel per shape is tuned for its own size.
@torch.compile(dynamic=False)
def _sample(logits, gumbel):
    # Gumbel-max: argmax returns the first maximal index, so exact ties go to the lowest action.
    actions = (logits + gumbel).argmax(dim=1)
    # Numerically stable log-softmax at the sampled action: subtract the row max before exp, so
    # logits of +-1,000 neither overflow nor underflow. Computing (x[a] - m) - log(sum) rather
    # than x[a] - (m + log(sum)) also avoids rounding the normalizer to an ulp of |m|.
    m = logits.amax(dim=1)
    log_z = (logits - m[:, None]).exp().sum(dim=1).log()
    picked = logits.gather(1, actions[:, None]).squeeze(1)
    return actions.int(), (picked - m) - log_z


# logits, gumbel, actions, log_probs are tensors on the GPU
def solve(
    logits: torch.Tensor,
    gumbel: torch.Tensor,
    actions: torch.Tensor,
    log_probs: torch.Tensor,
    B: int,
    A: int,
):
    a, lp = _sample(logits, gumbel)
    actions.copy_(a)
    log_probs.copy_(lp)
