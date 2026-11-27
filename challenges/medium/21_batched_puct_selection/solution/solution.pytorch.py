import torch

# One compiled kernel per (B, A): the tests use 18 shapes, more than Dynamo's default limit
# of 8 recompilations, after which it would silently fall back to eager PyTorch.
torch._dynamo.config.recompile_limit = 64


# The selection rule written on whole [B, A] tensors. Run eagerly, it is about a dozen kernels,
# each streaming a [B, A] temporary through memory (n, Q, U, the masked scores...), about 2.5 GB of
# traffic for the performance test. torch.compile fuses all of it, both row reductions
# included, into one kernel that reads each input once and keeps every intermediate on-chip.
# dynamic=False matters: with dynamic=True, Inductor compiles a single kernel for every shape and
# picks its block sizes from the first shape it sees (the 3 x 4 example of Run and Submit), which
# makes the Go-sized performance test about 2.5x slower.
@torch.compile(dynamic=False)
def puct_select(visit_counts, value_sums, priors, legal, fpu_values, c_puct):
    n = visit_counts.float()
    # The parent count sums all children (exact in float32: it stays below 2^24).
    explore = c_puct * n.sum(dim=1, keepdim=True).sqrt()
    q = torch.where(visit_counts > 0, value_sums / n.clamp(min=1.0), fpu_values[:, None])
    score = torch.where(legal != 0, q + explore * priors / (n + 1.0), float("-inf"))
    # argmax returns the first maximal index: the lowest index wins ties.
    return score.argmax(dim=1)


# visit_counts, value_sums, priors, legal, fpu_values, actions are tensors on the GPU
def solve(
    visit_counts: torch.Tensor,
    value_sums: torch.Tensor,
    priors: torch.Tensor,
    legal: torch.Tensor,
    fpu_values: torch.Tensor,
    actions: torch.Tensor,
    c_puct: float,
    B: int,
    A: int,
):
    actions.copy_(puct_select(visit_counts, value_sums, priors, legal, fpu_values, c_puct))
