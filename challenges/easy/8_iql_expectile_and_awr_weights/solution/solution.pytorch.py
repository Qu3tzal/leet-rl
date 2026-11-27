import torch

# The batch is processed as rows of ROW elements (plus one shorter row for the B % ROW tail).
ROW = 4096


@torch.compile(dynamic=True)
def _rows(q1, q2, v, weights, tau, beta, max_weight, B):
    # q1, q2, v and weights are [rows, ROW] views. Inductor fuses this whole function into ONE
    # kernel that reads each input once, writes the weights and reduces each row: the row
    # reduction and the elementwise output iterate over the same [rows, ROW] index space.
    # Written over the flat [B] tensors instead, Inductor splits the 16M-element reduction into
    # partial rows of its own choosing and emits the weights as a second kernel that reads all
    # three inputs again (470 MB of traffic instead of 268 MB, about 0.5 ms instead of 0.3).
    u = torch.minimum(q1, q2) - v
    # exp may overflow to inf; the clip turns that into max_weight (IEEE min(inf, m) = m).
    weights.copy_(torch.exp(beta * u).clamp(max=max_weight))
    # |tau - 1{u < 0}| as arithmetic: torch.where with Python floats would make torch.compile
    # specialize on (and recompile for) every new value of tau.
    terms = torch.abs(tau - (u < 0).float()) * u * u
    # Each row sum covers at most ROW terms, accumulated by Inductor in a blocked tree. Dividing
    # here (not after the final sum) folds the mean into this kernel.
    return terms.sum(dim=1) / B


# q1, q2, v, value_loss, weights are tensors on the GPU
def solve(
    q1: torch.Tensor,
    q2: torch.Tensor,
    v: torch.Tensor,
    value_loss: torch.Tensor,
    weights: torch.Tensor,
    tau: float,
    beta: float,
    max_weight: float,
    B: int,
):
    # The views are made out here: mutating a reshaped slice of an input inside the compiled
    # function trips Inductor's dynamic-shape reshape logic.
    head = B - B % ROW
    parts = []
    for lo, hi in ((0, head), (head, B)):
        if hi > lo:
            views = [t[lo:hi].view(-1, min(ROW, hi - lo)) for t in (q1, q2, v, weights)]
            parts.append(_rows(*views, tau, beta, max_weight, B))
    partials = parts[0] if len(parts) == 1 else torch.cat(parts)
    # At most 4,097 partials: one small reduction, written straight into the output.
    torch.sum(partials, dim=0, keepdim=True, out=value_loss)
