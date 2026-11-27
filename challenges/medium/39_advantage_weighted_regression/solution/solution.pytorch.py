import math

import torch

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


# mean, log_std, actions, returns, values, q_data, q_pi, weights, loss are tensors on the GPU
def solve(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    actions: torch.Tensor,
    returns: torch.Tensor,
    values: torch.Tensor,
    q_data: torch.Tensor,
    q_pi: torch.Tensor,
    weights: torch.Tensor,
    loss: torch.Tensor,
    beta: float,
    max_weight: float,
    mode: int,
    B: int,
    D: int,
    M: int,
):
    # Negative log-likelihood per row, -log N(a; mu, sigma) = sum_d (z^2 / 2 + log sigma) + const,
    # in five kernels over the [B, D] tensors: sub, exp, in-place div, addcmul and a row sum.
    z = torch.sub(actions, mean).div_(log_std.exp())
    nll = torch.addcmul(log_std, z, z, value=0.5).sum(dim=1).add_(D * HALF_LOG_2PI)

    if mode == 0:
        # AWR. Clip the exponent rather than the weight: exp(min(x, log w_max)) equals
        # min(exp(x), w_max), but exp never sees an argument large enough to overflow.
        x = torch.sub(returns, values, out=weights).div_(beta)
        x.clamp_(max=math.log(max_weight)).exp_()
    else:
        # AWAC. The batch softmax in two global reductions, both multi-block: the max, then
        # the sum of exp(x - max). (torch.softmax over a single 1M-element row runs on one
        # thread block.) The max and the sum stay on the GPU as 0-d tensors: no host sync.
        x = torch.sub(q_data, q_pi.mean(dim=1), out=weights).div_(beta)
        x.sub_(x.max()).exp_()
        x.mul_(B / x.sum())

    # loss = -(1 / B) sum_b w_b log pi(a_b | s_b), as one dot product.
    loss[0] = torch.dot(weights, nll) / B
