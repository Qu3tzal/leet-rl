import torch


def _weighted_is(log_probs, behavior_log_probs, episode_returns, lengths, T: int):
    # Step t of episode n is real if t < L_n. Select with where, never multiply by the mask:
    # the padding holds huge values, log pi - log mu can overflow to inf there, and inf * 0 = NaN.
    valid = torch.arange(T, device=log_probs.device) < lengths[:, None]
    # Log-space accumulation: sum the per-step log-ratios (the product of hundreds of ratios
    # overflows float32), and sum the log-ratios rather than subtracting two summed
    # log-likelihoods, which are thousands each and cancel catastrophically.
    log_w = torch.where(valid, log_probs - behavior_log_probs, 0.0).sum(dim=1)
    log_lik = torch.where(valid, log_probs, 0.0).sum(dim=1)
    # Self-normalization is a softmax over the batch; torch.softmax subtracts the max first.
    w = torch.softmax(log_w, dim=0)
    return w, 1.0 / (w * w).sum(), -(w * episode_returns * log_lik).sum()


# Eagerly, _weighted_is runs about ten kernels, and the [N, T] ones (the mask, the subtraction,
# both where's, both sums) each make a full pass over memory: ~1.3 GB of traffic. torch.compile
# fuses the mask, the subtraction and both row sums into a single reduction kernel that reads
# each input once, plus a few tiny kernels for the softmax over the batch.
#
# dynamic=False: compile (and tune) one kernel per shape. A dynamic-shape kernel is tuned for the
# first shape it sees; here that is the 3 x 4 example, and the resulting softmax over 32,768
# log-weights ran as a single 2 ms loop. The tests use 17 shapes, more than Dynamo's default of 8
# recompilations per function (beyond which it silently falls back to eager), so raise the limit.
torch._dynamo.config.recompile_limit = 64
_compiled = torch.compile(_weighted_is, dynamic=False)


# log_probs, behavior_log_probs, episode_returns, lengths, weights, ess, loss are tensors on the GPU
def solve(
    log_probs: torch.Tensor,
    behavior_log_probs: torch.Tensor,
    episode_returns: torch.Tensor,
    lengths: torch.Tensor,
    weights: torch.Tensor,
    ess: torch.Tensor,
    loss: torch.Tensor,
    N: int,
    T: int,
):
    w, effective_size, surrogate = _compiled(
        log_probs, behavior_log_probs, episode_returns, lengths, T
    )
    weights.copy_(w)
    ess.copy_(effective_size.reshape(1))
    loss.copy_(surrogate.reshape(1))
