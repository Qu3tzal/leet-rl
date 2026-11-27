import math

import torch

LOG_2 = math.log(2.0)
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

# One compilation per input shape (see below). With fullgraph=True, the default limit of 8
# recompilations would make the ninth shape fail with FailOnRecompileLimitHit (without
# fullgraph, every later shape would silently run in eager mode).
torch._dynamo.config.recompile_limit = 64


# In eager mode every operation below is its own kernel and its own pass over [B, D] memory:
# 24 of them. torch.compile traces the function and Inductor fuses the elementwise chain into
# the row reduction, so mean, log_std and noise are read once, and actions and log_probs are
# written once (the copy_ into the output buffers is folded into the same kernel). Only the
# [D]-sized constant below gets a second, tiny kernel.
# dynamic=False on purpose: a dynamic-shape kernel is tuned (block sizes, warps) for the first
# shape it is compiled for, here the tiny example, and then runs ~35% slower on the large batch.
# Compiling per shape gives every shape its own launch configuration, at ~0.5 s per new shape.
@torch.compile(dynamic=False, fullgraph=True)
def squashed_gaussian(
    mean, log_std, noise, action_scale, action_bias, actions, log_probs, log_std_min, log_std_max
):
    ls = log_std.clamp(log_std_min, log_std_max)
    u = torch.addcmul(mean, ls.exp(), noise)  # the reparameterized sample mean + std * noise
    actions.copy_(torch.tanh(u) * action_scale + action_bias)

    # -log(1 - tanh(u)^2) = 2 (|u| + log(1 + exp(-2|u|)) - log 2). exp(-2|u|) is in (0, 1], so
    # nothing overflows, and nothing cancels: 1 - tanh(u)^2 itself is exactly 0 in float32 once
    # |u| > ~9, where this term is still finite (about 2|u| - 1.39).
    abs_u = u.abs()
    neg_log_dtanh = 2.0 * (abs_u + torch.log1p(torch.exp(-2.0 * abs_u)) - LOG_2)
    # The Gaussian term at the sample: (u - mean) / std is the noise itself, so use it directly.
    per_dim = neg_log_dtanh - 0.5 * noise * noise - ls
    # The per-dimension constants are the same for every row: one tiny reduction over D.
    constant = (torch.log(action_scale) + HALF_LOG_2PI).sum()
    log_probs.copy_(per_dim.sum(dim=1) - constant)


# mean, log_std, noise, action_scale, action_bias, actions, log_probs are tensors on the GPU
def solve(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    noise: torch.Tensor,
    action_scale: torch.Tensor,
    action_bias: torch.Tensor,
    actions: torch.Tensor,
    log_probs: torch.Tensor,
    log_std_min: float,
    log_std_max: float,
    B: int,
    D: int,
):
    squashed_gaussian(
        mean,
        log_std,
        noise,
        action_scale,
        action_bias,
        actions,
        log_probs,
        log_std_min,
        log_std_max,
    )
