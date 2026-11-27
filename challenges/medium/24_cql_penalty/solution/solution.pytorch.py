import math

import torch

# Each new (B, M) compiles a kernel specialized for it (see dynamic=False below), and so does each
# new value of the Python floats, which become constants of the kernel. In training both are
# fixed, so that is one compile; the tests use 18 combinations, more than the default limit of 8
# after which Dynamo falls back to eager mode (with only a logged warning).
torch._dynamo.config.recompile_limit = 64


# Written like the definition, torch.cat included. Eagerly, that would write the [B, 3M] scores
# and then make four more passes over them for the log-sum-exp (3 ms). Compiled, Inductor turns
# the cat into indexed loads from the three sources inside ONE persistent reduction kernel per
# row block: every input element is read once, the row max and the sum of exponentials are
# computed in registers, and only two [B] vectors are written. Two tiny kernels then take the
# mean. (Check it with TORCH_LOGS=output_code.)
#
# dynamic=False specializes each kernel to its exact shape: at M = 64 a row is a compile-time
# constant of 192 scores, small enough for Inductor to keep whole in registers (a persistent
# reduction).
@torch.compile(dynamic=False)
def _cql_penalty(
    q_rand, q_curr, log_pi_curr, q_next, log_pi_next, q_data, rand_shift, inv_t, t, alpha
):
    scores = torch.cat([q_rand + rand_shift, q_curr - log_pi_curr, q_next - log_pi_next], dim=1)
    soft_max_q = t * torch.logsumexp(scores * inv_t, dim=1)  # max-shifted: cannot overflow
    # Subtract q_data per row, before averaging, so large Q values cancel before the long sum.
    return alpha * (soft_max_q - q_data).mean()


# q_rand, q_curr, log_pi_curr, q_next, log_pi_next, q_data, penalty are tensors on the GPU
def solve(
    q_rand: torch.Tensor,
    q_curr: torch.Tensor,
    log_pi_curr: torch.Tensor,
    q_next: torch.Tensor,
    log_pi_next: torch.Tensor,
    q_data: torch.Tensor,
    penalty: torch.Tensor,
    action_dim: int,
    temperature: float,
    alpha: float,
    B: int,
    M: int,
):
    rand_shift = -action_dim * math.log(0.5)  # -log(0.5^D) = D ln 2
    result = _cql_penalty(
        q_rand,
        q_curr,
        log_pi_curr,
        q_next,
        log_pi_next,
        q_data,
        rand_shift,
        1.0 / temperature,
        temperature,
        alpha,
    )
    penalty.copy_(result.reshape(1))
