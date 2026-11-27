import torch
import triton
import triton.language as tl


@triton.jit
def gae_kernel(
    rewards,
    values,
    dones,
    last_values,
    advantages,
    returns,
    gamma,
    lam,
    T,
    N,
    BLOCK: tl.constexpr,
):
    # Each program owns BLOCK environments and walks their whole rollout backwards, keeping the
    # running advantage in registers. Time-major storage makes every load and store coalesced.
    envs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = envs < N
    next_value = tl.load(last_values + envs, mask=mask, other=0.0)
    gae = tl.zeros([BLOCK], dtype=tl.float32)
    # The loads of step t do not depend on the carry, so the loop is software-pipelined: the
    # next steps' data is already in flight while this step's arithmetic runs.
    for i in tl.range(0, T, num_stages=4):
        offs = (T - 1 - i) * N + envs
        r = tl.load(rewards + offs, mask=mask, other=0.0)
        v = tl.load(values + offs, mask=mask, other=0.0)
        m = 1.0 - tl.load(dones + offs, mask=mask, other=1).to(tl.float32)
        gae = r + gamma * m * next_value - v + gamma * lam * m * gae
        tl.store(advantages + offs, gae, mask=mask)
        tl.store(returns + offs, gae + v, mask=mask)
        next_value = v


# rewards, values, dones, last_values, advantages, returns are tensors on the GPU
def solve(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_values: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    gamma: float,
    lam: float,
    T: int,
    N: int,
):
    # 128 environments per single-warp program: 4 per thread, for more independent loads in flight.
    BLOCK = 128
    gae_kernel[(triton.cdiv(N, BLOCK),)](
        rewards,
        values,
        dones,
        last_values,
        advantages,
        returns,
        gamma,
        lam,
        T,
        N,
        BLOCK=BLOCK,
        num_warps=1,
    )
