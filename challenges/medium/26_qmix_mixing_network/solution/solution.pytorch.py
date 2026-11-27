import torch


# Every hypernetwork reads the same states, so their weights are concatenated into one [S, N]
# matrix (N = A*E + 3E) and the states are multiplied once. torch.compile keeps that product on
# cuBLAS and fuses everything after it (biases, abs, the per-sample mixing over agents, elu,
# both heads and the final sum over E) into two kernels that read the [B, N] product once.
# dynamic=False compiles one specialized graph per test shape; the limit is raised for them.
@torch.compile(dynamic=False)
def _qmix(agent_qs, states, w_cat, b_cat, v2_weight, v2_bias, A: int, E: int):
    B = states.shape[0]
    pre = states @ w_cat + b_cat  # [B, A*E + 3E]: the only matrix product
    w1 = pre[:, : A * E].abs().view(B, A, E)
    b1 = pre[:, A * E : (A + 1) * E]
    w_final = pre[:, (A + 1) * E : (A + 2) * E].abs()
    v_hidden = torch.relu(pre[:, (A + 2) * E :])
    # Per-sample [1, A] x [A, E] as a broadcast multiply and a sum over agents: unlike bmm,
    # Inductor can fuse it with the abs before and the elu after.
    hidden = torch.nn.functional.elu((agent_qs.unsqueeze(2) * w1).sum(1) + b1)
    return (hidden * w_final).sum(1) + (v_hidden * v2_weight).sum(1) + v2_bias


torch._dynamo.config.cache_size_limit = 64


# agent_qs, states, hyper_w1_weight, hyper_w1_bias, hyper_b1_weight, hyper_b1_bias, hyper_wf_weight, hyper_wf_bias, v1_weight, v1_bias, v2_weight, v2_bias, q_tot are tensors on the GPU
def solve(
    agent_qs: torch.Tensor,
    states: torch.Tensor,
    hyper_w1_weight: torch.Tensor,
    hyper_w1_bias: torch.Tensor,
    hyper_b1_weight: torch.Tensor,
    hyper_b1_bias: torch.Tensor,
    hyper_wf_weight: torch.Tensor,
    hyper_wf_bias: torch.Tensor,
    v1_weight: torch.Tensor,
    v1_bias: torch.Tensor,
    v2_weight: torch.Tensor,
    v2_bias: torch.Tensor,
    q_tot: torch.Tensor,
    B: int,
    A: int,
    S: int,
    E: int,
):
    # Concatenating ~180 KB of weights is negligible next to reading the [B, S] states 4 times.
    w_cat = torch.cat([hyper_w1_weight, hyper_b1_weight, hyper_wf_weight, v1_weight], dim=1)
    b_cat = torch.cat([hyper_w1_bias, hyper_b1_bias, hyper_wf_bias, v1_bias])
    q_tot.copy_(_qmix(agent_qs, states, w_cat, b_cat, v2_weight, v2_bias, A, E))
