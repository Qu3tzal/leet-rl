import torch


# q_pi, dq_da, pi_actions, data_actions, loss, grad_actions are tensors on the GPU
def solve(
    q_pi: torch.Tensor,
    dq_da: torch.Tensor,
    pi_actions: torch.Tensor,
    data_actions: torch.Tensor,
    loss: torch.Tensor,
    grad_actions: torch.Tensor,
    alpha: float,
    B: int,
    D: int,
):
    # Pass 1, over q_pi only (B floats): the gradient needs lambda / B = alpha / sum|q|. It stays a
    # 0-dim tensor on the GPU; float(...) or .item() would stall the CPU until the GPU caught up.
    q_abs_sum = torch.linalg.vector_norm(q_pi, ord=1)
    c = alpha / q_abs_sum

    # Pass 2, over the [B, D] tensors, done in place in the output buffer (no temporaries).
    # pi - a is computed once; the BC sum and the gradient both reuse it.
    torch.sub(pi_actions, data_actions, out=grad_actions)
    diff = grad_actions.view(-1)
    bc_sum = torch.dot(diff, diff)  # sum (pi - a)^2
    # grad = 2 (pi - a) / (B D) - (lambda / B) dq: c is a tensor, so addcmul_ takes it directly.
    grad_actions.mul_(2.0 / (B * D)).addcmul_(dq_da, c, value=-1.0)

    # loss = -alpha * sum(q) / sum|q| + sum (pi - a)^2 / (B D), assembled on the GPU.
    torch.addcdiv(bc_sum / (B * D), q_pi.sum(), q_abs_sum, value=-alpha, out=loss.view(()))
