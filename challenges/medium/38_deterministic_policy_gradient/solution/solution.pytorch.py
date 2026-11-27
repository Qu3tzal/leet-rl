import torch


# states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2, actor_loss, grad_Wa1, grad_ba1, grad_Wa2, grad_ba2 are tensors on the GPU
def solve(
    states: torch.Tensor,
    Wa1: torch.Tensor,
    ba1: torch.Tensor,
    Wa2: torch.Tensor,
    ba2: torch.Tensor,
    Wq1: torch.Tensor,
    bq1: torch.Tensor,
    wq2: torch.Tensor,
    bq2: torch.Tensor,
    actor_loss: torch.Tensor,
    grad_Wa1: torch.Tensor,
    grad_ba1: torch.Tensor,
    grad_Wa2: torch.Tensor,
    grad_ba2: torch.Tensor,
    max_action: float,
    B: int,
    S: int,
    D: int,
    H: int,
):
    # [s, a] @ Wq1 = s @ Wq1[:S] + a @ Wq1[S:]: two GEMMs into one buffer instead of building the
    # [B, S + D] concatenation. Both slices are views, so nothing is copied.
    Wq1_s, Wq1_a = Wq1[:S], Wq1[S:]

    # ---- Forward, in float32 and without an autograd graph. In-place activations reuse buffers.
    h1 = torch.addmm(ba1, states, Wa1).relu_()  # [B, H] actor hidden layer
    u = torch.addmm(ba2, h1, Wa2).tanh_()  # [B, D] tanh(z2)
    a = u * max_action  # [B, D] the action mu(s)
    hq = torch.addmm(bq1, states, Wq1_s).addmm_(a, Wq1_a).relu_()  # [B, H] critic hidden layer
    # actor_loss = -mean_b (hq_b . wq2 + bq2): sum the columns of hq once, then a tiny dot.
    torch.sub(torch.dot(hq.sum(0), wq2).mul_(-1.0 / B), bq2, out=actor_loss)

    # ---- Backward through the frozen critic, into the action.
    # dL/dzq = -(1/B) relu'(zq) * wq2, then dL/da = dL/dzq @ Wq1_a^T. The per-unit factors
    # -wq2 / B do not depend on the sample, so fold them into a tiny [H, D] matrix once; what
    # is left is relu'(zq) @ M. Since hq = relu(zq) >= 0, sign(hq) is exactly relu'(zq) (with
    # relu'(0) = 0), computed in place over the buffer we no longer need.
    M = Wq1_a.t() * (wq2 * (-1.0 / B)).unsqueeze(1)  # [H, D]
    dL_da = hq.sign_() @ M  # [B, D] the deterministic policy gradient, per sample
    # Through a = max_action * tanh(z2): dL/dz2 = max_action * (1 - u^2) * dL/da.
    dz2 = dL_da.mul_(u.square_().neg_().add_(1.0)).mul_(max_action)  # [B, D]

    # ---- Backward through the actor. Weight gradients are reductions over the batch,
    # dW = X^T delta, which is a GEMM: write them straight into the output buffers.
    torch.mm(h1.t(), dz2, out=grad_Wa2)
    torch.sum(dz2, 0, out=grad_ba2)
    dz1 = (dz2 @ Wa2.t()).mul_(h1.sign_())  # [B, H] relu'(z1) = sign(h1), again in place
    # Bias gradient = the same GEMM with a column of ones appended to the inputs: one pass
    # over dz1 yields [grad_Wa1; grad_ba1] together instead of a GEMM plus a separate sum.
    ones = states.new_ones(B, 1)
    grads = torch.cat([states, ones], 1).t() @ dz1  # [S + 1, H]
    grad_Wa1.copy_(grads[:S])
    grad_ba1.copy_(grads[S])
