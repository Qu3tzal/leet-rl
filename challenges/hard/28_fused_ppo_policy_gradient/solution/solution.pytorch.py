import torch

# torch.compile specializes the kernel to each (B, A) it sees, which takes about a second per new
# shape. The default limit of 8 specializations per function would send the performance test,
# which comes after many differently shaped tests, back to (slow) eager mode.
torch._dynamo.config.recompile_limit = 64


def ppo_loss_and_grad(
    logits, actions, old_log_probs, advantages, loss, grad_logits, clip_eps: float, ent_coef: float
):
    B, A = logits.shape
    # Forward: everything comes from log-probabilities, never from log(softmax(z)), which is
    # -inf (and then NaN) wherever a probability underflows.
    log_p = torch.log_softmax(logits, dim=1)
    p = log_p.exp()
    entropy = -(p * log_p).sum(dim=1)
    idx = actions.long()[:, None]
    ratio = torch.exp(log_p.gather(1, idx).squeeze(1) - old_log_probs)
    surrogate = torch.minimum(
        ratio * advantages, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages
    )
    loss.copy_((-surrogate - ent_coef * entropy).sum(dim=0, keepdim=True) / B)

    # Backward, derived by hand instead of recorded by autograd. The surrogate's derivative with
    # respect to the ratio is A_b, except where the clipped term is the minimum (then it is 0);
    # d ratio / d logits = ratio * (onehot(a) - p) and d H / d logits = -p * (log p + H).
    clipped = ((advantages > 0) & (ratio > 1 + clip_eps)) | (
        (advantages < 0) & (ratio < 1 - clip_eps)
    )
    G = torch.where(clipped, 0.0, advantages * ratio)
    onehot = torch.arange(A, device=logits.device)[None, :] == idx
    grad = p * (G[:, None] + ent_coef * (log_p + entropy[:, None])) - torch.where(
        onehot, G[:, None], 0.0
    )
    grad_logits.copy_(grad / B)


# Written as separate PyTorch ops, this takes ~10 passes over [B, A] in eager mode. Compiled, the
# whole row computation is fused into one "persistent reduction" kernel: each row is loaded once,
# kept in registers while its max, sum and entropy are reduced, and its gradient is written
# straight into grad_logits. A second tiny kernel sums the per-row losses. Compiling the autograd
# version instead cannot do this: its forward and backward are separate graphs, and the forward
# saves log-probabilities to memory for the backward to read back.
fused = torch.compile(ppo_loss_and_grad, dynamic=False)


# logits, actions, old_log_probs, advantages, loss, grad_logits are tensors on the GPU
def solve(
    logits: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    loss: torch.Tensor,
    grad_logits: torch.Tensor,
    clip_eps: float,
    ent_coef: float,
    B: int,
    A: int,
):
    fused(logits, actions, old_log_probs, advantages, loss, grad_logits, clip_eps, ent_coef)
