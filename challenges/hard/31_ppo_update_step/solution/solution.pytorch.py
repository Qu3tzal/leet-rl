import math

import torch

# One PPO step without autograd. The backward pass is written out by hand (the editorial derives
# it), every gradient is written straight into one flat buffer laid out like params, clipping and
# Adam run on the flat vectors, and nothing waits for the host (the clipping norm stays a device
# tensor). That is still ~50 small kernels, and at this size each one costs more to launch than
# to run, so the whole step is captured once per configuration in a CUDA graph: a call is then
# three copies (obs into its padded buffer, the rest in two multi-tensor copies) and one replay.


def ppo_step(
    X1,
    actions,
    old_log_probs,
    advantages,
    returns,
    params,
    adam_m,
    adam_v,
    loss,
    X2,
    grad,
    step,
    clip_eps,
    vf_coef,
    ent_coef,
    lr,
    beta1,
    beta2,
    adam_eps,
    max_grad_norm,
    B,
    D,
    H,
    A,
):
    # X1 = [obs | 1] is [B, D + 1] and X2 = [h | 1] is [B, H + 1]. In params each bias directly
    # follows its weight matrix, so W1;b1 is one (D + 1) x H matrix, Wp;bp is (H + 1) x A and
    # wv;bv is (H + 1): with a column of ones, every layer is a single matmul, and so is the
    # gradient of each weight matrix together with its bias.
    o2 = (D + 1) * H
    o4 = o2 + (H + 1) * A
    W1a, Wpa, wva = params[:o2].view(D + 1, H), params[o2:o4].view(H + 1, A), params[o4:]
    gW1a, gWpa, gwva = grad[:o2].view(D + 1, H), grad[o2:o4].view(H + 1, A), grad[o4:]
    h = X2[:, :H]

    # Forward.
    torch.tanh(X1 @ W1a, out=h)
    logits = X2 @ Wpa
    value = X2 @ wva
    logp_all = torch.log_softmax(logits, dim=1)  # stable: never exp(logits) directly
    p = logp_all.exp()
    entropy = (p * logp_all).sum(1).neg_()
    idx = actions.long().unsqueeze(1)
    ratio = (logp_all.gather(1, idx).squeeze(1) - old_log_probs).exp_()
    surr1 = ratio * advantages
    surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps).mul_(advantages)
    err = value - returns
    per_sample = torch.minimum(surr1, surr2).neg_().addcmul_(err, err, value=0.5 * vf_coef)
    torch.mean(per_sample.sub_(entropy, alpha=ent_coef), 0, keepdim=True, out=loss)

    # Backward. c = d loss / d log pi(a): the surrogate has a gradient only where min() picks
    # the unclipped term, and there d(ratio * adv) / d log pi(a) = ratio * adv.
    c = torch.where(surr1 <= surr2, surr1, 0.0).mul_(-1.0 / B)
    # d log pi(a) / dz = onehot(a) - p and d entropy / dz = -p * (log p + entropy), so
    # dz = c * (onehot - p) + (ent_coef / B) * p * (log p + entropy).
    dz = (logp_all + entropy.unsqueeze(1)).mul_(ent_coef / B).sub_(c.unsqueeze(1)).mul_(p)
    dz.scatter_add_(1, idx, c.unsqueeze(1))
    dv = err.mul_(vf_coef / B)
    torch.mm(X2.t(), dz, out=gWpa)  # dWp and dbp in one matmul
    torch.mv(X2.t(), dv, out=gwva)  # dwv and dbv
    dh = torch.addr(dz @ Wpa[:H].t(), dv, wva[:H])  # both heads feed the shared trunk
    dpre = torch.ops.aten.tanh_backward(dh, h)  # dh * (1 - h^2), one kernel
    torch.mm(X1.t(), dpre, out=gW1a)  # dW1 and db1

    # Global-norm clipping (as torch.nn.utils.clip_grad_norm_), then Adam (as torch.optim.Adam).
    # The bias corrections are Python floats: step is known on the host.
    coef = (max_grad_norm / (torch.linalg.vector_norm(grad) + 1e-6)).clamp_(max=1.0)
    grad.mul_(coef)
    adam_m.lerp_(grad, 1 - beta1)
    adam_v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    denom = (adam_v.sqrt() / math.sqrt(1 - beta2**step)).add_(adam_eps)
    params.addcdiv_(adam_m, denom, value=-lr / (1 - beta1**step))


_graphs = {}  # one captured step per configuration (shapes and scalars are baked into a graph)


def capture(actions, old_log_probs, advantages, returns, params, adam_m, adam_v, loss, scalars):
    B, D, H = scalars[-4], scalars[-3], scalars[-2]
    # Static buffers: the graph always reads and writes these addresses.
    static = [
        torch.ones(B, D + 1, device=params.device),  # X1; its last column stays 1
        actions.clone(),
        old_log_probs.clone(),
        advantages.clone(),
        returns.clone(),
        params.clone(),
        adam_m.clone(),
        adam_v.clone(),
        torch.empty_like(loss),
        torch.ones(B, H + 1, device=params.device),  # X2; its last column stays 1
        torch.empty_like(params),  # the flat gradient
    ]
    # Warm up on a side stream first (cuBLAS initializes its workspaces on first use), as the
    # CUDA graph documentation recommends, on copies so that the static state is not touched.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        ppo_step(*[t.clone() for t in static], *scalars)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ppo_step(*static, *scalars)
    return graph, static


# obs, actions, old_log_probs, advantages, returns, params, adam_m, adam_v, loss are tensors on the GPU
def solve(
    obs: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    params: torch.Tensor,
    adam_m: torch.Tensor,
    adam_v: torch.Tensor,
    loss: torch.Tensor,
    step: int,
    clip_eps: float,
    vf_coef: float,
    ent_coef: float,
    lr: float,
    beta1: float,
    beta2: float,
    adam_eps: float,
    max_grad_norm: float,
    B: int,
    D: int,
    H: int,
    A: int,
):
    scalars = (
        step,
        clip_eps,
        vf_coef,
        ent_coef,
        lr,
        beta1,
        beta2,
        adam_eps,
        max_grad_norm,
        B,
        D,
        H,
        A,
    )
    key = (obs.device, *scalars)
    if key not in _graphs:
        _graphs[key] = capture(
            actions, old_log_probs, advantages, returns, params, adam_m, adam_v, loss, scalars
        )
    graph, static = _graphs[key]
    # The caller's tensors live at new addresses on every call, so copy them in and out. Each
    # _foreach_copy_ is one multi-tensor kernel per dtype instead of a launch per tensor.
    static[0][:, :D].copy_(obs)
    torch._foreach_copy_(
        static[1:8], [actions, old_log_probs, advantages, returns, params, adam_m, adam_v]
    )
    graph.replay()
    torch._foreach_copy_([params, adam_m, adam_v, loss], static[5:9])
