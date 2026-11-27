import torch

# Static shapes let Inductor keep a whole row of logits in registers (a "persistent reduction")
# and split the batch means over many blocks. With dynamic=True it emits a looped row reduction
# and a single-block batch reduction, which is ~150x slower here. The price of static shapes is
# one compile per (B, A). A training run has a single minibatch shape, but the tests use ~20,
# more than the default limit of 8 recompiles (beyond it, Dynamo silently runs eagerly).
torch._dynamo.config.recompile_limit = 64


@torch.compile(dynamic=False)
def ppo_loss(
    logits,
    actions,
    old_log_probs,
    advantages,
    returns,
    old_values,
    values,
    loss,
    stats,
    clip_eps,
    vf_clip,
    vf_coef,
    ent_coef,
):
    # The math in float32, written so that each row needs only max, sum e^z and sum e^z * z:
    # Inductor fuses it into one pass over the logits, then a few small reductions over B.
    m = logits.amax(dim=1, keepdim=True)
    z = logits - m
    e = z.exp()
    s = e.sum(dim=1)
    log_s = s.log()
    entropy = log_s - (e * z).sum(dim=1) / s  # -sum p log p, without forming p or log p
    logp = z.gather(1, actions.long().unsqueeze(1)).squeeze(1) - log_s

    logratio = logp - old_log_probs
    ratio = logratio.exp()
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    pg = torch.maximum(-advantages * ratio, -advantages * clipped_ratio)
    v_clipped = old_values + (values - old_values).clamp(-vf_clip, vf_clip)
    v_term = torch.maximum((values - returns) ** 2, (v_clipped - returns) ** 2)
    kl = torch.expm1(logratio) - logratio  # (ratio - 1) - log ratio, without rounding ratio - 1
    clipped = ((ratio - 1).abs() > clip_eps).float()

    pg_loss, v_loss, ent = pg.mean(), 0.5 * v_term.mean(), entropy.mean()
    stats.copy_(torch.stack([pg_loss, v_loss, ent, kl.mean(), clipped.mean()]))
    loss.copy_((pg_loss - ent_coef * ent + vf_coef * v_loss).reshape(1))


# logits, actions, old_log_probs, advantages, returns, old_values, values, loss, stats are tensors on the GPU
def solve(
    logits: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    old_values: torch.Tensor,
    values: torch.Tensor,
    loss: torch.Tensor,
    stats: torch.Tensor,
    clip_eps: float,
    vf_clip: float,
    vf_coef: float,
    ent_coef: float,
    B: int,
    A: int,
):
    # The outputs are written inside the compiled graph, so no extra copy kernels.
    ppo_loss(
        logits,
        actions,
        old_log_probs,
        advantages,
        returns,
        old_values,
        values,
        loss,
        stats,
        clip_eps,
        vf_clip,
        vf_coef,
        ent_coef,
    )
