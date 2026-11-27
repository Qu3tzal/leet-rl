from functools import partial

import jax
import jax.numpy as jnp


# logits, actions, old_log_probs, advantages, returns, old_values, values are arrays on the GPU; return loss, stats
@partial(jax.jit, static_argnames=("B", "A"))
def solve(
    logits: jax.Array,
    actions: jax.Array,
    old_log_probs: jax.Array,
    advantages: jax.Array,
    returns: jax.Array,
    old_values: jax.Array,
    values: jax.Array,
    clip_eps: float,
    vf_clip: float,
    vf_coef: float,
    ent_coef: float,
    B: int,
    A: int,
) -> tuple:
    # XLA fuses the elementwise math into a handful of reductions; the coefficients are traced,
    # so changing them does not recompile (only the shapes are static).
    # The optimization barrier matters: without it, XLA recognizes max -> subtract -> exp -> sum
    # as a softmax and emits its dedicated softmax kernel, which writes the shifted logits z back
    # to memory as a [B, A] tensor for the next kernels to re-read (~1.2 ms instead of ~0.8). The
    # barrier only stops that rewrite: the row max is one pass, s and t a second, fused one.
    m = jax.lax.optimization_barrier(jnp.max(logits, axis=1, keepdims=True))
    z = logits - m
    e = jnp.exp(z)
    s = jnp.sum(e, axis=1)
    log_s = jnp.log(s)
    entropy = log_s - jnp.sum(e * z, axis=1) / s  # -sum p log p, without forming p or log p
    logp = jnp.take_along_axis(z, actions[:, None], axis=1)[:, 0] - log_s

    logratio = logp - old_log_probs
    ratio = jnp.exp(logratio)
    clipped_ratio = jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps)
    pg = jnp.maximum(-advantages * ratio, -advantages * clipped_ratio)
    v_clipped = old_values + jnp.clip(values - old_values, -vf_clip, vf_clip)
    v_term = jnp.maximum((values - returns) ** 2, (v_clipped - returns) ** 2)
    kl = jnp.expm1(logratio) - logratio  # (ratio - 1) - log ratio
    clipped = (jnp.abs(ratio - 1) > clip_eps).astype(jnp.float32)

    pg_loss, v_loss, ent = jnp.mean(pg), 0.5 * jnp.mean(v_term), jnp.mean(entropy)
    stats = jnp.stack([pg_loss, v_loss, ent, jnp.mean(kl), jnp.mean(clipped)])
    loss = pg_loss - ent_coef * ent + vf_coef * v_loss
    return loss[None], stats
