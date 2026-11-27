from functools import partial

import jax
import jax.numpy as jnp


def ppo_loss(
    params, obs, actions, old_log_probs, advantages, returns, clip_eps, vf_coef, ent_coef, D, H, A
):
    # Static slices of the flat parameter vector: free views inside the compiled program.
    o1, o2 = D * H, D * H + H
    o3, o4 = o2 + H * A, o2 + H * A + A
    W1, b1 = params[:o1].reshape(D, H), params[o1:o2]
    Wp, bp = params[o2:o3].reshape(H, A), params[o3:o4]
    wv, bv = params[o4 : o4 + H], params[o4 + H]

    h = jnp.tanh(obs @ W1 + b1)
    log_pi = jax.nn.log_softmax(h @ Wp + bp, axis=1)
    value = h @ wv + bv
    ratio = jnp.exp(jnp.take_along_axis(log_pi, actions[:, None], axis=1)[:, 0] - old_log_probs)
    surrogate = jnp.minimum(
        ratio * advantages, jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    )
    entropy = -jnp.sum(jnp.exp(log_pi) * log_pi, axis=1)
    v_loss = 0.5 * jnp.mean((value - returns) ** 2)
    return -jnp.mean(surrogate) + vf_coef * v_loss - ent_coef * jnp.mean(entropy)


# obs, actions, old_log_probs, advantages, returns, params, adam_m, adam_v are arrays on the GPU; return params, adam_m, adam_v, loss
# Unlike the starter, the float hyperparameters are static too: traced, they would be shipped
# to the device as fresh scalars on every call (extra host work and tiny copies). Static, they
# are constants of the compiled program, at the price of one compilation per configuration.
@partial(
    jax.jit,
    static_argnames=(
        "step",
        "clip_eps",
        "vf_coef",
        "ent_coef",
        "lr",
        "beta1",
        "beta2",
        "adam_eps",
        "max_grad_norm",
        "B",
        "D",
        "H",
        "A",
    ),
)
def solve(
    obs: jax.Array,
    actions: jax.Array,
    old_log_probs: jax.Array,
    advantages: jax.Array,
    returns: jax.Array,
    params: jax.Array,
    adam_m: jax.Array,
    adam_v: jax.Array,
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
) -> tuple:
    # jax.grad differentiates the loss while the program is traced, so the compiled executable
    # already contains the backward pass: no tape is recorded or replayed at run time, and XLA
    # fuses the elementwise work of the forward, the backward and the optimizer into a few kernels
    # around the matrix products. The whole step is one dispatch.
    loss, grad = jax.value_and_grad(ppo_loss)(
        params,
        obs,
        actions,
        old_log_probs,
        advantages,
        returns,
        clip_eps,
        vf_coef,
        ent_coef,
        D,
        H,
        A,
    )
    # Global-norm clipping, on the device (no host round trip for the norm).
    grad = grad * jnp.minimum(1.0, max_grad_norm / (jnp.sqrt(jnp.sum(grad * grad)) + 1e-6))
    # Adam, as torch.optim.Adam: eps is added to the bias-corrected sqrt(v). The bias corrections
    # are Python floats (static arguments), so they are computed in double precision.
    m = beta1 * adam_m + (1 - beta1) * grad
    v = beta2 * adam_v + (1 - beta2) * grad * grad
    step_size = lr / (1 - beta1**step)
    denom = jnp.sqrt(v) / (1 - beta2**step) ** 0.5 + adam_eps
    return params - step_size * m / denom, m, v, loss.reshape(1)
