from functools import partial

import jax
import jax.numpy as jnp


# jac, probs, g are arrays on the GPU; return x
@partial(jax.jit, static_argnames=("iters", "B", "A", "P"))
def solve(
    jac: jax.Array,
    probs: jax.Array,
    g: jax.Array,
    damping: float,
    iters: int,
    B: int,
    A: int,
    P: int,
) -> jax.Array:
    J = jac.reshape(B * A, P)

    def fisher_vector_product(v):
        pu = probs * (J @ v).reshape(B, A)
        w = pu - probs * pu.sum(axis=1, keepdims=True)
        return (w.reshape(-1) @ J) / B + damping * v

    # The whole loop is one compiled XLA while-loop: alpha, beta and rho never leave the GPU.
    # jax.scipy.sparse.linalg.cg(fisher_vector_product, g, tol=1e-10, maxiter=iters) implements
    # the same recurrence and stopping rule, but spends an extra product on r0 = g - H x0.
    def cg_iteration(_, state):
        x, r, d, rho = state
        active = rho > threshold
        z = fisher_vector_product(d)
        alpha = jnp.where(active, rho / jnp.dot(d, z), 0.0)
        x = x + alpha * d
        r = r - alpha * z
        rho_new = jnp.where(active, jnp.dot(r, r), 0.0)  # pinned to 0 once stopped
        beta = jnp.where(active, rho_new / rho, 0.0)
        return x, r, r + beta * d, rho_new

    rho0 = jnp.dot(g, g)
    threshold = 1e-20 * rho0
    x, _, _, _ = jax.lax.fori_loop(0, iters, cg_iteration, (jnp.zeros_like(g), g, g, rho0))
    return x
