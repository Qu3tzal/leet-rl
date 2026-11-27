from functools import partial

import jax
import jax.numpy as jnp


# q_values, uniforms, random_actions are arrays on the GPU; return actions
@partial(jax.jit, static_argnames=("B", "A"))
def solve(
    q_values: jax.Array,
    uniforms: jax.Array,
    random_actions: jax.Array,
    epsilon: float,
    B: int,
    A: int,
) -> jax.Array:
    # Under jit, XLA compiles this into two kernels: a row reduction that writes each row's
    # (max, argmax) pair, and an elementwise select. Indices stay int32 throughout, so there is
    # no int64 temporary and no conversion pass, unlike eager PyTorch. epsilon is traced, not
    # static: a new epsilon reuses the compiled code (it arrives as a float32 scalar). Like any
    # whole-array program, this reads all of q_values, including the rows that explore.
    greedy = jnp.argmax(q_values, axis=1).astype(jnp.int32)  # the lowest index wins ties
    return jnp.where(uniforms < epsilon, random_actions, greedy)
