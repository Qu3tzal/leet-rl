from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def taps(n_in):
    """Bilinear taps along one axis (half-pixel centers, float32 like torch's interpolate): for
    each of the 84 outputs, the two source indices and the weight of the second one. These are
    compile-time constants, so XLA folds them into the gather indices."""
    i = np.arange(84, dtype=np.float32)
    src = np.maximum((i + np.float32(0.5)) * np.float32(n_in / 84) - np.float32(0.5), 0)
    i0 = np.floor(src).astype(np.int32)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


Y0, Y1, LY = taps(210)
X0, X1, LX = taps(160)


# frames, dones, stack are arrays on the GPU; return stack
@partial(jax.jit, static_argnames=("N",))
def solve(frames: jax.Array, dones: jax.Array, stack: jax.Array, N: int) -> jax.Array:
    # jax.image.resize(gray, (N, 84, 84), "linear", antialias=False) computes the same resize,
    # but it materializes the full-resolution grayscale frames and resizes them with two dense
    # contractions. Gathering each output pixel's taps instead lets XLA fuse the whole pipeline
    # into one loop over the [N, 84, 84] output that reads the uint8 frames directly.
    def lum(yi, xi):
        px = frames[:, :, yi[:, None], xi[None, :]]  # [N, 2, 84, 84, 3]
        rgb = jnp.maximum(px[:, 0], px[:, 1]).astype(jnp.float32)
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    ly = LY[:, None]
    top = (1 - LX) * lum(Y0, X0) + LX * lum(Y0, X1)
    bottom = (1 - LX) * lum(Y1, X0) + LX * lum(Y1, X1)
    new = jnp.clip(jnp.round((1 - ly) * top + ly * bottom), 0, 255).astype(jnp.uint8)
    # JAX is functional: the "in-place" stack update returns a new stack.
    shifted = jnp.concatenate([stack[:, 1:], new[:, None]], axis=1)
    return jnp.where(dones[:, None, None, None] != 0, new[:, None], shifted)
