"""What every LeetRL challenge is built from.

A challenge is a `Challenge(ChallengeBase)` class in
`challenges/<difficulty>/<id>_<name>/challenge.py`. It declares the `solve` signature, a reference
implementation, and the tests. The runner calls the reference and the user's `solve` on the same
inputs and compares their outputs with `check`.
"""

import ctypes
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import torch

# ---------------------------------------------------------------- signature types
# A signature maps each `solve` parameter, in order, to (type, direction). Pointer types are GPU
# tensors (contiguous, of that dtype); the others are plain scalars. Directions: "in" (read only),
# "out" (write only: the runner fills it with garbage first) and "inout" (read, then update).
TENSOR_TYPES = {
    # type: (torch dtype, C element type, C header it needs)
    "float32*": (torch.float32, "float", None),
    "float16*": (torch.float16, "__half", "cuda_fp16.h"),
    "bfloat16*": (torch.bfloat16, "__nv_bfloat16", "cuda_bf16.h"),
    "int32*": (torch.int32, "int", None),
    "int64*": (torch.int64, "long long", None),
    "uint8*": (torch.uint8, "unsigned char", None),
    "bool*": (torch.bool, "bool", None),
}
SCALAR_TYPES = {
    # type: (ctypes type, C type, Python type)
    "int": (ctypes.c_int, "int", int),
    "int64": (ctypes.c_longlong, "long long", int),
    "float": (ctypes.c_float, "float", float),
}
DIRECTIONS = ("in", "out", "inout")


# ---------------------------------------------------------------- lazy random inputs
class TensorSpec:
    """A tensor described by shape and distribution, created on the device only when a test runs.
    Tests may mix these with real tensors and scalars."""

    def __init__(self, shape, dtype="float32"):
        self.shape = tuple(shape)
        self.dtype = getattr(torch, dtype)

    def materialize(self, device):
        raise NotImplementedError


class Uniform(TensorSpec):
    """Floats uniform in [low, high)."""

    def __init__(self, shape, low=0.0, high=1.0, dtype="float32"):
        super().__init__(shape, dtype)
        self.low, self.high = low, high

    def materialize(self, device):
        return torch.empty(self.shape, device=device, dtype=self.dtype).uniform_(
            self.low, self.high
        )


class Normal(TensorSpec):
    """Gaussian floats."""

    def __init__(self, shape, mean=0.0, std=1.0, dtype="float32"):
        super().__init__(shape, dtype)
        self.mean, self.std = mean, std

    def materialize(self, device):
        return torch.empty(self.shape, device=device, dtype=self.dtype).normal_(self.mean, self.std)


class Integers(TensorSpec):
    """Integers uniform in [low, high)."""

    def __init__(self, shape, low, high, dtype="int32"):
        super().__init__(shape, dtype)
        self.low, self.high = low, high

    def materialize(self, device):
        return torch.randint(self.low, self.high, self.shape, device=device, dtype=self.dtype)


class Bernoulli(TensorSpec):
    """1 with probability p, else 0 (e.g. episode-done flags)."""

    def __init__(self, shape, p=0.5, dtype="uint8"):
        super().__init__(shape, dtype)
        self.p = p

    def materialize(self, device):
        return (torch.rand(self.shape, device=device) < self.p).to(self.dtype)


class Constant(TensorSpec):
    """Every element equal to `value`."""

    def __init__(self, shape, value=0.0, dtype="float32"):
        super().__init__(shape, dtype)
        self.value = value

    def materialize(self, device):
        return torch.full(self.shape, self.value, device=device, dtype=self.dtype)


class Empty(TensorSpec):
    """An output buffer. Its initial contents are garbage (see `fill_garbage`)."""

    def materialize(self, device):
        return fill_garbage(torch.empty(self.shape, device=device, dtype=self.dtype))


def fill_garbage(t):
    """Fills an "out" tensor so that elements a solution forgets to write fail the comparison."""
    if t.dtype.is_floating_point:
        return t.fill_(float("nan"))
    if t.dtype == torch.bool:
        return t.fill_(True)
    if t.dtype == torch.uint8:
        return t.fill_(0xCD)
    return t.fill_(torch.iinfo(t.dtype).min)


def materialize(test, device):
    return {k: v.materialize(device) if isinstance(v, TensorSpec) else v for k, v in test.items()}


# ---------------------------------------------------------------- comparison
def compare(name, got, expected, atol, rtol):
    """Returns a description of how `got` differs from `expected`, or None if they match within
    |got - expected| <= atol + rtol * |expected| (NaN matches NaN)."""
    if not torch.is_tensor(got):
        return f"{name}: expected a tensor, got {type(got).__name__}"
    if got.numel() != expected.numel():
        return f"{name}: expected shape {tuple(expected.shape)}, got {tuple(got.shape)}"
    g = got.detach().reshape(expected.shape).double()
    e = expected.detach().double()
    bad = ~torch.isclose(g, e, rtol=rtol, atol=atol, equal_nan=True)
    n_bad = int(bad.sum())
    if not n_bad:
        return None
    idx = tuple(torch.nonzero(bad)[0].tolist())
    finite = bad & torch.isfinite(g) & torch.isfinite(e)
    worst = f", max abs error {(g - e)[finite].abs().max().item():.3g}" if finite.any() else ""
    return (
        f"{name}: {n_bad:,} of {e.numel():,} elements differ{worst}. "
        f"First at index {list(idx)}: got {g[idx].item():.7g}, expected {e[idx].item():.7g}"
    )


# ---------------------------------------------------------------- the challenge
class ChallengeBase(ABC):
    name: str  # display name; also the URL slug, so letters, digits, spaces and hyphens only
    tags: List[str] = []  # algorithm families, e.g. ["PPO", "Policy Gradient"]
    atol: float = 1e-5
    rtol: float = 1e-5

    def __init__(self, device: str = "cuda"):
        self.device = device

    @abstractmethod
    def reference_impl(self, **kwargs) -> None:
        """Same parameters as `solve`. Writes the "out"/"inout" tensors in place."""

    @abstractmethod
    def get_solve_signature(self) -> Dict[str, tuple]:
        """{parameter: (type, direction)} in `solve` parameter order. See TENSOR_TYPES."""

    @abstractmethod
    def generate_example_test(self) -> Dict[str, Any]:
        """The small test shown by Run, matching the first example in challenge.html."""

    @abstractmethod
    def generate_functional_test(self) -> List[Dict[str, Any]]:
        """The correctness tests run by Submit."""

    @abstractmethod
    def generate_performance_test(self) -> Dict[str, Any]:
        """The timed test. Called once per timed run, so every run gets fresh inputs."""

    def check(
        self, test: Dict[str, Any], got: Dict[str, Any], expected: Dict[str, torch.Tensor]
    ) -> Optional[str]:
        """Returns None if the solution's outputs `got` are acceptable, else what is wrong.

        `test` holds the inputs (as they were before either implementation ran) and `expected` the
        reference outputs. Override this when exact agreement is ill-posed, e.g. an argmax whose
        top two scores are within rounding error of each other."""
        for name, e in expected.items():
            error = compare(name, got[name], e, self.atol, self.rtol)
            if error:
                return error
        return None
