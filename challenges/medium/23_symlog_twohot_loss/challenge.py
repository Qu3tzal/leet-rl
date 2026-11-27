from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, TensorSpec


class Lazy(TensorSpec):
    """A tensor built by `make(device)` only when the runner materializes the test, after it has
    seeded the RNG, so structured random inputs are as reproducible as the built-in specs."""

    def __init__(self, make):
        self.make = make

    def materialize(self, device):
        return self.make(device)


def symexp_uniform(B, lo, hi):
    """Targets whose symlog is uniform in [lo, hi): every magnitude from 0 to e^hi appears, so the
    targets fall all over the bin range (and beyond it when [lo, hi) is wider than the range).
    Drawn in float64, so symlog(target) is a generic real number, not a float32 one."""

    def make(device):
        y = torch.empty(B, device=device, dtype=torch.float64).uniform_(lo, hi)
        return (torch.sign(y) * torch.expm1(y.abs())).float()

    return Lazy(make)


def on_bins(B, low, high, K):
    """Targets whose symlog is a bin center b_j (up to float32 rounding), j uniform in [0, K)."""

    def make(device):
        j = torch.randint(0, K, (B,), device=device).double()
        y = low + j * (high - low) / (K - 1)
        return (torch.sign(y) * torch.expm1(y.abs())).float()

    return Lazy(make)


def far_logits(B, K, offset):
    """N(0, 1) logits shifted by +offset or -offset (a random sign per row)."""

    def make(device):
        sign = torch.randint(0, 2, (B, 1), device=device) * 2.0 - 1.0
        return torch.randn(B, K, device=device) + offset * sign

    return Lazy(make)


def outer_peaks(B, K, height, outer):
    """All-zero logits except `height` at one bin per row, drawn among the `outer` lowest and the
    `outer` highest bins: nearly all the mass sits far out in the range."""

    def make(device):
        j = torch.randint(0, outer, (B, 1), device=device)
        j = torch.where(torch.rand(B, 1, device=device) < 0.5, j, K - 1 - j)
        return torch.zeros(B, K, device=device).scatter_(1, j, height)

    return Lazy(make)


class Challenge(ChallengeBase):
    name = "Symlog Two-Hot Critic Loss"
    tags = ["Model-Based"]
    # Both outputs are short reductions (K <= 1,024 terms) of transcendental terms, accumulated in
    # float32 by any reasonable solution. The loss also inherits the conditioning of the two-hot
    # weights: they depend on u = (y - low) / delta, measured in bins, whose float32 rounding is a
    # few ulps of u (up to ~3e-5 bins at K = 255, ~1e-4 at K = 1,024). The loss multiplies that by
    # x_{k+1} - x_k, so the tests keep adjacent logits within a few units of each other wherever a
    # target can land. Over 30 seeds of every test, the float32 CUDA and compiled PyTorch solutions
    # use at most 0.29 of these bounds (the 16,384-row test), while every real bug (a
    # swapped weight, a missing clamp or symlog, raw-space bins, a wrong bin spacing) is off by
    # 1e-2 or more. The prediction is symexp of a mean in [-20, 20]: its relative error equals the
    # absolute error of the mean, a few 1e-6 (at most 0.07 of the bound).
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        loss: torch.Tensor,
        prediction: torch.Tensor,
        low: float,
        high: float,
        B: int,
        K: int,
    ):
        assert logits.shape == (B, K)
        assert targets.shape == loss.shape == prediction.shape == (B,)
        assert logits.dtype == targets.dtype == torch.float32
        assert loss.dtype == prediction.dtype == torch.float32
        assert K >= 2 and low < high

        # The bins, evenly spaced in symlog space: b_k = low + k * delta.
        delta = (high - low) / (K - 1)
        bins = low + delta * torch.arange(K, dtype=torch.float64, device=logits.device)

        # The target in symlog space, clamped to the bin range.
        t = targets.double()
        y = (torch.sign(t) * torch.log1p(t.abs())).clamp(low, high)

        # Two-hot encoding of y: linear-interpolation ("hat") weights max(0, 1 - |y - b_k| / delta).
        # Only the bin at or below y and the bin above it get a nonzero weight, and they sum to 1.
        twohot = (y[:, None] - bins).abs_().div_(-delta).add_(1.0).clamp_(min=0.0)

        # Cross-entropy between the two-hot target and softmax(logits).
        log_probs = torch.log_softmax(logits.double(), dim=1)
        loss.copy_(-(twohot * log_probs).sum(dim=1))
        del twohot

        # Prediction: the expected bin value under softmax(logits), mapped back with symexp.
        mean = log_probs.exp_() @ bins
        prediction.copy_(torch.sign(mean) * torch.expm1(mean.abs()))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "logits": ("float32*", "in"),
            "targets": ("float32*", "in"),
            "loss": ("float32*", "out"),
            "prediction": ("float32*", "out"),
            "low": ("float", "in"),
            "high": ("float", "in"),
            "B": ("int", "in"),
            "K": ("int", "in"),
        }

    def _test(self, B, K, low=-20.0, high=20.0, logits=None, targets=None):
        def given(x):
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        if logits is None:
            logits = Normal((B, K))
        elif isinstance(logits, list):
            logits = given(logits)
        if targets is None:
            targets = symexp_uniform(B, low - 1.0, high + 1.0)
        elif isinstance(targets, list):
            targets = given(targets)
        return {
            "logits": logits,
            "targets": targets,
            "loss": Empty((B,)),
            "prediction": Empty((B,)),
            "low": low,
            "high": high,
            "B": B,
            "K": K,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            5,
            low=-2.0,
            high=2.0,
            logits=[[0, 0, 0, 0, 0], [0, 0, 1, 2, 1], [2, 1, 0, -1, -2], [-1, 0, 1, 2, 3]],
            targets=[0.0, 3.0, -1.0, 100.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # The example, checked against a separate float64 NumPy script that builds the two-hot the
        # DreamerV3 way (index search, distance weights): loss [1.6094379, 1.0826511, 1.7587672,
        # 0.4519144], prediction [0, 0.9401125, -3.2713997, 3.2713997].
        tests.append(self.generate_example_test())
        # K = 2, one row, checked the same way (loss 1.5323931, prediction -1.1416877): the bins
        # are the two endpoints, so the spacing is (high - low) / (K - 1) = 2, not (high - low) / K.
        tests.append(self._test(1, 2, low=-1.0, high=1.0, logits=[[0.5, -1.5]], targets=[0.5]))
        # K = 2 with an asymmetric range and targets on both sides of it: the only bin pair is
        # (0, 1), so a target clamped to high must keep the lower index at K - 2 = 0 (w = 1).
        tests.append(self._test(64, 2, low=-1.0, high=1.5, targets=symexp_uniform(64, -3, 3)))
        # DreamerV3 at initialization: zero logits (uniform probabilities) and zero targets give
        # loss = log(255) and prediction = 0.
        tests.append(self._test(8, 255, logits=Constant((8, 255)), targets=Constant((8,))))
        # Zero targets with an even K: symlog(0) = 0 lies halfway between the two middle bins.
        tests.append(self._test(16, 256, targets=Constant((16,))))
        # Targets exactly on bins (up to float32 rounding), the endpoints included: the bin index
        # and the interpolation weight must come from the same computation, or a target that rounds
        # to just below a bin gets weight 1 on the wrong neighbor.
        tests.append(self._test(512, 255, targets=on_bins(512, -20.0, 20.0, 255)))
        # Most targets beyond a narrow range, on both sides: catches a missing clamp (weights
        # extrapolated outside [0, 1], or a bin index past either end).
        tests.append(self._test(300, 51, low=-5.0, high=5.0, targets=symexp_uniform(300, -12, 12)))
        # Large magnitudes, raw targets far outside [low, high] that symlog maps inside it (1e6 ->
        # 13.8, 4e8 -> 19.8), and beyond the range up to the float32 limit (1e9 -> 20.7,
        # 3e38 -> 88.6).
        big = [1e6, -1e6, 3.5e7, -1e8, 4e8, -4e8, 1e9, -3e38]
        tests.append(self._test(8, 255, targets=big))
        # Negative targets only: catches a symlog that drops the sign or takes log1p of x.
        tests.append(self._test(256, 255, targets=symexp_uniform(256, -21.0, 0.0)))
        # An asymmetric range: catches bins hard-coded as symmetric or as DreamerV3's [-20, 20].
        tests.append(self._test(200, 101, low=-3.0, high=7.0))
        # Logits around +90 or -90: exp overflows float32 (to inf, above 88.7) unless the row
        # maximum is subtracted first; around -90 the terms are subnormal, which fast-math
        # exponentials flush to zero.
        tests.append(self._test(128, 255, logits=far_logits(128, 255, 90.0)))
        # Peaked logits, the mass on one of the outer bins (|b_j| >= 12): predictions from about
        # 1.6e5 to 4.85e8 in magnitude. The targets stay inside [-10, 10], away from the peaks.
        tests.append(
            self._test(
                128,
                255,
                logits=outer_peaks(128, 255, 30.0, 51),
                targets=symexp_uniform(128, -10, 10),
            )
        )
        # Rows that are not a multiple of the block width (33 and 300 columns), and the largest K.
        tests.append(self._test(5, 33, low=-4.0, high=4.0))
        tests.append(self._test(37, 300, low=-10.0, high=10.0))
        # At K = 1,024 a float32 bin position u is only good to ~1e-4 bins, and the loss multiplies
        # that by the gap between adjacent logits: small logits keep the test well-conditioned.
        tests.append(self._test(3, 1024, logits=Normal((3, 1024), std=0.25)))
        # A realistic batch: DreamerV3's critic sees 16 x 64 start states imagined for 16 steps.
        tests.append(self._test(16384, 255))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(262144, 255)
