import math
from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, TensorSpec, Uniform, compare


class Challenge(ChallengeBase):
    name = "Squashed Gaussian Policy"
    tags = ["SAC"]
    # actions: elementwise float32 math (exp, one multiply-add, tanh, scale and bias) with
    # |actions| <= 20; each step is within a few ulp, so 1e-5 is several times the worst error.
    atol = 1e-5
    rtol = 1e-5
    # log_probs: a sum over D <= 256 terms, each up to ~2|u| (40 at |u| = 20, 160 at the largest
    # |u| the constraints allow). Rounding u itself to float32 moves log(1 - tanh(u)^2) by up to
    # 2 ulp(u) (4e-6 at |u| = 20), and the float32 sum adds a few ulp of the partial sums. The
    # reference is float64, so any summation order is accepted at atol 1e-4 + rtol 1e-5 (a plain
    # sequential float32 sum reaches at most 7% of it), while the classic bugs are off by 1e-2 to
    # tens of nats on the targeted tests below.
    log_probs_atol = 1e-4
    log_probs_rtol = 1e-5

    def reference_impl(
        self,
        mean: torch.Tensor,
        log_std: torch.Tensor,
        noise: torch.Tensor,
        action_scale: torch.Tensor,
        action_bias: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        log_std_min: float,
        log_std_max: float,
        B: int,
        D: int,
    ):
        for t in (mean, log_std, noise, actions):
            assert t.shape == (B, D)
        assert action_scale.shape == action_bias.shape == (D,)
        assert log_probs.shape == (B,)
        for t in (mean, log_std, noise, action_scale, action_bias, actions, log_probs):
            assert t.dtype == torch.float32

        # float64 throughout, so the reference is the exact answer for the float32 inputs.
        eps = noise.double()
        ls = log_std.double().clamp(log_std_min, log_std_max)
        u = mean.double() + ls.exp() * eps  # the reparameterized pre-squash sample
        scale, bias = action_scale.double(), action_bias.double()
        actions.copy_(torch.tanh(u) * scale + bias)

        # log N(u; mean, std) = -((u - mean) / std)^2 / 2 - log std - log(2 pi) / 2, and
        # (u - mean) / std is exactly the noise: no need to (lossily) recompute it from u.
        log_normal = -0.5 * eps.square() - ls - 0.5 * math.log(2.0 * math.pi)
        # log(1 - tanh(u)^2) = 2 (log 2 - |u| - log(1 + exp(-2|u|))). Not computed as
        # log(1 - tanh(u)^2): even in float64, tanh(u) rounds to exactly 1 for |u| > ~19.
        abs_u = u.abs()
        log_dtanh = 2.0 * (math.log(2.0) - abs_u - torch.log1p(torch.exp(-2.0 * abs_u)))
        # The action is tanh(u) * scale + bias, so its log-density also loses log(scale) per dim.
        log_probs.copy_((log_normal - log_dtanh - torch.log(scale)).sum(dim=1))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "mean": ("float32*", "in"),
            "log_std": ("float32*", "in"),
            "noise": ("float32*", "in"),
            "action_scale": ("float32*", "in"),
            "action_bias": ("float32*", "in"),
            "actions": ("float32*", "out"),
            "log_probs": ("float32*", "out"),
            "log_std_min": ("float", "in"),
            "log_std_max": ("float", "in"),
            "B": ("int", "in"),
            "D": ("int", "in"),
        }

    def check(self, test, got, expected):
        error = compare("actions", got["actions"], expected["actions"], self.atol, self.rtol)
        return error or compare(
            "log_probs",
            got["log_probs"],
            expected["log_probs"],
            self.log_probs_atol,
            self.log_probs_rtol,
        )

    def _test(
        self,
        B,
        D,
        mean=None,
        log_std=None,
        noise=None,
        action_scale=None,
        action_bias=None,
        log_std_min=-20.0,
        log_std_max=2.0,
    ):
        def given(x, default):
            if x is None:
                return default
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        return {
            "mean": given(mean, Normal((B, D))),
            # A typical SAC actor head: mostly inside the clamp, with a few values above the max.
            "log_std": given(log_std, Normal((B, D), -1.0, 1.5)),
            "noise": given(noise, Normal((B, D))),
            "action_scale": given(action_scale, Uniform((D,), 0.5, 2.0)),
            "action_bias": given(action_bias, Uniform((D,), -1.0, 1.0)),
            "actions": Empty((B, D)),
            "log_probs": Empty((B,)),
            "log_std_min": log_std_min,
            "log_std_max": log_std_max,
            "B": B,
            "D": D,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            2,
            mean=[[0.0, 1.0], [-0.5, 12.0]],
            log_std=[[0.0, -1.0], [3.0, -7.0]],
            noise=[[0.5, -1.0], [1.0, 2.0]],
            action_scale=[1.0, 2.0],
            action_bias=[0.0, 0.5],
            log_std_min=-5.0,
            log_std_max=2.0,
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # The example, checked against a separate 50-digit mpmath evaluation of the definition:
        # actions [[0.4621171573, 1.619021314], [0.9999979238, 2.5]],
        # log_probs [-1.54029829675, 33.0014530929]. Row 1 has u = 12.0135, where float32
        # 1 - tanh(u)^2 is exactly 0.
        tests.append(self.generate_example_test())
        # One state, one action dimension (Pendulum: actions in [-2, 2]).
        tests.append(
            self._test(
                1,
                1,
                mean=[[0.3]],
                log_std=[[-0.5]],
                noise=[[1.2]],
                action_scale=[2.0],
                action_bias=[0.0],
                log_std_min=-5.0,
                log_std_max=2.0,
            )
        )
        # Raw log_std far outside [-5, 2] on both sides: catches a missing clamp, clamping std
        # instead of log_std, and CleanRL's tanh rescaling of log_std (a different convention).
        tests.append(
            self._test(64, 8, log_std=Normal((64, 8), 0.0, 8.0), log_std_min=-5.0, log_std_max=2.0)
        )
        # log_std_min = log_std_max: every raw log_std collapses to one fixed standard deviation.
        # With 0 outside the clamp range and D = 6 (padded to 8 in a power-of-two tile), it also
        # catches kernels that let padded columns (loaded as 0) into the row sum.
        tests.append(self._test(16, 6, log_std_min=-1.0, log_std_max=-1.0))
        # All zeros: u = 0, so actions = 0 and log_probs = -D log(2 pi) / 2 = -4.5946926660 (D = 5).
        tests.append(
            self._test(
                3,
                5,
                mean=Constant((3, 5)),
                log_std=Constant((3, 5)),
                noise=Constant((3, 5)),
                action_scale=Constant((5,), 1.0),
                action_bias=Constant((5,)),
            )
        )
        # Negative means and noise only: every u < 0. Catches sign slips in the stable identity,
        # such as 2 (log 2 - u - log(1 + exp(-2|u|))), which is only right for u >= 0.
        tests.append(
            self._test(
                32, 6, mean=Uniform((32, 6), -3.0, -0.1), noise=Uniform((32, 6), -3.0, -0.01)
            )
        )
        # Saturated actions, |u| from 0 to 20 with both signs: float32 1 - tanh(u)^2 is exactly 0
        # once |u| > ~9. Catches log(1 - tanh^2 + 1e-6) (SB3, CleanRL: caps the correction at
        # 13.8 nats instead of ~2|u| - 1.39), log(1 - tanh^2) = -inf, and clamping 1 - tanh^2.
        tests.append(
            self._test(
                128,
                8,
                mean=Uniform((128, 8), -20.0, 20.0),
                log_std=Uniform((128, 8), -12.0, -3.0),
            )
        )
        # |u| up to 9, where float32 1 - tanh(u)^2 is still positive but loses digits to
        # cancellation: a naive formula is off by 3e-4 nats at |u| = 5 and by tenths of a nat
        # near |u| = 9 (catches patching only the case where 1 - tanh^2 rounds to 0).
        tests.append(
            self._test(
                128,
                8,
                mean=Uniform((128, 8), -9.0, 9.0),
                log_std=Uniform((128, 8), -12.0, -3.0),
            )
        )
        # |u| up to 79, the most the constraints allow (|mean| <= 20, std <= e^2, |noise| <= 8):
        # about a quarter of the entries have |u| > 44.4, where exp(2|u|) overflows float32.
        # Catches the identity without the absolute value, log1p(exp(-2u)) (+inf log_probs once
        # u < -44), and tanh written as (exp(2u) - 1) / (exp(2u) + 1) (NaN actions once u > 44).
        tests.append(
            self._test(
                64,
                5,
                mean=Uniform((64, 5), -20.0, 20.0),
                log_std=Constant((64, 5), 2.0),
                noise=Uniform((64, 5), -8.0, 8.0),
            )
        )
        # std = exp(-20) ~ 2e-9 (the original SAC's LOG_STD_MIN) with means of order 1: in float32
        # u == mean, so evaluating the Gaussian at u as ((u - mean) / std)^2, as
        # torch.distributions.Normal.log_prob does, loses the -noise^2 / 2 term entirely.
        tests.append(
            self._test(64, 8, mean=Uniform((64, 8), -3.0, 3.0), log_std=Constant((64, 8), -25.0))
        )
        # Action bounds far from [-1, 1]: catches a missing -log(action_scale), applying it once
        # instead of per dimension, computing log(1 - a^2) from the scaled action, and applying
        # the bias before the scale.
        tests.append(
            self._test(
                64,
                7,
                action_scale=Uniform((7,), 0.05, 10.0),
                action_bias=Uniform((7,), -10.0, 10.0),
            )
        )
        # Non-power-of-two shapes: tails in both dimensions (Humanoid has D = 17, Hopper D = 3).
        tests.append(self._test(1000, 17))
        tests.append(self._test(333, 3))
        # The largest action dimension, with few rows.
        tests.append(self._test(37, 256))
        # One action dimension, many rows.
        tests.append(self._test(5000, 1))
        # A realistic SAC minibatch (HalfCheetah: D = 6) and a large-batch update.
        tests.append(self._test(256, 6))
        tests.append(self._test(4096, 64, log_std_min=-5.0, log_std_max=2.0))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(262144, 64)
