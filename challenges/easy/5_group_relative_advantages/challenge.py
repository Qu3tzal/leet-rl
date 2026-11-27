import math
from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Constant, Empty, Normal, TensorSpec


class Scores(TensorSpec):
    """Reward-model scores: each prompt has its own offset and scale. r[p, j] = offset[p] +
    scale[p] * z[p, j], where z is Gaussian noise standardized within each group (mean 0, sample
    std 1), so the group's std is exactly scale[p] and |mean| / std = |offset| / scale is under
    control. |offset[p]| is uniform in [offset_low, offset_high], with a random sign unless `sign`
    is given, and log2(scale[p]) is uniform in [log2(scale_low), log2(scale_high)]."""

    def __init__(self, shape, offset_low, offset_high, scale_low=1.0, scale_high=1.0, sign=None):
        super().__init__(shape)
        self.offset = (offset_low, offset_high)
        self.log_scale = (math.log2(scale_low), math.log2(scale_high))
        self.sign = sign

    def materialize(self, device):
        P, G = self.shape
        if self.sign is None:
            sign = torch.randint(0, 2, (P, 1), device=device) * 2.0 - 1.0
        else:
            sign = torch.full((P, 1), float(self.sign), device=device)
        offset = sign * torch.empty(P, 1, device=device).uniform_(*self.offset)
        scale = torch.exp2(torch.empty(P, 1, device=device).uniform_(*self.log_scale))
        z = torch.randn(P, G, device=device, dtype=torch.float64)
        z = (z - z.mean(dim=1, keepdim=True)) / z.std(dim=1, keepdim=True)
        return (offset + scale * z).float()


class WithConstantGroups(TensorSpec):
    """`base` rewards in which every other group (rows 0, 2, 4, ...) is overwritten by a constant,
    cycling through `values`. As the constraints require, every value has at most
    24 - ceil(log2 G) significant bits, so every partial sum of the group is exact in float32 and a
    correct solution computes a deviation of exactly 0 there. (For a general float32 constant,
    such as 0.1, G * c rounds and no float32 sum recovers c exactly.)"""

    def __init__(self, base, values):
        super().__init__(base.shape)
        self.base, self.values = base, values

    def materialize(self, device):
        r = self.base.materialize(device)
        rows = torch.arange(0, r.shape[0], 2, device=device)
        values = torch.tensor(self.values, device=device, dtype=torch.float32)
        r[rows] = values[torch.arange(len(rows), device=device) % len(values)][:, None]
        return r


class Challenge(ChallengeBase):
    name = "Group-Relative Advantages"
    tags = ["LLM RL", "REINFORCE"]
    # The reference works in float64. A float32 group mean errs by about u * |mean| * sqrt(G)
    # (u = 6e-8) with a sequential sum, less with a tree; RLOO keeps that error and GRPO divides
    # it by std + eps. The constraints bound |mean| sqrt(G) and |mean| sqrt(G) / (std + eps) by
    # 500, and the large-offset test reaches 400. On the GPU, over every test and 6 seeds,
    # two-pass solutions (one thread per group with sequential sums, tree and warp sums),
    # sequential Welford and a shifted one-pass variance reach at most 0.23 of this tolerance;
    # near the constraint bounds, sequential sums reach about 0.3. The one-pass variance
    # E[r^2] - E[r]^2 misses it by 6x or more, and the other classic mistakes (population std,
    # sqrt(var + eps), batch std, RLOO divisor) by 100x or more somewhere in the tests.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        rewards: torch.Tensor,
        grpo_advantages: torch.Tensor,
        rloo_advantages: torch.Tensor,
        eps: float,
        P: int,
        G: int,
    ):
        assert G >= 2
        for t in (rewards, grpo_advantages, rloo_advantages):
            assert t.shape == (P, G)
            assert t.dtype == torch.float32

        r = rewards.double()
        mean = r.mean(dim=1, keepdim=True)
        # Unbiased sample standard deviation (Bessel's correction: divide by G - 1), as torch.std.
        std = r.std(dim=1, correction=1, keepdim=True)
        grpo_advantages.copy_((r - mean) / (std + eps))
        # Leave-one-out baseline: the mean reward of the other G - 1 completions of the prompt.
        baseline = (r.sum(dim=1, keepdim=True) - r) / (G - 1)
        rloo_advantages.copy_(r - baseline)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "grpo_advantages": ("float32*", "out"),
            "rloo_advantages": ("float32*", "out"),
            "eps": ("float", "in"),
            "P": ("int", "in"),
            "G": ("int", "in"),
        }

    def _test(self, P, G, rewards, eps=1e-4):
        if isinstance(rewards, list):
            rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        return {
            "rewards": rewards,
            "grpo_advantages": Empty((P, G)),
            "rloo_advantages": Empty((P, G)),
            "eps": eps,
            "P": P,
            "G": G,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(3, 4, [[0.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [1.5, 0.0, 3.0, -0.5]])

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked by hand and in a separate float64 script: grpo [[-0.4999000, 1.4997001,
        # -0.4999000, -0.4999000], [0, 0, 0, 0], [0.3162078, -0.6324155, 1.2648311, -0.9486233]],
        # rloo [[-1/3, 1, -1/3, -1/3], [0, 0, 0, 0], [2/3, -4/3, 8/3, -2]].
        tests.append(self.generate_example_test())
        # One prompt, the smallest group: std = |3 - (-1)| / sqrt(2), so grpo = +-2 / (2 sqrt(2) +
        # 1e-6) = +-0.70710653 and rloo = [4, -4] (each reward minus the other one).
        tests.append(self._test(1, 2, [[3.0, -1.0]], eps=1e-6))
        # G = 2 always gives grpo = +-1/sqrt(2) (or 0 on a tie): the population std (dividing by
        # G instead of G - 1) gives +-1, and a leave-one-out sum divided by G instead of G - 1
        # halves the baseline.
        tests.append(self._test(1000, 2, Bernoulli((1000, 2), 0.5, dtype="float32")))
        # Binary verifiable rewards (pass/fail), the typical GRPO setting; about 16 of these
        # groups are all-pass or all-fail.
        tests.append(self._test(2048, 8, Bernoulli((2048, 8), 0.5, dtype="float32")))
        # Hard prompts: a 10% success rate leaves ~19% of the groups all-fail (advantage 0) and
        # makes a lone success stand out (grpo = 15 / 4 = 3.75).
        tests.append(self._test(1000, 16, Bernoulli((1000, 16), 0.1, dtype="float32")))
        # Constant groups (every other row) between binary ones, with a non-power-of-two G:
        # std = 0 must give exactly 0, not 0 / 0 = NaN (eps omitted) or noise / eps (deviations
        # that are not exactly 0: r - sum * (1 / G) contracted into an FMA gives -0.04, and so
        # does a mean computed with an approximate division, which the compiler fuses the same
        # way).
        base = Bernoulli((300, 7), 0.5, dtype="float32")
        tests.append(self._test(300, 7, WithConstantGroups(base, [0.0, 1.0]), eps=1e-6))
        # Constant groups of other values, negative ones included, between real-valued groups.
        # Each has at most 20 significant bits, so every partial sum of 16 copies is exact in
        # float32, but its product with 1 / eps = 10,000 is not: this catches computing
        # r * inv - mean * inv in one FMA, whose leftover rounding error is about 0.007 here.
        values = [51.26898193359375, -13.3740234375, 0.7071075439453125, -2.5, 1.0, 0.0]
        tests.append(self._test(200, 16, WithConstantGroups(Normal((200, 16)), values)))
        # All zeros, with G = 33: a group just longer than a warp.
        tests.append(self._test(100, 33, Constant((100, 33), 0.0)))
        # Non-power-of-two G and P: tails in both dimensions.
        tests.append(self._test(777, 5, Normal((777, 5)), eps=1e-6))
        # Negative rewards only (penalties from -0.4 down to -7), G = 6.
        tests.append(self._test(333, 6, Scores((333, 6), 2.5, 5.0, 0.25, 1.0, sign=-1)))
        # Large groups: G = 999 (odd, far longer than a warp) and the maximum G = 1,024 with very
        # rare successes (about 2 per group; a lone success gets grpo = 1023 / 32 ~ 32).
        tests.append(self._test(40, 999, Normal((40, 999)), eps=1e-6))
        tests.append(self._test(64, 1024, Bernoulli((64, 1024), 0.002, dtype="float32")))
        # Small spread with eps of the same size: catches sqrt(var + eps) (16x too large here) or
        # var + eps (2x too small) in place of std + eps.
        tests.append(self._test(512, 16, Normal((512, 16), std=1e-3), eps=1e-3))
        # eps at its upper end, with G = 4 (a whole group per 16-byte load).
        tests.append(self._test(500, 4, Bernoulli((500, 4), 0.5, dtype="float32"), eps=1.0))
        # Reward-model scores, each prompt with its own offset (+-5) and scale (0.5 to 4): catches
        # normalizing by the std of the whole batch instead of each group, and reading the batch
        # as [G, P] (completion-major, as some RLOO implementations store it) instead of [P, G].
        tests.append(self._test(600, 100, Scores((600, 100), 0.0, 5.0, 0.5, 4.0)))
        # A large common offset (|mean| from 60 to 100 times the std, so |mean| sqrt(G) / std
        # reaches 400 of the 500 the constraints allow): the
        # one-pass variance E[r^2] - E[r]^2 cancels catastrophically in float32; two passes over
        # the values in registers (or Welford's update) stay accurate.
        tests.append(self._test(512, 16, Scores((512, 16), 60.0, 100.0)))
        # A realistic DeepSeekMath-sized batch: 1,024 prompts x 64 completions, binary rewards.
        tests.append(self._test(1024, 64, Bernoulli((1024, 64), 0.4, dtype="float32")))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        P, G = 1048576, 16
        return self._test(P, G, Bernoulli((P, G), 0.5, dtype="float32"))
