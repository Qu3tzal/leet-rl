from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Normal, TensorSpec, Uniform


class DistinctReturns(TensorSpec):
    """Predicted returns [P, S] that are all distinct within a planner, so the elite set is unique
    and cannot depend on rounding. Planner p's returns are

        offset + p * planner_shift + spacing * (rank + jitter)

    where rank is a random permutation of 0..S-1 and jitter is uniform in [-0.4, 0.4], so any two
    returns of a planner are at least 0.2 * spacing apart. Built when the runner materializes the
    test, i.e. after it has seeded the RNG, like the built-in specs."""

    def __init__(self, shape, offset=None, spacing=0.1, planner_shift=0.0):
        super().__init__(shape)
        S = self.shape[1]
        # Centered on 0 by default, so that both signs appear.
        self.offset = -0.5 * spacing * S if offset is None else offset
        self.spacing, self.planner_shift = spacing, planner_shift

    def materialize(self, device):
        P, S = self.shape
        rank = torch.rand(P, S, device=device).argsort(dim=1, stable=True).float()
        jitter = torch.empty(P, S, device=device).uniform_(-0.4, 0.4)
        shift = self.planner_shift * torch.arange(P, device=device, dtype=torch.float32)[:, None]
        return self.offset + shift + self.spacing * (rank + jitter)


class AdjacentFloatReturns(TensorSpec):
    """Predicted returns [P, S] where planner p's returns are the S consecutive float32 values
    starting at bases[p] (one ulp apart), in a random order. They are still distinct, so the
    elite set is exact for any correct comparison, but neighbors differ only in their lowest
    mantissa bits. Consecutive bit patterns are consecutive floats, upward from a positive base
    and downward from a negative one."""

    def __init__(self, shape, bases):
        super().__init__(shape)
        assert len(bases) == self.shape[0]
        self.bases = bases

    def materialize(self, device):
        P, S = self.shape
        rank = torch.rand(P, S, device=device).argsort(dim=1, stable=True).int()
        bits = torch.tensor(self.bases, device=device, dtype=torch.float32).view(torch.int32)
        return (bits[:, None] + rank).view(torch.float32)


class ClippedNormal(TensorSpec):
    """Gaussian action samples clipped to the action bounds [-1, 1], as planners do before they
    evaluate them (many samples are then exactly -1 or 1)."""

    def __init__(self, shape, std=0.6):
        super().__init__(shape)
        self.std = std

    def materialize(self, device):
        return torch.empty(self.shape, device=device).normal_(0.0, self.std).clamp_(-1.0, 1.0)


class Challenge(ChallengeBase):
    name = "Cross-Entropy Method Update"
    tags = ["Model-Based"]
    # The reference works in float64. The outputs are means and standard deviations of at most
    # 4,096 elites of magnitude <= ~5, then one blend: a float32 solution that measures deviations
    # from the elite mean (two passes, or a shifted/Welford pass) stays within ~1e-6. The one-pass
    # E[x^2] - E[x]^2 formula is NOT careful: it fails the nearly converged test on purpose.
    atol = 1e-5
    rtol = 1e-5

    def reference_impl(
        self,
        samples: torch.Tensor,
        returns: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        k: int,
        momentum: float,
        P: int,
        S: int,
        H: int,
        D: int,
    ):
        assert samples.shape == (P, S, H, D)
        assert returns.shape == (P, S)
        assert mean.shape == std.shape == (P, H, D)
        assert samples.dtype == returns.dtype == mean.dtype == std.dtype == torch.float32
        assert 1 <= k <= S

        x = samples.double()
        # Rank every planner's candidates by predicted return, best first, and keep the first k.
        # Returns are distinct within a planner, so the elite set is unique.
        order = torch.argsort(returns, dim=1, descending=True)
        elite_idx = order[:, :k]
        planners = torch.arange(P, device=samples.device)[:, None]
        elites = x[planners, elite_idx]  # [P, k, H, D]
        elite_mean = elites.mean(dim=1)
        # Population standard deviation (divide by k), measured around the elite mean.
        elite_std = (elites - elite_mean[:, None]).square().mean(dim=1).sqrt()
        # Both updates use the old mean and std; the standard deviation (not the variance) is
        # smoothed.
        new_mean = momentum * mean.double() + (1.0 - momentum) * elite_mean
        new_std = momentum * std.double() + (1.0 - momentum) * elite_std
        mean.copy_(new_mean)
        std.copy_(new_std)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "samples": ("float32*", "in"),
            "returns": ("float32*", "in"),
            "mean": ("float32*", "inout"),
            "std": ("float32*", "inout"),
            "k": ("int", "in"),
            "momentum": ("float", "in"),
            "P": ("int", "in"),
            "S": ("int", "in"),
            "H": ("int", "in"),
            "D": ("int", "in"),
        }

    def _test(self, P, S, H, D, k, momentum=0.1, samples=None, returns=None, mean=None, std=None):
        def given(x, default):
            if x is None:
                return default
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        return {
            "samples": given(samples, Normal((P, S, H, D))),
            "returns": given(returns, DistinctReturns((P, S))),
            "mean": given(mean, Normal((P, H, D), 0.0, 0.5)),
            "std": given(std, Uniform((P, H, D), 0.2, 1.0)),
            "k": k,
            "momentum": momentum,
            "P": P,
            "S": S,
            "H": H,
            "D": D,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        # P = 2 planners, S = 4 candidates, H = 2 steps, D = 1.
        return self._test(
            2,
            4,
            2,
            1,
            k=2,
            momentum=0.25,
            samples=[
                [[[0.5], [-1.0]], [[1.0], [0.0]], [[-0.5], [0.5]], [[1.5], [1.0]]],
                [[[0.0], [2.0]], [[1.0], [1.0]], [[-1.0], [0.0]], [[2.0], [-1.0]]],
            ],
            returns=[[1.0, 3.0, -2.0, 2.0], [-4.0, -1.0, -0.5, -3.0]],
            mean=[[[0.0], [0.0]], [[0.5], [0.5]]],
            std=[[[1.0], [1.0]], [[0.5], [1.0]]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example (and in a separate float64 NumPy script): elites are candidates
        # {1, 3} and {2, 1}; mean -> [[0.9375, 0.375], [0.125, 0.5]],
        # std -> [[0.4375, 0.625], [0.875, 0.625]] (D = 1 dropped).
        tests.append(self.generate_example_test())
        # A single candidate is its own elite set, with zero spread:
        # mean -> 0.5 * 0.25 + 0.5 * 0.75 = 0.5, std -> 0.5 * 0.5 + 0.5 * 0 = 0.25.
        tests.append(
            self._test(
                1,
                1,
                1,
                1,
                k=1,
                momentum=0.5,
                samples=[[[[0.75]]]],
                returns=[[-3.0]],
                mean=[[[0.25]]],
                std=[[[0.5]]],
            )
        )
        # k = 1: the best sequence alone, so the elite std is exactly 0. Catches the sample
        # standard deviation (dividing by k - 1 = 0 gives NaN).
        tests.append(self._test(3, 50, 4, 3, k=1))
        # k = S: every candidate is an elite, selection cannot matter. Catches dividing by k - 1
        # (0.17% too large here).
        tests.append(self._test(4, 300, 5, 2, k=300))
        # momentum = 0 replaces the distribution by the elite statistics (PlaNet's update).
        tests.append(self._test(8, 64, 8, 4, k=8, momentum=0.0))
        # momentum = 1 must leave mean and std untouched. Together with the tests at 0.1 and 0.25
        # this catches the momentum weighting the wrong side.
        tests.append(self._test(8, 64, 8, 4, k=8, momentum=1.0))
        # One planner with the largest population, k not a power of two.
        tests.append(self._test(1, 4096, 4, 6, k=410))
        # All returns negative (a planner that maximizes -cost). Catches radix keys that compare
        # raw float bits: for negative floats a larger bit pattern is a smaller number. S = 200
        # also leaves a padded tail, which must never rank above a real candidate.
        tests.append(
            self._test(16, 200, 6, 2, k=20, returns=DistinctReturns((16, 200), offset=-50.0))
        )
        # Mixed signs with the k-th best return negative (about 20 positive returns, k = 70):
        # the selection threshold falls among the negative keys.
        tests.append(self._test(8, 100, 3, 4, k=70, returns=DistinctReturns((8, 100), offset=-8.0)))
        # Returns one ulp apart, two planners positive and two negative: the k-th and (k + 1)-th
        # best keys differ only in their lowest bits. Catches a radix select that stops one digit
        # early (`shift > 0` instead of `shift >= 0`, or 31 bitwise steps instead of 32), which
        # the other tests (returns at least 0.02 apart) never notice, and ranking on returns
        # rounded to a lower precision.
        tests.append(
            self._test(
                4,
                300,
                3,
                5,
                k=37,
                returns=AdjacentFloatReturns((4, 300), [1.0, -1.0, 1000.0, -0.75]),
            )
        )
        # Planner p's returns are all near 100 * p. Catches a top-k over all P * S returns (every
        # elite would come from the last planner) instead of one per planner.
        tests.append(
            self._test(
                6, 40, 2, 3, k=5, returns=DistinctReturns((6, 40), offset=0.0, planner_shift=100.0)
            )
        )
        # Odd shapes: S = 37 and H * D = 15 leave tails in every block.
        tests.append(self._test(3, 37, 5, 3, k=11))
        # k = S - 1: only the worst candidate is dropped. Catches keeping k + 1 or k - 1 elites,
        # and padding lanes counted as candidates (S = 33 is one past a power of two).
        tests.append(self._test(5, 33, 3, 3, k=32))
        # A nearly converged distribution, as in late CEM iterations: samples spread by 1e-3
        # around 1.75. The one-pass E[x^2] - E[x]^2 in float32 loses every significant digit (or
        # goes negative) here; deviations from the elite mean must be squared instead.
        P, S, H, D = 32, 256, 12, 6
        tests.append(
            self._test(
                P,
                S,
                H,
                D,
                k=32,
                samples=Normal((P, S, H, D), 1.75, 1e-3),
                mean=Constant((P, H, D), 1.75),
                std=Constant((P, H, D), 1e-3),
            )
        )
        # All-zero samples, mean and std (the returns still rank the candidates).
        P, S, H, D = 4, 16, 2, 2
        tests.append(
            self._test(
                P,
                S,
                H,
                D,
                k=4,
                samples=Constant((P, S, H, D), 0.0),
                mean=Constant((P, H, D), 0.0),
                std=Constant((P, H, D), 0.0),
            )
        )
        # Negative samples and huge negative returns (around -100,000).
        P, S, H, D = 8, 128, 4, 4
        tests.append(
            self._test(
                P,
                S,
                H,
                D,
                k=16,
                samples=Normal((P, S, H, D), -2.0, 0.5),
                returns=DistinctReturns((P, S), offset=-1e5, spacing=10.0),
            )
        )
        # Long, wide sequences: H * D = 2,048 values per candidate, more than one block of columns.
        tests.append(self._test(2, 128, 64, 32, k=13, momentum=0.5))
        # A PETS-sized planning step (population 500, 50 elites, horizon 30) for 32 environments
        # in parallel, with samples clipped to the action bounds.
        P, S, H, D = 32, 500, 30, 6
        tests.append(self._test(P, S, H, D, k=50, samples=ClippedNormal((P, S, H, D))))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(256, 1024, 16, 8, k=64, momentum=0.1)
