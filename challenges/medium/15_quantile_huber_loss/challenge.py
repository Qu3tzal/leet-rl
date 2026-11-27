from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Empty, Normal, Uniform


class Challenge(ChallengeBase):
    name = "Quantile Huber Loss"
    tags = ["Distributional", "DQN"]
    # The loss is a sum of B * N * M non-negative terms (82 million in the performance test), which
    # the reference adds in float64. Measured float32 errors on that test: tree reductions ~1e-7,
    # one serial chain per row (40,000 terms) a systematic ~5e-6, float32 atomics of per-quantile
    # sums into one total a random ~1e-5 (so a tighter rtol would fail them only sometimes). One
    # float32 atomic per pair is off by ~1e-3 and is rejected, as is every targeted bug below (a
    # sign, a factor N, M or kappa, a dropped pair or row). atol only matters for the zero loss.
    atol = 1e-6
    rtol = 1e-4

    def reference_impl(
        self,
        pred: torch.Tensor,
        taus: torch.Tensor,
        target: torch.Tensor,
        loss: torch.Tensor,
        kappa: float,
        B: int,
        N: int,
        M: int,
    ):
        assert pred.shape == (B, N) and taus.shape == (B, N)
        assert target.shape == (B, M)
        assert loss.shape == (1,)
        assert pred.dtype == taus.dtype == target.dtype == loss.dtype == torch.float32

        # Every (predicted quantile i, target sample j) pair of every row, as [B, N, M] tensors:
        # u[b, i, j] = target[b, j] - pred[b, i].
        u = target[:, None, :] - pred[:, :, None]
        abs_u = u.abs()
        huber = torch.where(abs_u <= kappa, 0.5 * u * u, kappa * (abs_u - 0.5 * kappa))
        # tau_i for targets at or above the prediction, 1 - tau_i for targets below it.
        weight = (taus[:, :, None] - (u < 0).float()).abs()
        rho = weight * huber / kappa
        # Each term is a few float32 roundings away from exact and none is negative, so only the
        # long sum needs float64: mean over targets j, sum over quantiles i, mean over the batch.
        loss[0] = rho.double().mean(dim=2).sum(dim=1).mean()

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "pred": ("float32*", "in"),
            "taus": ("float32*", "in"),
            "target": ("float32*", "in"),
            "loss": ("float32*", "out"),
            "kappa": ("float", "in"),
            "B": ("int", "in"),
            "N": ("int", "in"),
            "M": ("int", "in"),
        }

    def _given(self, x):
        return torch.tensor(x, device=self.device, dtype=torch.float32)

    def _midpoints(self, B, N):
        """QR-DQN's fixed quantile fractions (2i + 1) / (2N), the same for every row."""
        taus = (2 * torch.arange(N, device=self.device, dtype=torch.float32) + 1) / (2 * N)
        return taus.expand(B, N).contiguous()

    def _test(self, B, N, M, kappa=1.0, pred=None, taus=None, target=None):
        def pick(x, default):
            if x is None:
                return default
            return self._given(x) if isinstance(x, list) else x

        return {
            "pred": pick(pred, Normal((B, N))),
            # IQN samples its quantile fractions uniformly in [0, 1).
            "taus": pick(taus, Uniform((B, N))),
            "target": pick(target, Normal((B, M))),
            "loss": Empty((1,)),
            "kappa": kappa,
            "B": B,
            "N": N,
            "M": M,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            2,
            4,
            kappa=1.0,
            pred=[[0.0, 1.0], [-1.0, 2.0]],
            taus=[[0.25, 0.75], [0.5, 0.125]],
            target=[[-1.0, 0.0, 0.5, 3.0], [1.0, 1.0, -2.0, 0.5]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example: loss = 1.21875 (rows 0.671875 and 1.765625).
        tests.append(self.generate_example_test())
        # The same inputs with kappa = 2: loss = 0.8427734375 (independent float64 NumPy loop).
        # Catches a missing 1 / kappa and kappa * |u| - 0.5 * kappa for kappa * (|u| - 0.5 * kappa).
        example = self.generate_example_test()
        tests.append({**example, "kappa": 2.0, "loss": Empty((1,))})
        # One pair with u = target - pred = +1.5 > kappa: rho = 0.3 * (1.5 - 0.5) = 0.3...
        tests.append(self._test(1, 1, 1, pred=[[0.5]], taus=[[0.3]], target=[[2.0]]))
        # ...and with u = -1.5: rho = (1 - 0.3) * 1 = 0.7. Catches u = pred - target, which swaps
        # tau and 1 - tau.
        tests.append(self._test(1, 1, 1, pred=[[2.0]], taus=[[0.3]], target=[[0.5]]))
        # u exactly 0 and exactly +-kappa (multiples of 0.5 with kappa = 0.5), where the two Huber
        # branches meet and the asymmetric weight switches: loss = 0.45 (float64 NumPy loop).
        tests.append(
            self._test(
                1,
                3,
                5,
                kappa=0.5,
                pred=[[-0.5, 0.0, 0.5]],
                taus=[[0.25, 0.5, 0.875]],
                target=[[-1.0, -0.5, 0.0, 0.5, 1.0]],
            )
        )
        # Target samples identical to the predictions (N = M): the diagonal pairs have u = 0.
        same = torch.randn((4, 16), generator=torch.Generator().manual_seed(15)).to(self.device)
        tests.append(self._test(4, 16, 16, pred=same, target=same.clone()))
        # All zeros: the loss is exactly 0.
        zeros = [[0.0] * 8] * 4
        tests.append(self._test(4, 8, 8, pred=zeros, target=zeros))
        # N != M in both directions: catches a mean over i (or a sum over j) instead of the sum over
        # i and the mean over j, and taus broadcast along the target axis.
        tests.append(self._test(16, 32, 8))
        tests.append(self._test(16, 8, 32))
        # N = M with sampled taus (IQN): here taus broadcast along j instead of i has the right
        # shape and runs silently; only the values are wrong.
        tests.append(self._test(32, 64, 64))
        # kappa at the ends of its range: almost every pair on the linear branch, then all on the
        # quadratic one.
        tests.append(self._test(8, 24, 40, kappa=0.01))
        tests.append(self._test(8, 24, 40, kappa=100.0))
        # taus exactly 0 or 1: only the targets below (tau = 0) or at or above (tau = 1) count.
        tests.append(self._test(8, 40, 24, taus=Bernoulli((8, 40), 0.5, dtype="float32")))
        # Targets far below the predictions: every u is a large negative number. Catches testing
        # u <= kappa instead of |u| <= kappa for the quadratic branch.
        tests.append(
            self._test(
                4, 16, 16, pred=Normal((4, 16), 50.0, 5.0), target=Normal((4, 16), -50.0, 5.0)
            )
        )
        # Values at the magnitude limit with a spread of a few units. u = T - theta is exact in
        # float32 here (the operands are within a factor of 2 of each other), so per-pair float32
        # math is as accurate as anywhere. Catches the unstable expansion of sum_j (T_j - theta)^2
        # into prefix sums of T and T^2 over sorted targets (off by ~1e-3 in float32: its T^2 terms
        # cancel six digits), and half-precision inputs, which round every value by up to 0.25.
        tests.append(
            self._test(
                16,
                32,
                48,
                pred=Uniform((16, 32), 996.0, 1000.0),
                target=Uniform((16, 48), 995.0, 1000.0),
            )
        )
        # Non-power-of-two sizes and the largest rows: tails of every block.
        tests.append(self._test(7, 33, 17, kappa=0.5))
        tests.append(self._test(3, 256, 255, kappa=2.0))
        tests.append(self._test(5, 1, 256))
        tests.append(self._test(5, 256, 1))
        # The largest batch: catches a final reduction (or a buffer of row sums) sized for the
        # performance test's 2,048 rows instead of the constraints' 4,096.
        tests.append(self._test(4096, 3, 5))
        # A realistic QR-DQN batch (N = 200 fixed midpoints) and a large batch of C51-sized rows.
        # Over 10^6 pairs, one float32 atomicAdd per pair into a single total drifts by ~1e-3.
        tests.append(self._test(32, 200, 200, taus=self._midpoints(32, 200)))
        tests.append(self._test(1000, 51, 51, kappa=1.0))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        B, N = 2048, 200
        return self._test(B, N, N, kappa=1.0, taus=self._midpoints(B, N))
