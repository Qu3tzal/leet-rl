import math
from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, TensorSpec, Uniform

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


class Grid(TensorSpec):
    """Floats uniform in [low, high], rounded to multiples of `step` (a power of two).

    The weights are exponentials of A / beta, so their relative error equals the absolute error
    of A / beta: float32 rounding of a 5,000-sized advantage alone would cost 2e-4. On a grid,
    sums of a power-of-two number of values, their differences and their quotients by a
    power-of-two beta are exact in float32, so the tests with huge or sharply scaled advantages
    do not depend on rounding."""

    def __init__(self, shape, low, high, step=0.125):
        super().__init__(shape)
        self.low, self.high, self.step = low, high, step

    def materialize(self, device):
        x = torch.empty(self.shape, device=device).uniform_(self.low, self.high)
        return torch.round(x / self.step) * self.step


class Spike(TensorSpec):
    """Standard normal floats, except that the last element is `value`."""

    def __init__(self, shape, value):
        super().__init__(shape)
        self.value = value

    def materialize(self, device):
        x = torch.randn(self.shape, device=device)
        x[-1] = self.value
        return x


class Challenge(ChallengeBase):
    name = "Advantage-Weighted Regression"
    tags = ["AWR", "AWAC", "Offline RL"]
    # The weights are exponentials: their relative error is the absolute error of A / beta (about
    # 1e-6 on the random tests, exact on the Grid tests) plus a few ulps of exp, and in mode 1
    # the error of a float32 sum over up to 1M terms (~1e-6). The loss is a mean of those weights
    # times sums of D terms. 1e-4 relative leaves a wide margin for fast exp intrinsics and any
    # reduction order, yet is far below every wrong convention (a missing B, log(2 pi) or clip).
    atol = 1e-5
    rtol = 1e-4

    def reference_impl(
        self,
        mean: torch.Tensor,
        log_std: torch.Tensor,
        actions: torch.Tensor,
        returns: torch.Tensor,
        values: torch.Tensor,
        q_data: torch.Tensor,
        q_pi: torch.Tensor,
        weights: torch.Tensor,
        loss: torch.Tensor,
        beta: float,
        max_weight: float,
        mode: int,
        B: int,
        D: int,
        M: int,
    ):
        for t in (mean, log_std, actions):
            assert t.shape == (B, D)
        for t in (returns, values, q_data, weights):
            assert t.shape == (B,)
        assert q_pi.shape == (B, M) and loss.shape == (1,)
        for t in (mean, log_std, actions, returns, values, q_data, q_pi, weights, loss):
            assert t.dtype == torch.float32
        assert mode in (0, 1) and beta > 0

        log_prob = self._log_prob(mean, log_std, actions)
        if mode == 0:
            # AWR: Monte Carlo / TD(lambda) advantage, exponentiated and clipped at max_weight.
            adv = returns.double() - values.double()
            w = torch.exp(adv / beta).clamp(max=max_weight)
        else:
            # AWAC: Q at the dataset action minus V(s) estimated from M policy samples, then
            # normalized over the batch as in rlkit: B * softmax(A / beta) (mean weight 1).
            adv = q_data.double() - q_pi.double().mean(dim=1)
            w = B * torch.softmax(adv / beta, dim=0)
        weights.copy_(w)
        loss.copy_(-(w * log_prob).mean().reshape(1))

    @staticmethod
    def _log_prob(mean, log_std, actions):
        """log N(actions; mean, diag(exp(log_std))^2) per row, in float64."""
        mu, ls = mean.double(), log_std.double()
        z = (actions.double() - mu) * torch.exp(-ls)
        return (-0.5 * z * z - ls - HALF_LOG_2PI).sum(dim=1)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "mean": ("float32*", "in"),
            "log_std": ("float32*", "in"),
            "actions": ("float32*", "in"),
            "returns": ("float32*", "in"),
            "values": ("float32*", "in"),
            "q_data": ("float32*", "in"),
            "q_pi": ("float32*", "in"),
            "weights": ("float32*", "out"),
            "loss": ("float32*", "out"),
            "beta": ("float", "in"),
            "max_weight": ("float", "in"),
            "mode": ("int", "in"),
            "B": ("int", "in"),
            "D": ("int", "in"),
            "M": ("int", "in"),
        }

    def _test(self, B, D, M, mode, beta=1.0, max_weight=20.0, **given):
        def tensor(name, default):
            x = given.get(name)
            if x is None:
                return default
            if isinstance(x, (TensorSpec, torch.Tensor)):
                return x
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        return {
            "mean": tensor("mean", Normal((B, D), 0.0, 0.5)),
            "log_std": tensor("log_std", Uniform((B, D), -1.5, 0.5)),
            "actions": tensor("actions", Uniform((B, D), -1.0, 1.0)),
            "returns": tensor("returns", Normal((B,))),
            "values": tensor("values", Normal((B,))),
            "q_data": tensor("q_data", Normal((B,))),
            "q_pi": tensor("q_pi", Normal((B, M))),
            "weights": Empty((B,)),
            "loss": Empty((1,)),
            "beta": beta,
            "max_weight": max_weight,
            "mode": mode,
            "B": B,
            "D": D,
            "M": M,
        }

    def _example(self, mode):
        return self._test(
            4,
            2,
            2,
            mode,
            beta=0.5,
            max_weight=20.0,
            mean=[[0.0, 0.0], [0.5, -0.5], [1.0, 2.0], [0.0, 1.0]],
            log_std=[[0.0, 0.0], [0.0, -1.0], [0.5, 0.5], [-0.5, 0.0]],
            actions=[[0.0, 0.0], [1.5, -0.5], [1.0, 1.0], [1.0, 1.0]],
            returns=[1.0, 2.0, 0.0, 3.0],
            values=[1.0, 1.0, 1.0, 1.0],
            q_data=[1.0, 0.5, 2.0, 0.0],
            q_pi=[[0.0, 2.0], [0.5, 0.5], [3.0, 1.0], [-1.0, 0.0]],
        )

    def generate_example_test(self) -> Dict[str, Any]:
        return self._example(0)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, checked again in a separate float64 NumPy script: log-likelihoods
        # [-1.837877, -1.337877, -3.021817, -2.697018]. Mode 0: A = [0, 1, -1, 2], weights
        # [1, 7.389056, 0.135335, 20 (clipped from 54.6)], loss 16.518211.
        tests.append(self.generate_example_test())
        # The same data in mode 1: A = [0, 0, 0, 0.5], weights 4 * [1, 1, 1, e] / (3 + e) =
        # [0.699511, 0.699511, 0.699511, 1.901468], loss 2.365890.
        tests.append(self._example(1))
        # One sample whose exp(A / beta) overflows float32 (and float64): its batch softmax is
        # exactly 1. Without subtracting the max, exp gives inf and inf / inf = NaN.
        tests.append(self._test(1, 1, 1, 1, beta=0.01, q_data=[9000.0], q_pi=[[-9000.0]]))
        # The same overflow in mode 0 must clip to max_weight, and the loss must use the clipped
        # weight (an unclipped one makes the loss infinite).
        tests.append(self._test(1, 1, 1, 0, beta=0.5, returns=[9000.0], values=[-9000.0]))
        # All zeros: every weight is exp(0) = 1 and the loss is D * 0.5 * log(2 pi) = 2.756816.
        B, D, M = 64, 3, 2
        zeros = {k: Constant((B, D)) for k in ("mean", "log_std", "actions")}
        zeros.update({k: Constant((B,)) for k in ("returns", "values", "q_data")})
        tests.append(self._test(B, D, M, 0, q_pi=Constant((B, M)), **zeros))
        # Equal advantages in mode 1 (A = 7.25 - 2.5 everywhere, bit-identical rows): every
        # weight is exactly 1 and the loss is plain behavior cloning. Catches a softmax that
        # forgets the factor B (weights 1 / B).
        B, D, M = 513, 7, 3
        tests.append(
            self._test(
                B, D, M, 1, beta=0.3, q_data=Constant((B,), 7.25), q_pi=Constant((B, M), 2.5)
            )
        )
        # The same realistic batch in both modes (HalfCheetah-sized actions, rlkit's K = 10
        # policy samples, AWAC's lambda = 0.3): catches using the wrong advantage for a mode.
        # The runner reseeds every test, so the shared data comes from a fixed generator.
        B, D, M = 1024, 6, 10
        g = torch.Generator(device=self.device).manual_seed(39)

        def draw(*shape, low=None, high=None):
            x = torch.empty(shape, device=self.device)
            return x.uniform_(low, high, generator=g) if low is not None else x.normal_(generator=g)

        shared = {
            "mean": 0.5 * draw(B, D),
            "log_std": draw(B, D, low=-1.5, high=0.5),
            "actions": draw(B, D, low=-1.0, high=1.0),
            "returns": draw(B),
            "values": draw(B),
            "q_data": draw(B),
            "q_pi": draw(B, M),
        }
        for mode in (0, 1):
            tests.append(self._test(B, D, M, mode, beta=0.3, **shared))
        # Huge advantages in mode 0: most weights are 0 or clipped at max_weight; the few in
        # between check the exponent exactly (Grid inputs: A / beta is exact in float32).
        B = 1000
        huge = {k: Grid((B,), -5000.0, 5000.0) for k in ("returns", "values")}
        tests.append(self._test(B, 3, 2, 0, **huge))
        # Large advantages in mode 1: A / beta reaches ~200, so hundreds of samples overflow
        # exp (> 88.7) and the softmax is nearly one-hot. Without max subtraction this gives
        # inf / inf = NaN; clamping A / beta at ~80 instead flattens all the top samples.
        # (|A / beta| stays a few hundred: the float32 ulp of a logsumexp near 5,000 is 5e-4.)
        B, M = 3000, 4
        tests.append(
            self._test(
                B,
                2,
                M,
                1,
                beta=0.5,
                q_data=Grid((B,), -60.0, 60.0),
                q_pi=Grid((B, M), -60.0, 60.0),
            )
        )
        # Every A / beta in [-260, -200]: exp underflows to exactly 0 for every sample and a
        # softmax without max subtraction returns 0 / 0. B = 2049 leaves a 1-row tail.
        B, M = 2049, 2
        tests.append(
            self._test(
                B,
                5,
                M,
                1,
                q_data=Grid((B,), -230.0, -200.0),
                q_pi=Grid((B, M), 0.0, 30.0),
            )
        )
        # Every A / beta in about [-285, -95]: all negative, and spread over far more than 88.7.
        # Catches a max computed with an integer atomicMax on the float bits, which orders
        # negative floats backwards and returns the minimum (exp(x - min) then overflows), or,
        # initialized at 0, returns 0 (every exp then lands in the denormals or underflows).
        B, M = 4099, 8
        tests.append(
            self._test(
                B,
                3,
                M,
                1,
                beta=2.0,
                q_data=Grid((B,), -560.0, -200.0),
                q_pi=Grid((B, M), -20.0, 20.0),
            )
        )
        # Small temperature in mode 1 (beta = 1/64): weights concentrate on a few samples.
        B, M = 2000, 4
        tests.append(
            self._test(
                B,
                4,
                M,
                1,
                beta=1.0 / 64.0,
                q_data=Grid((B,), -2.0, 2.0, step=1.0 / 64.0),
                q_pi=Grid((B, M), -2.0, 2.0, step=1.0 / 64.0),
            )
        )
        # Small temperature in mode 0 (beta = 0.01): almost every weight is 0 or max_weight.
        tests.append(self._test(2000, 4, 3, 0, beta=0.01))
        # max_weight = 1 (its lower end): every positive advantage gets weight exactly 1.
        # Catches clipping the exponent A / beta at max_weight instead of the weight itself.
        tests.append(self._test(300, 3, 2, 0, beta=1.0, max_weight=1.0))
        # max_weight = 10,000 with A / beta up to ~15: weights well above 20 must survive.
        # Catches a clip hard-coded at AWR's default of 20.
        tests.append(self._test(500, 3, 2, 0, beta=0.25, max_weight=10000.0))
        # D = 1 and M = 1 (a Pendulum-sized action, V from a single policy sample).
        tests.append(self._test(777, 1, 1, 1, beta=0.3))
        # log_std over its whole range [-6, 2]: catches using the std (or the variance) where
        # the log-std belongs, and a missing -log(sigma) term.
        tests.append(self._test(500, 4, 2, 0, log_std=Uniform((500, 4), -6.0, 2.0)))
        # A realistic AWR batch (Humanoid's 17 action dimensions, not a power of two).
        tests.append(self._test(256, 17, 3, 0, beta=1.0))
        # D, M and beta at their upper ends (32, 32, 10): catches fixed-size per-row buffers.
        tests.append(self._test(1000, 32, 32, 1, beta=10.0, q_data=Normal((1000,), 0.0, 100.0)))
        # Many blocks: the batch softmax must merge partial maxima and sums across all of them
        # (rescaling each partial sum to the global max), including the tail block.
        tests.append(self._test(300007, 2, 2, 1, beta=0.25))
        # The largest logit sits alone in the last row (a 1-row tail block), ~190 above the rest,
        # so it gets weight B and every other weight is 0. Softmax is shift-invariant, so a max
        # taken over only some of the rows (the first block, or all but the tail) goes unnoticed
        # elsewhere; here exp(x - shift) overflows.
        tests.append(self._test(4097, 3, 2, 1, beta=0.5, q_data=Spike((4097,), 100.0)))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(1048576, 8, 8, 1, beta=1.0)
