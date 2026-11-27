from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Empty, Normal, compare


class Challenge(ChallengeBase):
    name = "IQL Expectile Loss and AWR Weights"
    tags = ["IQL", "AWR", "Offline RL"]
    # weights: elementwise float32. u = min(q1, q2) - v and beta * u cost one rounding each, and exp
    # multiplies a relative error in its argument by |beta * u|. Unclipped weights have
    # beta * u <= ln(max_weight) <= ln(1000) ~ 6.9, so they are within ~1e-6 (relative) of the
    # float64 ones; for beta * u < 0 the absolute error, ~1.2e-7 |beta u| e^(beta u), is at most
    # 5e-8. min(exp(beta * u), max_weight) is continuous, so the clip cannot flip a result.
    atol = 1e-5
    rtol = 1e-5
    # value_loss: purely relative (no atol), because every term is >= 0: there is no cancellation,
    # and a float32 tree or blocked reduction of 2^24 terms stays within ~1e-6 of the float64 mean
    # (measured: ~1e-7). A single float32 running sum does not: once the sum is ~2^24 times a
    # typical term, small terms are rounded away, and the measured error is 5e-4 at 2^20 terms,
    # 4e-3 at 2^22 and 3e-2 at 2^24. 1e-4 accepts any tree, blocked or atomic-per-block reduction
    # with a wide margin, and rejects the running sum. The float32 rounding of tau seen by kernels
    # changes 1 - tau by at most 3e-6 (relative) for tau <= 0.99, well inside it.
    loss_rtol = 1e-4

    def reference_impl(
        self,
        q1: torch.Tensor,
        q2: torch.Tensor,
        v: torch.Tensor,
        value_loss: torch.Tensor,
        weights: torch.Tensor,
        tau: float,
        beta: float,
        max_weight: float,
        B: int,
    ):
        for t in (q1, q2, v, weights):
            assert t.shape == (B,)
        assert value_loss.shape == (1,)
        for t in (q1, q2, v, value_loss, weights):
            assert t.dtype == torch.float32

        # The advantage of each dataset action under the pessimistic (clipped double-Q) target.
        u = torch.minimum(q1, q2).double() - v.double()
        # Expectile regression: weight tau where the target is above V(s), 1 - tau where below.
        expectile_weight = torch.abs(tau - (u < 0).double())
        value_loss.copy_((expectile_weight * u.square()).mean())
        # exp overflows to inf for large beta * u (beta * u > 709 in float64); the clip then gives
        # max_weight, exactly as it does for any weight above it.
        weights.copy_(torch.exp(beta * u).clamp(max=max_weight))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "q1": ("float32*", "in"),
            "q2": ("float32*", "in"),
            "v": ("float32*", "in"),
            "value_loss": ("float32*", "out"),
            "weights": ("float32*", "out"),
            "tau": ("float", "in"),
            "beta": ("float", "in"),
            "max_weight": ("float", "in"),
            "B": ("int", "in"),
        }

    def check(
        self, test: Dict[str, Any], got: Dict[str, Any], expected: Dict[str, torch.Tensor]
    ) -> Optional[str]:
        error = compare(
            "value_loss", got["value_loss"], expected["value_loss"], 0.0, self.loss_rtol
        )
        if error:
            return error
        return compare("weights", got["weights"], expected["weights"], self.atol, self.rtol)

    def _test(
        self,
        B,
        tau=0.7,
        beta=3.0,
        max_weight=100.0,
        q_mean=0.0,
        q_std=1.0,
        v_mean=None,
        v_std=None,
        q1=None,
        q2=None,
        v=None,
    ):
        def given(x, default):
            # None: the default random spec; a list: those exact values; else a tensor as given.
            if x is None:
                return default
            if isinstance(x, list):
                return torch.tensor(x, device=self.device, dtype=torch.float32)
            return x

        # The two target critics share a distribution; V(s) defaults to the same one.
        v_mean = q_mean if v_mean is None else v_mean
        v_std = q_std if v_std is None else v_std
        return {
            "q1": given(q1, Normal((B,), q_mean, q_std)),
            "q2": given(q2, Normal((B,), q_mean, q_std)),
            "v": given(v, Normal((B,), v_mean, v_std)),
            "value_loss": Empty((1,)),
            "weights": Empty((B,)),
            "tau": tau,
            "beta": beta,
            "max_weight": max_weight,
            "B": B,
        }

    def _min_equals_v(self, B, **kwargs):
        # min(q1, q2) == v exactly, but each critic alone (and their max or mean) is above v at
        # every other index. All values are multiples of 0.25, so float32 represents them exactly.
        b = torch.arange(B, device=self.device)
        base = (b - B // 2).float() * 0.25
        gap = 0.5 * (1 + b % 3).float()
        even = (b % 2 == 0).float()
        return self._test(
            B, q1=base + gap * even, q2=base + gap * (1.0 - even), v=base.clone(), **kwargs
        )

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            5,
            tau=0.7,
            beta=0.5,
            max_weight=100.0,
            q1=[3.0, -1.0, 2.0, 5.0, 10.0],
            q2=[2.0, -0.5, 4.0, 5.5, 8.0],
            v=[0.0, 0.0, 2.0, 1.0, -2.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, confirmed in a separate float64 NumPy script: u = [2, -1, 0, 4, 10],
        # value_loss = (2.8 + 0.3 + 0 + 11.2 + 70) / 5 = 16.86,
        # weights = [e, e^-0.5, 1, e^2, 100] = [2.7182817, 0.6065307, 1, 7.389056, 100].
        tests.append(self.generate_example_test())
        # One transition with a positive advantage (hand-checked): u = 1.5 - 0.5 = 1,
        # value_loss = tau = 0.7, weight = e^3 = 20.085537.
        tests.append(self._test(1, q1=[2.5], q2=[1.5], v=[0.5]))
        # One transition with a negative advantage (hand-checked): u = -1 - 1 = -2,
        # value_loss = 0.3 * 4 = 1.2, weight = e^-6 = 0.0024787522. Catches the swapped asymmetry
        # (0.7 * 4 = 2.8) and the max of the critics (u = -1).
        tests.append(self._test(1, q1=[-1.0], q2=[0.0], v=[1.0]))
        # u = 0 exactly although the two critics disagree: value_loss = 0, weights = 1. Catches
        # using q1 alone, q2 alone, the max or the mean of the critics instead of their min.
        tests.append(self._min_equals_v(96))
        # All zeros: value_loss = 0 and weights = 1.
        tests.append(self._test(128, q1=[0.0] * 128, q2=[0.0] * 128, v=[0.0] * 128, beta=10.0))
        # tau = 0.5: the expectile loss is half the squared error. Catches a plain MSE (factor 2).
        tests.append(self._test(1000, tau=0.5))
        # tau near 1 with V overestimating the target (most u < 0): negative errors weigh 0.01,
        # positive ones 0.99. Catches swapping tau and 1 - tau (the lower expectile): ~35x off.
        tests.append(self._test(4097, tau=0.99, beta=1.0, v_mean=1.0))
        # Overflow: beta * u reaches thousands, beyond float32's exp range (88.7) and float64's
        # (709.8). Those weights must be exactly max_weight, never inf or NaN. Catches blending
        # exp and max_weight with arithmetic (inf * 0 = NaN) and clipping beta * u at max_weight
        # before the exp (exp(100) is inf in float32).
        tests.append(self._test(2000, beta=10.0, q_std=100.0, v_std=10.0))
        # beta = 0: every weight is exactly 1 (plain behavior cloning). Catches dividing by beta
        # (a temperature, as in the AWR paper) instead of multiplying (an inverse temperature).
        tests.append(self._test(1500, beta=0.0))
        # max_weight = 1: weights only shrink. Catches clamping from below instead of above.
        tests.append(self._test(777, max_weight=1.0))
        # The largest beta and max_weight with a nearly converged value function: |u| ~ 0.01, so
        # value_loss ~ 2e-5 and is still checked relative to its size.
        tests.append(
            self._test(10000, tau=0.8, beta=100.0, max_weight=1000.0, q_mean=5.0, q_std=0.005)
        )
        # All values negative (AntMaze-style rewards of -1 per step), with the AntMaze settings
        # of the paper (tau = 0.9, beta = 10).
        tests.append(self._test(50000, tau=0.9, beta=10.0, q_mean=-60.0, q_std=2.0, v_mean=-59.5))
        # Non-power-of-two size that leaves block tails (100,003 = 4 * 25,000 + 3), with AWR's
        # original clip of 20.
        tests.append(self._test(100003, tau=0.8, beta=2.0, max_weight=20.0))
        # The paper's minibatch: 256 transitions of a locomotion task (Q ~ 300) with the
        # locomotion settings (tau = 0.7, beta = 3).
        tests.append(self._test(256, q_mean=300.0, q_std=1.0))
        # Five million terms (and an odd tail). Catches a float32 running sum, such as one
        # atomicAdd per element into a single float (relative error ~5e-3 here), a fixed grid
        # with no grid-stride loop, and a final reduction that reads a bounded number of partial
        # sums: anything capped at 2^22 = 4,194,304 elements drops 16% of the terms.
        tests.append(self._test(5000003))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # 2^24 transitions: 201 MB in, 67 MB out. The bandwidth floor is ~0.27 ms on an RTX 4090.
        return self._test(16777216)
