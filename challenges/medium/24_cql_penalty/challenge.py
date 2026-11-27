import math
from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, Normal, TensorSpec


class Challenge(ChallengeBase):
    name = "Conservative Q-Learning Penalty"
    tags = ["CQL", "Offline RL"]
    # The output is one scalar: a log-sum-exp per row (transcendentals over up to 3,072 terms),
    # then a mean over up to 262,144 rows. The reference does all of it in float64; a careful
    # float32 version (max-shifted exp, tree-summed means) measured at most 4e-7 relative away
    # from it on every test, |Q| ~ 3,000 included. 1e-4 also admits float32 atomics over 262,144
    # rows (~3e-5 relative), while every wrong formula tried (missing density, misplaced
    # temperature, unscaled merge, ...) misses by at least 1.6e-3 relative on some test.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        q_rand: torch.Tensor,
        q_curr: torch.Tensor,
        log_pi_curr: torch.Tensor,
        q_next: torch.Tensor,
        log_pi_next: torch.Tensor,
        q_data: torch.Tensor,
        penalty: torch.Tensor,
        action_dim: int,
        temperature: float,
        alpha: float,
        B: int,
        M: int,
    ):
        for t in (q_rand, q_curr, log_pi_curr, q_next, log_pi_next):
            assert t.shape == (B, M) and t.dtype == torch.float32
        assert q_data.shape == (B,) and q_data.dtype == torch.float32
        assert penalty.shape == (1,) and penalty.dtype == torch.float32

        # Importance sampling divides exp(Q) by the proposal density, i.e. subtracts its log.
        # The uniform proposal on [-1, 1]^D has density 0.5^D everywhere.
        log_uniform = action_dim * math.log(0.5)
        scores = torch.cat(
            [
                q_rand.double() - log_uniform,
                q_curr.double() - log_pi_curr.double(),
                q_next.double() - log_pi_next.double(),
            ],
            dim=1,
        )  # [B, 3M]
        # The temperature divides every score (log densities included) inside the log-sum-exp
        # and multiplies the result; torch.logsumexp shifts by the row max, so nothing overflows.
        soft_max_q = temperature * torch.logsumexp(scores / temperature, dim=1)  # [B]
        penalty[0] = alpha * (soft_max_q.mean() - q_data.double().mean())

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "q_rand": ("float32*", "in"),
            "q_curr": ("float32*", "in"),
            "log_pi_curr": ("float32*", "in"),
            "q_next": ("float32*", "in"),
            "log_pi_next": ("float32*", "in"),
            "q_data": ("float32*", "in"),
            "penalty": ("float32*", "out"),
            "action_dim": ("int", "in"),
            "temperature": ("float", "in"),
            "alpha": ("float", "in"),
            "B": ("int", "in"),
            "M": ("int", "in"),
        }

    def _test(
        self,
        B,
        M,
        action_dim=6,
        temperature=1.0,
        alpha=1.0,
        q=(0.0, 1.0),
        log_pi=(0.0, 2.0),
        **given,
    ):
        """Q values ~ Normal(*q) and log densities ~ Normal(*log_pi) unless given: a nested list
        (exact values) or a TensorSpec, by parameter name."""
        test = {
            "q_rand": Normal((B, M), *q),
            "q_curr": Normal((B, M), *q),
            "log_pi_curr": Normal((B, M), *log_pi),
            "q_next": Normal((B, M), *q),
            "log_pi_next": Normal((B, M), *log_pi),
            "q_data": Normal((B,), *q),
            "penalty": Empty((1,)),
            "action_dim": action_dim,
            "temperature": temperature,
            "alpha": alpha,
            "B": B,
            "M": M,
        }
        for name, value in given.items():
            assert name in test, name
            if not isinstance(value, TensorSpec):
                value = torch.tensor(value, device=self.device, dtype=torch.float32)
            test[name] = value
        return test

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            2,
            action_dim=2,
            temperature=0.5,
            alpha=2.0,
            q_rand=[[1.0, -1.0], [0.5, 0.0]],
            q_curr=[[2.0, 1.5], [1.0, 3.0]],
            log_pi_curr=[[0.5, -0.5], [1.0, 2.0]],
            q_next=[[1.0, 2.5], [0.0, -2.0]],
            log_pi_next=[[-1.0, 1.0], [0.0, 0.5]],
            q_data=[1.5, 2.0],
        )

    def _zeros(self, B, M, action_dim):
        z = [[0.0] * M] * B
        return self._test(
            B,
            M,
            action_dim=action_dim,
            q_rand=z,
            q_curr=z,
            log_pi_curr=z,
            q_next=z,
            log_pi_next=z,
            q_data=[0.0] * B,
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Example, checked in a separate float64 NumPy script: per-row soft maxima
        # [2.798762, 2.116243], penalty = 2 * (2.457503 - 1.75) = 1.4150052.
        tests.append(self.generate_example_test())
        # Minimal size, all zeros, D = 1: the scores are [ln 2, 0, 0], so the penalty is
        # log(2 + 1 + 1) = log 4 = 1.3862944 (by hand). Catches dividing by 3M inside the log
        # (log-mean-exp gives log(4/3)) and a wrong sign on the uniform density (log 2.5).
        tests.append(self._zeros(1, 1, 1))
        # All zeros, M = 8, D = 3: M scores of 3 ln 2 and 2M of 0, so the penalty is
        # log(8 * 2^3 + 16) = log 80 = 4.3820266 (by hand).
        tests.append(self._zeros(4, 8, 3))
        # M = 1 (one sample per source) with a Humanoid-sized action space.
        tests.append(self._test(1000, 1, action_dim=17, alpha=5.0))
        # Temperature endpoints. At 0.1 the soft maximum is nearly a hard max; at 10 it is about
        # T log(3M) above the mean score. Both catch the temperature in the wrong place (missing
        # the outer factor, dividing only Q and not log pi, or scaling q_data too).
        tests.append(self._test(100, 10, temperature=0.1))
        tests.append(self._test(100, 10, temperature=10.0, alpha=0.5))
        # alpha = 0: the penalty is exactly 0 (and the output must still be written).
        tests.append(self._test(50, 10, alpha=0.0))
        # Upper endpoints of action_dim and alpha: the uniform samples' scores are shifted up by
        # 64 ln 2 = 44.4, so they dominate the log-sum-exp; a wrong sign there loses 88.7.
        tests.append(self._test(64, 12, action_dim=64, temperature=2.0, alpha=100.0))
        # Large Q values: (Q - log pi) / T ~ +-6,000 overflows exp (float32 at 88.7, float64 at
        # 709.8) or underflows it to 0, then log(0) = -inf. Only a max-shifted log-sum-exp
        # survives.
        tests.append(self._test(64, 10, temperature=0.5, alpha=2.0, q=(3000.0, 300.0)))
        tests.append(self._test(64, 10, temperature=0.5, alpha=2.0, q=(-3000.0, 300.0)))
        # Negative scores (around -20) with M = 10 and B = 37, not multiples of any block size:
        # each padding lane loaded as 0 instead of -inf adds exp(0 - max) ~ e^15, millions of
        # times the true sum. Rows past B that are not masked out of the mean add spurious terms.
        tests.append(self._test(37, 10, action_dim=1, q=(-20.0, 2.0), log_pi=(0.0, 1.0)))
        # Very different densities for the two policy sources: catches pairing q_curr with
        # log_pi_next (or vice versa).
        tests.append(
            self._test(
                128,
                16,
                temperature=2.0,
                alpha=3.0,
                log_pi_curr=Normal((128, 16), -4.0, 1.0),
                log_pi_next=Normal((128, 16), 4.0, 1.0),
            )
        )
        # Long rows that need several column chunks with a ragged last one, and M at its maximum
        # with a single row.
        tests.append(self._test(3, 1000, temperature=0.7))
        tests.append(self._test(1, 1024, action_dim=8, temperature=1.5))
        # Block tails in both dimensions, with dataset Q values above the sampled ones: the
        # penalty is negative here.
        tests.append(
            self._test(4097, 33, action_dim=4, temperature=0.7, q_data=Normal((4097,), 10.0, 1.0))
        )
        # A realistic CQL batch: 256 transitions, 10 samples per source, HalfCheetah's D = 6.
        tests.append(self._test(256, 10, alpha=5.0, q=(100.0, 20.0), log_pi=(2.0, 2.0)))
        # Many blocks of rows: exercises the cross-block reduction of the mean.
        tests.append(self._test(20000, 64, alpha=5.0, q=(50.0, 10.0), log_pi=(2.0, 2.0)))
        # B at its maximum with short ragged rows (M = 9): more rows than one wave of a capped
        # grid covers, and more per-block partials than one tile of a finishing kernel. Catches a
        # capped grid without a grid-stride loop (rows past the first wave never counted) and a
        # final reduction that reads only its first tile of partials.
        tests.append(self._test(262144, 9, action_dim=3, temperature=0.5, alpha=2.0))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(262144, 64, alpha=5.0, q=(50.0, 10.0), log_pi=(2.0, 2.0))
