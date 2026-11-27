import math
from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Empty, Normal, Uniform


class Challenge(ChallengeBase):
    name = "V-trace Targets"
    tags = ["IMPALA", "Actor-Critic"]
    # The reference works in float64. A float32 solution rounds the log-ratio, the exp and every
    # step of the backward recursion. The carry coefficient gamma * c_t is at most
    # gamma * lam * c_bar <= 0.99 (or T <= 64), so only ~100 effective steps of rounding reach
    # an output. On these tests, four float32 implementations (the PyTorch and JAX solutions, a
    # fused single-pass kernel, and a loop that carries vs instead of A) stay under 0.05x this
    # tolerance over 9 seeds, and under 0.02x on the performance test. A wrong clip, mask or
    # index changes the outputs by O(0.1) or more.
    # The limit is cancellation, not accumulation: pg_t = rho_t (td_t + gamma_t A_{t+1}) can be
    # near zero while A_{t+1} is as large as the return. Adversarial inputs inside the stated
    # ranges (every ratio >= 1 with rho_bar = 2, values jumping by +-50 between steps,
    # gamma = 0.99) push A into the hundreds, where a few float32 ulps of A exceed 1e-4: any
    # float32 order then measures 2-7x this tolerance. The tests keep returns at O(10).
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        behaviour_log_probs: torch.Tensor,
        target_log_probs: torch.Tensor,
        rewards: torch.Tensor,
        values: torch.Tensor,
        bootstrap_value: torch.Tensor,
        dones: torch.Tensor,
        vs: torch.Tensor,
        pg_advantages: torch.Tensor,
        gamma: float,
        rho_bar: float,
        c_bar: float,
        lam: float,
        T: int,
        N: int,
    ):
        for x in (behaviour_log_probs, target_log_probs, rewards, values, dones, vs, pg_advantages):
            assert x.shape == (T, N)
        assert bootstrap_value.shape == (N,)
        for x in (behaviour_log_probs, target_log_probs, rewards, values, bootstrap_value):
            assert x.dtype == torch.float32
        assert vs.dtype == pg_advantages.dtype == torch.float32
        assert dones.dtype == torch.uint8

        r, v = rewards.double(), values.double()
        v_last = bootstrap_value.double()
        # Truncated importance weights: rho_t for the TD errors and the policy gradient, c_t for
        # the traces.
        ratio = torch.exp(target_log_probs.double() - behaviour_log_probs.double())
        rho = torch.clamp(ratio, max=rho_bar)
        c = lam * torch.clamp(ratio, max=c_bar)
        discount = gamma * (1.0 - dones.double())

        v_next = torch.cat([v[1:], v_last[None]])  # V(x_{t+1}), with V(x_T) = bootstrap_value
        delta = rho * (r + discount * v_next - v)

        # vs_t - V(x_t) = delta_t + discount_t c_t (vs_{t+1} - V(x_{t+1})), zero after step T-1.
        vs64 = torch.empty_like(v)
        acc = torch.zeros(N, dtype=torch.float64, device=v.device)
        for t in reversed(range(T)):
            acc = delta[t] + discount[t] * c[t] * acc
            vs64[t] = v[t] + acc

        vs_next = torch.cat([vs64[1:], v_last[None]])  # vs_{t+1}, with vs_T = bootstrap_value
        vs.copy_(vs64)
        pg_advantages.copy_(rho * (r + discount * vs_next - v))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "behaviour_log_probs": ("float32*", "in"),
            "target_log_probs": ("float32*", "in"),
            "rewards": ("float32*", "in"),
            "values": ("float32*", "in"),
            "bootstrap_value": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "vs": ("float32*", "out"),
            "pg_advantages": ("float32*", "out"),
            "gamma": ("float", "in"),
            "rho_bar": ("float", "in"),
            "c_bar": ("float", "in"),
            "lam": ("float", "in"),
            "T": ("int", "in"),
            "N": ("int", "in"),
        }

    def _test(
        self,
        T,
        N,
        gamma=0.99,
        rho_bar=1.0,
        c_bar=1.0,
        lam=1.0,
        p_done=0.05,
        behaviour_log_probs=(-2.0, 0.0),
        target_log_probs=(-2.0, 0.0),
        rewards=None,
        values=None,
        bootstrap_value=None,
        dones=None,
    ):
        """A (low, high) tuple of log-probabilities draws them uniformly, independently for the
        two policies; nested lists give them explicitly. Rewards, values and bootstrap values are
        standard normal and dones Bernoulli(p_done) unless given."""

        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        def log_prob_input(x):
            return Uniform((T, N), *x) if isinstance(x, tuple) else given(x)

        return {
            "behaviour_log_probs": log_prob_input(behaviour_log_probs),
            "target_log_probs": log_prob_input(target_log_probs),
            "rewards": Normal((T, N)) if rewards is None else given(rewards),
            "values": Normal((T, N)) if values is None else given(values),
            "bootstrap_value": Normal((N,)) if bootstrap_value is None else given(bootstrap_value),
            "dones": Bernoulli((T, N), p_done) if dones is None else given(dones, torch.uint8),
            "vs": Empty((T, N)),
            "pg_advantages": Empty((T, N)),
            "gamma": gamma,
            "rho_bar": rho_bar,
            "c_bar": c_bar,
            "lam": lam,
            "T": T,
            "N": N,
        }

    @staticmethod
    def _logs(probs):
        return [[math.log(p) for p in row] for row in probs]

    def generate_example_test(self) -> Dict[str, Any]:
        # Ratios pi / mu = [[1, 0.5], [4, 1], [0.5, 4]]: with rho_bar = 2 and c_bar = 1, the 4s
        # are clipped to rho = 2 but c = 1.
        return self._test(
            3,
            2,
            gamma=0.5,
            rho_bar=2.0,
            c_bar=1.0,
            lam=1.0,
            behaviour_log_probs=self._logs([[0.5, 0.8], [0.2, 0.25], [0.8, 0.1]]),
            target_log_probs=self._logs([[0.5, 0.4], [0.8, 0.25], [0.4, 0.4]]),
            rewards=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            values=[[0.5, 1.0], [1.0, 0.5], [0.5, 1.0]],
            bootstrap_value=[1.0, 2.0],
            dones=[[0, 0], [0, 1], [0, 0]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked by hand and with an independent float64 NumPy evaluation of the paper's closed
        # form (eq. 1): vs = [[0.875, 0.75], [-0.25, 1], [1, 3]],
        # pg_advantages = [[0.375, -0.25], [-1, 0.5], [0.5, 2]].
        tests.append(self.generate_example_test())
        # One step, ratio 3 clipped to rho = 1: vs = 1 + (2 + 0.9 * 3 - 1) = 4.7, and the policy
        # gradient bootstraps from vs_1 = bootstrap_value: pg = 2 + 0.9 * 3 - 1 = 3.7...
        one_step = dict(
            gamma=0.9,
            behaviour_log_probs=self._logs([[0.25]]),
            target_log_probs=self._logs([[0.75]]),
            rewards=[[2.0]],
            values=[[1.0]],
        )
        tests.append(self._test(1, 1, bootstrap_value=[3.0], dones=[[0]], **one_step))
        # ...unless that step ended the episode: bootstrap_value must be ignored (vs = 2, pg = 1).
        tests.append(self._test(1, 1, bootstrap_value=[50.0], dones=[[1]], **one_step))
        # Episodes ending mid-trajectory and at the last step, with large bootstrap values. Catches
        # masking with dones[t + 1] (the "next step starts an episode" convention) instead of
        # dones[t], and traces that are not cut at an episode boundary.
        tests.append(
            self._test(
                6,
                4,
                gamma=0.9,
                lam=0.9,
                dones=[
                    [0, 0, 0, 0],
                    [0, 1, 0, 0],
                    [1, 0, 0, 1],
                    [0, 0, 1, 0],
                    [0, 1, 0, 0],
                    [1, 0, 1, 0],
                ],
                bootstrap_value=[50.0, 50.0, -50.0, -50.0],
            )
        )
        # On-policy (equal log-probabilities, so every ratio is exactly 1) with
        # rho_bar = c_bar = lam = 1: vs is the bootstrapped discounted return, cut at dones, and
        # pg_advantages = vs - values.
        T, N = 64, 16
        same = (-(torch.arange(T * N) % 7).float() / 3).reshape(T, N).tolist()
        tests.append(
            self._test(
                T, N, gamma=0.97, behaviour_log_probs=same, target_log_probs=same, p_done=0.1
            )
        )
        # gamma = 1, off-policy (allowed because T <= 64).
        tests.append(self._test(48, 8, gamma=1.0, p_done=0.05))
        # Ratios far above and far below the clips (log-ratios up to +-25, ratios up to 7e10):
        # catches a missing clip on rho or c, and an inverted ratio mu / pi.
        tests.append(
            self._test(
                16,
                64,
                gamma=0.9,
                rho_bar=1.5,
                lam=0.9,
                behaviour_log_probs=(-25.0, 0.0),
                target_log_probs=(-25.0, 0.0),
            )
        )
        # lam = 0: vs is the one-step target V + delta, but pg_advantages still bootstraps from
        # vs_{t+1} (rlax's variant would use V(x_{t+1}) here).
        tests.append(self._test(16, 32, gamma=0.95, lam=0.0))
        # Distinct clips with 0 < lam < 1: catches using rho_bar for the traces (or c_bar for the
        # TD errors) and applying lam inside the clip, min(c_bar, lam * ratio).
        tests.append(self._test(40, 24, gamma=0.95, rho_bar=2.0, c_bar=0.5, lam=0.7))
        # rho_bar at its maximum with c_bar = 0: every trace is cut, so vs = V + delta.
        tests.append(self._test(24, 40, gamma=0.9, rho_bar=2.0, c_bar=0.0, lam=0.9))
        # gamma = 0: no bootstrapping at all.
        tests.append(self._test(16, 16, gamma=0.0, rho_bar=1.5, c_bar=0.8, lam=0.9))
        # Every step terminal: no information may flow between steps.
        tests.append(self._test(32, 16, gamma=0.99, p_done=1.0))
        # All zeros: equal log-probabilities and zero rewards and values give zero outputs.
        zeros = [[0.0] * 8] * 8
        tests.append(
            self._test(
                8,
                8,
                behaviour_log_probs=zeros,
                target_log_probs=zeros,
                rewards=zeros,
                values=zeros,
                bootstrap_value=[0.0] * 8,
                dones=[[0] * 8] * 8,
            )
        )
        # Non-power-of-two shapes (tails of environment blocks), with negative rewards and values.
        T, N = 100, 30
        negative = self._test(T, N, gamma=0.99, lam=0.95, p_done=0.05)
        negative["rewards"] = Normal((T, N), mean=-2.0)
        negative["values"] = Normal((T, N), mean=-20.0, std=4.0)
        negative["bootstrap_value"] = Normal((N,), mean=-20.0, std=4.0)
        tests.append(negative)
        tests.append(self._test(7, 1000, gamma=0.95, rho_bar=1.2, lam=0.9, p_done=0.2))
        # Long trajectories, few environments, nearly on-policy (gamma * lam * c_bar = 0.99).
        tests.append(
            self._test(
                4096,
                3,
                gamma=0.99,
                p_done=0.001,
                behaviour_log_probs=(-0.6, -0.4),
                target_log_probs=(-0.6, -0.4),
            )
        )
        # A realistic learner batch with IMPALA's defaults.
        tests.append(self._test(128, 4096, p_done=0.01))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(128, 65536, p_done=0.01)
