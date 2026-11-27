from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Empty, Normal


class Challenge(ChallengeBase):
    name = "Generalized Advantage Estimation"
    tags = ["PPO", "Actor-Critic"]
    # The reference accumulates in float64; a float32 recurrence over an effective horizon of
    # 1 / (1 - gamma * lam) <= ~100 steps of O(10) values stays well inside 1e-4.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        last_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        gamma: float,
        lam: float,
        T: int,
        N: int,
    ):
        for t in (rewards, values, dones, advantages, returns):
            assert t.shape == (T, N)
        assert last_values.shape == (N,)
        assert rewards.dtype == values.dtype == last_values.dtype == torch.float32
        assert advantages.dtype == returns.dtype == torch.float32
        assert dones.dtype == torch.uint8

        r, v = rewards.double(), values.double()
        not_done = 1.0 - dones.double()
        next_value = last_values.double()
        gae = torch.zeros(N, dtype=torch.float64, device=rewards.device)
        for t in reversed(range(T)):
            delta = r[t] + gamma * not_done[t] * next_value - v[t]
            gae = delta + gamma * lam * not_done[t] * gae
            advantages[t] = gae
            returns[t] = gae + v[t]
            next_value = v[t]

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "values": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "last_values": ("float32*", "in"),
            "advantages": ("float32*", "out"),
            "returns": ("float32*", "out"),
            "gamma": ("float", "in"),
            "lam": ("float", "in"),
            "T": ("int", "in"),
            "N": ("int", "in"),
        }

    def _test(
        self,
        T,
        N,
        gamma=0.99,
        lam=0.95,
        p_done=0.05,
        rewards=None,
        values=None,
        dones=None,
        last_values=None,
    ):
        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "rewards": Normal((T, N)) if rewards is None else given(rewards),
            "values": Normal((T, N)) if values is None else given(values),
            "dones": Bernoulli((T, N), p_done) if dones is None else given(dones, torch.uint8),
            "last_values": Normal((N,)) if last_values is None else given(last_values),
            "advantages": Empty((T, N)),
            "returns": Empty((T, N)),
            "gamma": gamma,
            "lam": lam,
            "T": T,
            "N": N,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            3,
            2,
            gamma=0.5,
            lam=0.5,
            rewards=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            values=[[0.5, 1.0], [0.5, 1.0], [0.5, 1.0]],
            dones=[[0, 0], [0, 1], [0, 0]],
            last_values=[0.5, 1.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example (advantages [[0.734375, -0.5], [-0.0625, 0], [0.75, 0.5]]).
        tests.append(self.generate_example_test())
        # A single step bootstraps from last_values...
        tests.append(
            self._test(1, 1, rewards=[[2.0]], values=[[1.0]], dones=[[0]], last_values=[3.0])
        )
        # ...unless that step ended the episode: last_values must then be ignored.
        tests.append(
            self._test(1, 1, rewards=[[2.0]], values=[[1.0]], dones=[[1]], last_values=[3.0])
        )
        # Episodes ending exactly at the last step, with a huge bootstrap value: catches reading
        # dones[t + 1] (the "next start" convention) instead of dones[t].
        T, N = 6, 4
        tests.append(
            self._test(
                T,
                N,
                gamma=0.9,
                lam=0.8,
                dones=[[0] * N] * (T - 1) + [[1, 0, 1, 0]],
                last_values=[100.0, 100.0, -100.0, -100.0],
            )
        )
        # lam = 0 is one-step TD: advantages are just the TD errors.
        tests.append(self._test(16, 32, gamma=0.99, lam=0.0))
        # gamma = lam = 1 is the undiscounted Monte Carlo return minus the value.
        tests.append(self._test(64, 8, gamma=1.0, lam=1.0, p_done=0.1))
        # gamma = 0: no bootstrapping at all.
        tests.append(self._test(16, 16, gamma=0.0, lam=0.95))
        # Every step terminal: no information may flow between steps.
        tests.append(self._test(32, 16, p_done=1.0))
        # All zeros.
        tests.append(
            self._test(
                8,
                8,
                rewards=[[0.0] * 8] * 8,
                values=[[0.0] * 8] * 8,
                dones=[[0] * 8] * 8,
                last_values=[0.0] * 8,
            )
        )
        # Non-power-of-two shapes: tails of env blocks.
        tests.append(self._test(100, 30, p_done=0.05))
        tests.append(self._test(7, 1000, gamma=0.95, lam=0.9, p_done=0.2))
        # Long horizon with few environments.
        tests.append(self._test(5000, 3, gamma=0.999, lam=0.98, p_done=0.001))
        # A realistic PPO rollout.
        tests.append(self._test(128, 2048, p_done=0.01))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(1024, 16384, p_done=0.002)
