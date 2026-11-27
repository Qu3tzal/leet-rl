from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Constant, Empty, Normal, Uniform


class Challenge(ChallengeBase):
    name = "Discounted Returns"
    tags = ["REINFORCE", "Policy Gradient", "Foundations"]
    # The reference accumulates in float64. A float32 scan with an effective horizon of
    # 1 / (1 - gamma) <= 100 steps (or T <= 128 when gamma > 0.99) over rewards of order 1 drifts
    # by at most ~2e-5, and so does float32(gamma) != gamma (0.99 is not a float32): a 5x margin
    # under 1e-4. A wrong mask or a dropped bootstrap is off by O(1).
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        bootstrap_values: torch.Tensor,
        returns: torch.Tensor,
        gamma: float,
        T: int,
        N: int,
    ):
        assert rewards.shape == dones.shape == returns.shape == (T, N)
        assert bootstrap_values.shape == (N,)
        assert rewards.dtype == bootstrap_values.dtype == returns.dtype == torch.float32
        assert dones.dtype == torch.uint8

        r = rewards.double()
        not_done = 1.0 - dones.double()
        G = bootstrap_values.double()  # G_T: the value of the state after the last step
        for t in reversed(range(T)):
            G = r[t] + gamma * not_done[t] * G
            returns[t] = G

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "bootstrap_values": ("float32*", "in"),
            "returns": ("float32*", "out"),
            "gamma": ("float", "in"),
            "T": ("int", "in"),
            "N": ("int", "in"),
        }

    def _test(self, T, N, gamma=0.99, p_done=0.05, rewards=None, dones=None, bootstrap=None):
        """Random inputs by default; lists become tensors, and TensorSpecs pass through."""

        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype) if isinstance(x, list) else x

        return {
            "rewards": Normal((T, N)) if rewards is None else given(rewards),
            "dones": Bernoulli((T, N), p_done) if dones is None else given(dones, torch.uint8),
            "bootstrap_values": Normal((N,)) if bootstrap is None else given(bootstrap),
            "returns": Empty((T, N)),
            "gamma": gamma,
            "T": T,
            "N": N,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            3,
            gamma=0.5,
            rewards=[[1.0, 0.0, 1.0], [0.0, 2.0, 1.0], [2.0, 1.0, 1.0], [1.0, -1.0, 1.0]],
            dones=[[0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]],
            bootstrap=[4.0, -8.0, 100.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked by hand and by a separate float64 NumPy script that sums each episode directly:
        # returns = [[1.5, 1, 1.875], [1, 2, 1.75], [2, -1.5, 1.5], [3, -5, 1]].
        tests.append(self.generate_example_test())
        # One step that does not end the episode: G = 2 + 0.9 * 3 = 4.7. Catches a solution that
        # ignores bootstrap_values (pure Monte Carlo) or forgets to discount it (2 + 3 = 5).
        tests.append(self._test(1, 1, gamma=0.9, rewards=[[2.0]], dones=[[0]], bootstrap=[3.0]))
        # The same step ending the episode: G = 2, bootstrap_values must be ignored.
        tests.append(self._test(1, 1, gamma=0.9, rewards=[[2.0]], dones=[[1]], bootstrap=[3.0]))
        # Episodes that end exactly at the last step, next to huge bootstrap values: catches the
        # "dones[t + 1]" (next observation starts an episode) convention, and a bootstrap that is
        # added without looking at dones[T - 1].
        T, N = 6, 4
        tests.append(
            self._test(
                T,
                N,
                gamma=0.9,
                dones=[[0] * N] * (T - 1) + [[1, 0, 1, 0]],
                bootstrap=[100.0, 100.0, -100.0, -100.0],
            )
        )
        # Episodes end in the first and in a middle row, and every reward is about 5: catches
        # masking the reward of the terminal step too, (1 - d_t) * (r_t + gamma * G_{t+1}).
        T, N = 8, 3
        tests.append(
            self._test(
                T,
                N,
                gamma=0.8,
                rewards=Uniform((T, N), 4.0, 6.0),
                dones=[[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 1, 1]] + [[0, 0, 0]] * 4,
            )
        )
        # gamma = 0: returns are the rewards. Also breaks the closed form, which divides by 0^t = 0.
        tests.append(self._test(16, 16, gamma=0.0))
        # gamma = 1 at the largest allowed T, bootstrap zero: undiscounted Monte Carlo sums.
        tests.append(self._test(128, 64, gamma=1.0, p_done=0.05, bootstrap=Constant((64,), 0.0)))
        # Every step terminal: nothing may flow between steps, and no bootstrap is used.
        tests.append(self._test(32, 16, p_done=1.0))
        # All zeros.
        tests.append(
            self._test(
                8,
                8,
                rewards=Constant((8, 8), 0.0),
                dones=Constant((8, 8), 0, dtype="uint8"),
                bootstrap=Constant((8,), 0.0),
            )
        )
        # Only negative rewards and bootstrap values (costs, as in many control tasks).
        tests.append(
            self._test(
                50,
                20,
                rewards=Uniform((50, 20), -2.0, -1.0),
                bootstrap=Uniform((20,), -60.0, -40.0),
            )
        )
        # Non-power-of-two shapes: tails of environment blocks.
        tests.append(self._test(100, 30, p_done=0.05))
        tests.append(self._test(33, 4097, gamma=0.95, p_done=0.02))
        # No episode ends over 4,096 steps of gamma = 0.8: gamma^t underflows to 0 even in
        # float64 (0.8^4095 ~ 1e-397), so the closed form G_t = gamma^-t sum_k gamma^k r_k turns
        # into 0 / 0. The recurrence never forms gamma^t and is unaffected.
        tests.append(self._test(4096, 5, gamma=0.8, p_done=0.0))
        # Long horizon with few environments.
        tests.append(self._test(8192, 3, gamma=0.99, p_done=0.0005))
        # Realistic rollouts: A2C (5 steps, many environments) and PPO (128 steps).
        tests.append(self._test(5, 16384, gamma=0.99, p_done=0.01))
        tests.append(self._test(128, 2048, gamma=0.99, p_done=0.01))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(2048, 8192, gamma=0.99, p_done=0.002)
