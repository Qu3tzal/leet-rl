from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from core.challenge_base import ChallengeBase, Empty, TensorSpec


class _Episodes:
    """One padded batch of complete episodes, drawn when the runner materializes the test (after it
    has seeded the RNG), so that the four input tensors agree on the episode lengths.

    Valid steps (t < lengths[n]) get rewards ~ Normal(reward_mean, reward_std) (or small
    integers), values ~ Normal(value_mean, value_std) and log-probabilities
    log sigmoid(r - V + z), z ~ N(0, 1): always <= 0, and correlated with the advantage, so that
    policy_loss is O(0.1-1) and a wrong normalization changes it by much more than the tolerance.
    The padding (t >= lengths[n]) holds huge finite garbage, +-1e20 to 1e30 with random signs: its
    square overflows to inf, so a solution that multiplies it by a zero mask instead of selecting
    it gets NaN. The draw is cached, so every input of one materialized test sees the same batch."""

    def __init__(
        self,
        N,
        T,
        lengths=None,
        min_len=1,
        rewards=None,
        values=None,
        log_probs=None,
        reward_mean=0.0,
        reward_std=1.0,
        integer_rewards=False,
        value_mean=0.0,
        value_std=3.0,
        advantage=None,
        garbage=True,
    ):
        self.N, self.T = N, T
        self.lengths, self.min_len = lengths, min_len
        self.given = {"rewards": rewards, "values": values, "log_probs": log_probs}
        self.reward_mean, self.reward_std, self.integer_rewards = (
            reward_mean,
            reward_std,
            integer_rewards,
        )
        self.value_mean, self.value_std = value_mean, value_std
        self.advantage, self.garbage = advantage, garbage
        self._drawn = None

    def get(self, device):
        if self._drawn is None:
            self._drawn = self._draw(device)
        return self._drawn

    def _draw(self, device):
        N, T = self.N, self.T
        if self.lengths is None:
            lengths = torch.randint(self.min_len, T + 1, (N,), device=device, dtype=torch.int32)
        else:
            lengths = torch.tensor(self.lengths, device=device, dtype=torch.int32)
        valid = torch.arange(T, device=device)[None, :] < lengths[:, None]
        out = {"lengths": lengths}
        for k, v in self.given.items():
            if v is not None:
                out[k] = torch.tensor(v, device=device, dtype=torch.float32)
        if "rewards" not in out:
            if self.integer_rewards:
                out["rewards"] = torch.randint(-3, 4, (N, T), device=device).float()
            else:
                out["rewards"] = torch.empty(N, T, device=device).normal_(
                    self.reward_mean, self.reward_std
                )
        if "values" not in out:
            if self.advantage is not None:
                # values = (undiscounted return) - advantage, for gamma = 1 with integer rewards:
                # every return is a small integer, so any float32 method computes it exactly and
                # every advantage is exactly `advantage` (std = 0 exactly, not up to rounding).
                r = torch.where(valid, out["rewards"].double(), 0.0)
                G = r.flip(1).cumsum(1).flip(1)
                out["values"] = (G - self.advantage).float()
            else:
                out["values"] = torch.empty(N, T, device=device).normal_(
                    self.value_mean, self.value_std
                )
        if "log_probs" not in out:
            z = torch.randn(N, T, device=device)
            out["log_probs"] = F.logsigmoid(out["rewards"] - out["values"] + z)
        if self.garbage:
            for k in ("rewards", "values", "log_probs"):
                magnitude = torch.pow(10.0, torch.empty(N, T, device=device).uniform_(20.0, 30.0))
                sign = torch.randint(0, 2, (N, T), device=device).float().mul_(2).sub_(1)
                out[k] = torch.where(valid, out[k], magnitude * sign)
        return out


class _Field(TensorSpec):
    """One tensor of an _Episodes batch."""

    def __init__(self, episodes, key, shape, dtype="float32"):
        super().__init__(shape, dtype)
        self.episodes, self.key = episodes, key

    def materialize(self, device):
        return self.episodes.get(device)[self.key]


class Challenge(ChallengeBase):
    name = "REINFORCE with Baseline"
    tags = ["REINFORCE", "Policy Gradient"]
    # The reference accumulates in float64. A float32 backward scan over an effective horizon of
    # 1 / (1 - gamma) <= 100 steps (or T <= 256 when gamma is closer to 1) of O(1) rewards has
    # errors around 1e-6, and the losses are means of O(1) terms over up to 2^25 steps, whose
    # float32 tree reductions are accurate to ~1e-6 as well. 1e-4 leaves a wide margin, yet is
    # far below what a wrong mask, a sample std or a misplaced eps changes (>= 4e-3, see tests).
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
        lengths: torch.Tensor,
        returns: torch.Tensor,
        policy_loss: torch.Tensor,
        value_loss: torch.Tensor,
        gamma: float,
        eps: float,
        N: int,
        T: int,
    ):
        for x in (rewards, values, log_probs, returns):
            assert x.shape == (N, T) and x.dtype == torch.float32
        assert lengths.shape == (N,) and lengths.dtype == torch.int32
        assert policy_loss.shape == (1,) and value_loss.shape == (1,)
        assert policy_loss.dtype == value_loss.dtype == torch.float32

        steps = torch.arange(T, device=rewards.device)
        valid = steps[None, :] < lengths[:, None]  # [N, T]: True on the episode's own steps
        # Select (never multiply) so that the padding garbage cannot leak in.
        r = torch.where(valid, rewards.double(), 0.0)

        # Returns-to-go, one backward pass over time for all episodes at once. Episodes are
        # complete, so nothing is bootstrapped: G = 0 after the last step, and the zeroed padding
        # keeps it 0 until the walk reaches t = L_n - 1.
        G = torch.zeros(N, T, dtype=torch.float64, device=rewards.device)
        running = torch.zeros(N, dtype=torch.float64, device=rewards.device)
        for t in reversed(range(T)):
            running = r[:, t] + gamma * running
            G[:, t] = running
        returns.copy_(G)

        # Statistics over the K = sum(lengths) valid steps of the whole batch.
        A = (G - values.double())[valid]
        lp = log_probs.double()[valid]
        mean = A.mean()
        std = A.std(correction=0)  # population std: divide by K, not K - 1
        A_hat = (A - mean) / (std + eps)  # a constant: no gradient flows through it
        policy_loss[0] = -(lp * A_hat).mean()
        value_loss[0] = (A * A).mean()

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "values": ("float32*", "in"),
            "log_probs": ("float32*", "in"),
            "lengths": ("int32*", "in"),
            "returns": ("float32*", "out"),
            "policy_loss": ("float32*", "out"),
            "value_loss": ("float32*", "out"),
            "gamma": ("float", "in"),
            "eps": ("float", "in"),
            "N": ("int", "in"),
            "T": ("int", "in"),
        }

    def _test(self, N, T, gamma=0.99, eps=1e-8, **episodes):
        batch = _Episodes(N, T, **episodes)
        return {
            "rewards": _Field(batch, "rewards", (N, T)),
            "values": _Field(batch, "values", (N, T)),
            "log_probs": _Field(batch, "log_probs", (N, T)),
            "lengths": _Field(batch, "lengths", (N,), "int32"),
            "returns": Empty((N, T)),
            "policy_loss": Empty((1,)),
            "value_loss": Empty((1,)),
            "gamma": gamma,
            "eps": eps,
            "N": N,
            "T": T,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        # The padding holds 100.0 here, to be readable; the other tests use huge garbage.
        return self._test(
            2,
            5,
            gamma=0.5,
            lengths=[3, 5],
            rewards=[[1.0, 0.0, 2.0, 100.0, 100.0], [0.0, 1.0, 0.0, 1.0, 2.0]],
            values=[[-1.0, 1.5, 2.5, 100.0, 100.0], [0.25, 1.0, -0.5, 2.5, 1.5]],
            log_probs=[[-1.0, -0.5, -2.0, 100.0, 100.0], [-0.25, -1.0, -0.5, -1.5, -0.75]],
            garbage=False,
        )

    def _constant_advantage_case(self):
        # gamma = 0.5 with small integer rewards: every return is a short dyadic fraction, exact in
        # float32 whatever the summation order, and values = returns - 0.75 makes every advantage
        # exactly 0.75. Then std = 0, A_hat = 0 / (0 + eps) = 0, policy_loss = 0 and
        # value_loss = 0.5625. Without eps, A_hat is 0 / 0 = NaN, or +-1 if the float32 mean is
        # off by an ulp. eps = 0.1 rather than 1e-8: a mean that is off by one ulp (sum * (1 / K),
        # or an approximate division) leaves A - mean ~ 1e-7, and A_hat = 1e-7 / (1e-7 + 1e-8)
        # would be O(1) for any float32 solution; 1e-7 / 0.1 is far below the tolerance.
        lengths = [6, 1, 4]
        rewards = [[1, -2, 3, 0, 1, 2], [3, 0, 0, 0, 0, 0], [-1, 1, -1, 2, 0, 0]]
        values = [[0.0] * 6 for _ in lengths]
        for n, L in enumerate(lengths):
            g = 0.0
            for t in reversed(range(L)):
                g = rewards[n][t] + 0.5 * g
                values[n][t] = g - 0.75
        log_probs = [[-0.5, -1.0, -2.0, -0.25, -1.5, -3.0]] * 3
        return self._test(
            3,
            6,
            gamma=0.5,
            eps=0.1,
            lengths=lengths,
            rewards=[[float(x) for x in row] for row in rewards],
            values=values,
            log_probs=log_probs,
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked against a separate float64 NumPy script: returns [[1.5, 1, 2, 0, 0],
        # [0.75, 1.5, 1, 2, 2]], policy_loss = -0.1875 / (1 + 1e-8), value_loss = 1.25.
        # With the sample std (K - 1) policy_loss would be -0.1754: K = 8 is small enough to tell.
        tests.append(self.generate_example_test())
        # One step of one episode: K = 1, so std = 0 and policy_loss = 0; value_loss = (r - V)^2.
        tests.append(self._test(1, 1, lengths=[1], rewards=[[2.0]], values=[[0.5]]))
        # N = 1: a single long episode, then a single episode followed by padding.
        tests.append(self._test(1, 1000, lengths=[1000]))
        tests.append(self._test(1, 777, lengths=[300], gamma=0.95))
        # Every episode is one step long: returns = rewards at t = 0 and 0 everywhere else, and
        # nothing may flow back from the (huge) padding.
        tests.append(self._test(200, 9, lengths=[1] * 200))
        # All rows full, no padding at all.
        tests.append(self._test(64, 100, min_len=100, gamma=0.97))
        # gamma = 0: returns are the rewards themselves (0^0 = 1).
        tests.append(self._test(100, 50, gamma=0.0))
        # gamma = 1: undiscounted rewards-to-go.
        tests.append(self._test(50, 200, gamma=1.0))
        # Constant advantages (std = 0): eps keeps A_hat = 0 / eps = 0 instead of NaN.
        tests.append(self._constant_advantage_case())
        # A perfect critic, V = G exactly (gamma = 1, integer rewards): every advantage is exactly
        # 0, so even a float32 mean is exact and eps = 1e-8 is safe. Without eps: 0 / 0 = NaN.
        tests.append(self._test(100, 200, gamma=1.0, integer_rewards=True, advantage=0.0))
        # All zeros on the valid steps: again std = 0, and both losses are 0.
        tests.append(
            self._test(
                16,
                16,
                rewards=[[0.0] * 16] * 16,
                values=[[0.0] * 16] * 16,
                log_probs=[[0.0] * 16] * 16,
            )
        )
        # Negative rewards and a pessimistic-looking critic: |mean(A)| several times std(A).
        tests.append(
            self._test(128, 64, gamma=0.95, reward_mean=-2.0, value_mean=5.0, value_std=3.0)
        )
        # eps = 0.5 with std(A) ~ 0.7: catches sqrt(var + eps) or max(std, eps) instead of
        # std + eps (policy_loss changes by ~20%).
        tests.append(self._test(40, 30, eps=0.5, gamma=0.9, reward_std=0.3, value_std=0.5))
        # Many short episodes, odd sizes.
        tests.append(self._test(1000, 33, gamma=0.9))
        # More episodes than one block has threads, and not a multiple of 1,024: catches a merge
        # of the per-episode statistics that covers only the first block's worth of episodes (one
        # episode per thread, no grid-stride loop), which every smaller test would let through.
        # The lengths grow from 1 to 10 with the episode index, so any prefix of the batch has
        # clearly different statistics (policy_loss moves by ~1e-2, not by sampling noise).
        N = 5000
        tests.append(self._test(N, 10, gamma=0.9, lengths=[1 + 9 * n // (N - 1) for n in range(N)]))
        # Block tails: T just above a power of two, and the largest T.
        tests.append(self._test(7, 1025, gamma=0.98))
        tests.append(self._test(5, 4096, gamma=0.99, min_len=3000))
        # Long episodes with gamma = 0.8: rejects the "suffix cumsum of gamma^k r_k, divided by
        # gamma^t" shortcut, since gamma^t underflows float32 (to denormals, then 0) past t ~ 400.
        tests.append(self._test(64, 1000, gamma=0.8, min_len=500))
        # A realistic batch, like the performance test.
        tests.append(self._test(512, 1000, gamma=0.99))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(16384, 1000, gamma=0.99)
