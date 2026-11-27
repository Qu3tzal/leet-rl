from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec, compare


class _Batch:
    """Draws the correlated inputs of one test (behavior log-probs, current log-probs close to
    them, lengths, returns, padding garbage) in one go. The first input the runner materializes
    draws them all, with the RNG state the runner seeded for this test, so they are reproducible
    and change with every stress seed."""

    def __init__(self, sample):
        self.sample, self.cache = sample, {}

    def part(self, name, shape, dtype="float32"):
        return _Part(self, name, shape, dtype)


class _Part(TensorSpec):
    def __init__(self, batch, name, shape, dtype):
        super().__init__(shape, dtype)
        self.batch, self.name = batch, name

    def materialize(self, device):
        if not self.batch.cache:
            self.batch.cache = self.batch.sample(device)
        return self.batch.cache.pop(self.name)


def _row_sums(log_probs, behavior_log_probs, lengths):
    """float64 log-weights sum_{t < L} (log pi - log mu) and log-likelihoods sum_{t < L} log pi."""
    T = log_probs.shape[1]
    valid = torch.arange(T, device=log_probs.device)[None, :] < lengths[:, None].long()
    lp = log_probs.double()
    # Select, do not multiply: padding holds huge values, and inf * 0 = NaN.
    log_w = torch.where(valid, lp - behavior_log_probs.double(), 0.0).sum(dim=1)
    log_lik = torch.where(valid, lp, 0.0).sum(dim=1)
    return log_w, log_lik


class Challenge(ChallengeBase):
    name = "Importance-Weighted REINFORCE"
    tags = ["REINFORCE", "Policy Gradient"]
    # A weight's relative error is the absolute error of its log-weight (minus the max). The
    # reference works in float64; a float32 solution that sums the per-step log-ratios carries
    # an absolute error of a few 1e-5 at the tests' largest log-weights (|log w| ~ 150, where
    # one float32 ulp is already 1.5e-5), so weights get rtol 2e-4. atol only absorbs weights
    # that underflow float32 (e^-100 and below). Every targeted bug moves some weight by > 1%.
    weights_rtol = 2e-4
    weights_atol = 1e-12
    # ess = 1 / sum w^2 has twice the relative error of a typical weight.
    ess_rtol = 4e-4
    # The loss is a signed sum that can cancel, so its tolerance is relative to its scale
    # sum_n w_n |G_n S_n| (computed in float64 from the inputs), not to its value.
    loss_rtol = 2e-4

    def reference_impl(
        self,
        log_probs: torch.Tensor,
        behavior_log_probs: torch.Tensor,
        episode_returns: torch.Tensor,
        lengths: torch.Tensor,
        weights: torch.Tensor,
        ess: torch.Tensor,
        loss: torch.Tensor,
        N: int,
        T: int,
    ):
        assert log_probs.shape == behavior_log_probs.shape == (N, T)
        assert episode_returns.shape == lengths.shape == weights.shape == (N,)
        assert ess.shape == loss.shape == (1,)
        assert log_probs.dtype == behavior_log_probs.dtype == episode_returns.dtype == torch.float32
        assert weights.dtype == ess.dtype == loss.dtype == torch.float32
        assert lengths.dtype == torch.int32
        assert bool(((lengths >= 1) & (lengths <= T)).all())

        log_w, log_lik = _row_sums(log_probs, behavior_log_probs, lengths)
        # Self-normalized importance weights: softmax over the batch (it subtracts the max).
        w = torch.softmax(log_w, dim=0)
        weights.copy_(w)
        ess[0] = 1.0 / (w * w).sum()
        # REINFORCE surrogate with constant weights: its gradient is the weighted-IS estimate
        # sum_n w_n G_n grad log pi(tau_n).
        loss[0] = -(w * episode_returns.double() * log_lik).sum()

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "log_probs": ("float32*", "in"),
            "behavior_log_probs": ("float32*", "in"),
            "episode_returns": ("float32*", "in"),
            "lengths": ("int32*", "in"),
            "weights": ("float32*", "out"),
            "ess": ("float32*", "out"),
            "loss": ("float32*", "out"),
            "N": ("int", "in"),
            "T": ("int", "in"),
        }

    def check(self, test, got, expected) -> Optional[str]:
        error = compare(
            "weights", got["weights"], expected["weights"], self.weights_atol, self.weights_rtol
        )
        error = error or compare("ess", got["ess"], expected["ess"], 0.0, self.ess_rtol)
        if error:
            return error
        _, log_lik = _row_sums(test["log_probs"], test["behavior_log_probs"], test["lengths"])
        w = expected["weights"].double()
        scale = (w * (test["episode_returns"].double() * log_lik).abs()).sum().item()
        return compare("loss", got["loss"], expected["loss"], self.loss_rtol * scale + 1e-6, 0.0)

    # ------------------------------------------------------------------ tests
    def _test(
        self,
        N,
        T,
        lengths=None,
        min_length=1,
        max_length=None,
        drift=0.0,
        sigma=0.05,
        returns_mean=0.0,
        returns_std=1.0,
        garbage="huge",
        log_drift=None,
        explicit=None,
    ):
        """A batch of N episodes padded to T steps.

        Behavior log-probs are those of discrete actions, log U(0.02, 1). The current policy has
        drifted from the behavior one: log pi = log mu + drift + sigma * noise per step, so the
        log-weight of an episode of length L is about L * drift +- sigma * sqrt(L). `log_drift`
        (a [N] tensor builder) gives each episode its own drift. `lengths` is None (uniform in
        [min_length, max_length or T]), an int (all equal) or a list. Padding (t >= L) holds
        `garbage`: "huge" (|x| up to 3e38, both signs, so lp - mu overflows to inf), or
        "plausible" (values that look like real log-probs, so only the lengths tell padding
        apart). `explicit` = (log_probs, behavior_log_probs, returns, lengths) as lists."""

        def sample(device):
            if explicit is not None:
                lp, blp, G, L = explicit
                return {
                    "log_probs": torch.tensor(lp, device=device, dtype=torch.float32),
                    "behavior_log_probs": torch.tensor(blp, device=device, dtype=torch.float32),
                    "episode_returns": torch.tensor(G, device=device, dtype=torch.float32),
                    "lengths": torch.tensor(L, device=device, dtype=torch.int32),
                }
            if lengths is None:
                high = (max_length or T) + 1
                L = torch.randint(min_length, high, (N,), device=device, dtype=torch.int32)
            elif isinstance(lengths, int):
                L = torch.full((N,), lengths, device=device, dtype=torch.int32)
            else:
                L = torch.tensor(lengths, device=device, dtype=torch.int32)
            blp = torch.rand(N, T, device=device).mul_(0.98).add_(0.02).log_()
            step_drift = drift if log_drift is None else log_drift(N, device)[:, None]
            lp = blp + step_drift + sigma * torch.randn(N, T, device=device)
            G = returns_mean + returns_std * torch.randn(N, device=device)
            pad = torch.arange(T, device=device)[None, :] >= L[:, None]
            for x in (lp, blp):
                if garbage == "huge":
                    junk = torch.rand(N, T, device=device).mul_(2.0).sub_(1.0).mul_(3e38)
                else:
                    junk = torch.rand(N, T, device=device).mul_(0.98).add_(0.02).log_()
                torch.where(pad, junk, x, out=x)
            return {"log_probs": lp, "behavior_log_probs": blp, "episode_returns": G, "lengths": L}

        batch = _Batch(sample)
        return {
            "log_probs": batch.part("log_probs", (N, T)),
            "behavior_log_probs": batch.part("behavior_log_probs", (N, T)),
            "episode_returns": batch.part("episode_returns", (N,)),
            "lengths": batch.part("lengths", (N,), "int32"),
            "weights": Empty((N,)),
            "ess": Empty((1,)),
            "loss": Empty((1,)),
            "N": N,
            "T": T,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        big = 1e30  # padding garbage
        lp = [[-0.5, -1.0, -0.25, -2.0], [-1.5, -0.5, big, -big], [-0.25, -big, big, big]]
        blp = [[-1.0, -1.0, -0.5, -1.5], [-0.5, -1.0, -big, big], [-1.25, big, -big, big]]
        return self._test(3, 4, explicit=(lp, blp, [1.0, -2.0, 0.5], [4, 2, 1]))

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked with a separate float64 NumPy script: log w = [0.25, -0.5, 1.0],
        # weights = [0.2786007, 0.1316016, 0.5897977], ess = 2.2583629, loss = 0.5920707.
        tests.append(self.generate_example_test())
        # The smallest batch: one episode of one step. weights = [1], ess = 1, loss = -G log pi.
        tests.append(self._test(1, 1, explicit=([[-0.7]], [[-0.2]], [3.0], [1])))
        # N = 1: a single episode always gets weight 1, whatever its log-weight.
        tests.append(self._test(1, 300, lengths=[217], drift=0.3))
        # Identical policies (sigma = 0): every log-weight is exactly 0, so weights = 1/N and
        # ess = N, even though the padding garbage differs between the two inputs.
        tests.append(self._test(1000, 64, sigma=0.0))
        # L = 1 everywhere: only column 0 counts; the other 32 columns are garbage.
        tests.append(self._test(777, 33, lengths=1, sigma=0.5))
        # Two dominant episodes with log-weights ~ +150 and ~ +149 (weights ~ 0.73 and 0.27):
        # exp(150) overflows float32, so a softmax without the max subtracted gives inf / inf.
        tests.append(self._test(500, 300, lengths=300, sigma=0.01, log_drift=self._two_dominant))
        # Every episode is far less likely under the current policy: log-weights ~ -128 +- 2,
        # where exp underflows float32 to 0 and the naive ratio is 0 / 0. N = 999 leaves a tail
        # in any power-of-two block of episodes: a masked lane that loads log w = 0 instead of
        # -inf outweighs every real episode by e^128.
        tests.append(self._test(999, 256, lengths=256, drift=-0.5, sigma=0.1))
        # The largest log-weight is in the last episodes (drift ramps up with n): catches an
        # online softmax that does not rescale its running sums when the max increases, and
        # normalization over one block instead of the whole batch.
        tests.append(self._test(4099, 64, lengths=64, sigma=0.1, log_drift=self._ramp))
        # Mostly padding, filled with +-3e38: lp - mu overflows to inf there, and multiplying
        # by a 0/1 mask instead of selecting gives inf * 0 = NaN. Also catches t <= L.
        tests.append(self._test(300, 1024, max_length=100, sigma=0.2, drift=0.01))
        # Padding that looks like real log-probs: only `lengths` says where episodes end.
        tests.append(self._test(256, 200, garbage="plausible", sigma=0.1))
        # All returns zero, then all negative: the loss is 0, then has the opposite sign.
        tests.append(self._test(100, 50, returns_mean=0.0, returns_std=0.0))
        tests.append(self._test(129, 77, returns_mean=-5.0, returns_std=1.0, sigma=0.1))
        # No padding at all (every L = T), non-power-of-two sizes.
        tests.append(self._test(333, 257, lengths=257))
        # Long episodes: several column blocks per row, sums over ~4,000 steps.
        tests.append(self._test(64, 4096, min_length=3900, sigma=0.02))
        # Short (1-5 steps) and full-length episodes alternate, so every aligned block of rows
        # holds both: catches a tiled kernel that loops to its block's shortest or first episode
        # instead of its longest, for any column tile narrower than T.
        T = 4096
        mixed = [1 + n % 5 if n % 2 == 0 else T - n % 7 for n in range(203)]
        tests.append(self._test(203, T, lengths=mixed, sigma=0.02))
        # A realistic batch: CartPole-like positive returns, lengths from 1 to T.
        tests.append(self._test(1024, 500, returns_mean=100.0, returns_std=30.0))
        return tests

    @staticmethod
    def _two_dominant(N, device):
        # Per-step drift 0.5 over 300 steps for episode 123, slightly less for 321, 0 elsewhere.
        d = torch.zeros(N, device=device)
        d[123], d[321] = 0.5, 0.5 - 1.0 / 300
        return d

    @staticmethod
    def _ramp(N, device):
        # Per-step drift from -0.3 to +0.3 over 64 steps: log-weights from ~ -19 to ~ +19.
        return torch.linspace(-0.3, 0.3, N, device=device)

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(32768, 1000)
