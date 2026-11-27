from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, Normal, TensorSpec

MAX_EPISODE = 16384  # longest allowed episode (see the exactness argument in challenge.html)


class Lazy(TensorSpec):
    """A constrained random input built by `make(device)` when the test is materialized, i.e.
    after the runner has seeded the RNG, so these tests are reproducible like the lazy specs."""

    def __init__(self, make, shape, dtype):
        super().__init__(shape, dtype)
        self.make = make

    def materialize(self, device):
        return self.make(device)


def grid_rewards(T, low, high, step=1 / 64):
    """Rewards that are random multiples of `step` (itself a multiple of 1/64) in [low, high]."""

    def make(device):
        k = torch.randint(round(low / step), round(high / step) + 1, (T,), device=device)
        return k.float() * step

    return Lazy(make, (T,), "float32")


def episode_dones(T, sample_lengths):
    """Dones of consecutive episodes with lengths drawn by `sample_lengths(n, device)`; the
    episode running at the end of the buffer is cut there (dones[T - 1] = 1)."""

    def make(device):
        lengths = sample_lengths(max(64, T // 256), device)
        while int(lengths.sum()) < T:
            lengths = torch.cat([lengths, sample_lengths(lengths.numel(), device)])
        ends = torch.cumsum(lengths, 0) - 1
        dones = torch.zeros(T, dtype=torch.uint8, device=device)
        dones[ends[ends < T]] = 1
        dones[T - 1] = 1
        return dones

    return Lazy(make, (T,), "uint8")


def uniform_lengths(low, high):
    return lambda n, device: torch.randint(low, high + 1, (n,), device=device)


def mixed_lengths(n, device):
    """2% of the episodes are 5,000 to 16,384 steps long, the others 1 to 4 steps."""
    long = torch.randint(5000, MAX_EPISODE + 1, (n,), device=device)
    short = torch.randint(1, 5, (n,), device=device)
    return torch.where(torch.rand(n, device=device) < 0.02, long, short)


def d4rl_lengths(n, device):
    """Like a D4RL locomotion dataset: most episodes hit the 1,000-step time limit, the others
    terminate early (the agent fell)."""
    early = torch.randint(10, 1000, (n,), device=device)
    return torch.where(torch.rand(n, device=device) < 0.6, 1000, early)


def exact_episode_dones(T, E):
    """Exactly E episodes of random lengths: E - 1 distinct random cut points."""

    def make(device):
        dones = torch.zeros(T, dtype=torch.uint8, device=device)
        dones[torch.randperm(T - 1, device=device)[: E - 1]] = 1
        dones[T - 1] = 1
        return dones

    return Lazy(make, (T,), "uint8")


class Challenge(ChallengeBase):
    name = "Filtered Behavior Cloning"
    tags = ["Behavior Cloning", "Offline RL"]
    # keep is 0/1, so any tolerance below 1 compares it exactly. The loss is a mean of up to 2^24
    # log-probabilities: the reference sums in float64, and a float32 tree or blocked reduction
    # (with float32 atomics between blocks) stays within ~1e-5 relative; 1e-4 leaves margin.
    # Leaving out or adding a single transition changes the loss far more in the small tests.
    atol = 1e-5
    rtol = 1e-4

    def reference_impl(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        log_probs: torch.Tensor,
        keep: torch.Tensor,
        loss: torch.Tensor,
        percent: float,
        T: int,
    ):
        for t in (rewards, dones, log_probs, keep):
            assert t.shape == (T,)
        assert loss.shape == (1,)
        assert rewards.dtype == log_probs.dtype == loss.dtype == torch.float32
        assert dones.dtype == keep.dtype == torch.uint8
        assert 0 < percent <= 100 and abs(percent * 100 - round(percent * 100)) < 1e-6
        assert dones[T - 1].item() == 1

        # Episode e covers the transitions ends[e - 1] + 1 ... ends[e].
        ends = torch.nonzero(dones).squeeze(1)
        E = ends.numel()
        lengths = torch.diff(ends, prepend=ends.new_full((1,), -1))
        # Undiscounted returns: differences of a float64 prefix sum, taken at the episode ends.
        # Every prefix is a multiple of 1/64 below 2^28 in magnitude, so all of this is exact.
        prefix = torch.cumsum(rewards.double(), 0)[ends]
        returns = torch.diff(prefix, prepend=prefix.new_zeros(1))
        # Highest return first; the stable sort keeps tied episodes in their original order.
        order = torch.sort(returns, descending=True, stable=True).indices
        # K = ceil(percent * E / 100), in exact integer arithmetic (percent has two decimals).
        bp = round(percent * 100)
        K = (bp * E + 9999) // 10000
        kept_episode = torch.zeros(E, dtype=torch.bool, device=rewards.device)
        kept_episode[order[:K]] = True
        kept = torch.repeat_interleave(kept_episode, lengths, output_size=T)
        keep.copy_(kept)
        loss[0] = -log_probs.double()[kept].mean()

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "log_probs": ("float32*", "in"),
            "keep": ("uint8*", "out"),
            "loss": ("float32*", "out"),
            "percent": ("float", "in"),
            "T": ("int", "in"),
        }

    def _test(self, T, percent, rewards, dones, log_probs=None):
        def given(x, dtype):
            return torch.tensor(x, device=self.device, dtype=dtype)

        if isinstance(rewards, list):
            rewards = given(rewards, torch.float32)
        if isinstance(dones, list):
            dones = given(dones, torch.uint8)
        if log_probs is None:
            log_probs = Normal((T,), mean=-1.0, std=1.0)
        elif isinstance(log_probs, list):
            log_probs = given(log_probs, torch.float32)
        return {
            "rewards": rewards,
            "dones": dones,
            "log_probs": log_probs,
            "keep": Empty((T,), "uint8"),
            "loss": Empty((1,)),
            "percent": percent,
            "T": T,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            10,
            50.0,
            rewards=[1.0, 0.5, 2.0, 0.25, 0.25, 1.0, 1.0, 2.0, -0.5, 0.0],
            dones=[0, 1, 1, 0, 0, 1, 0, 1, 0, 1],
            log_probs=[-0.9, -1.2, -0.4, -2.3, -1.7, -0.8, -1.1, -0.6, -2.5, -1.4],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example: returns [1.5, 2, 1.5, 3, -0.5], K = ceil(2.5) = 3, episode 0 wins
        # the tie with episode 2, keep = [1,1,1,0,0,0,1,1,0,0], loss = 4.2 / 5 = 0.84.
        tests.append(self.generate_example_test())
        # One transition: one episode, which K >= 1 always keeps (floor(0.01% of 1) would be 0).
        tests.append(self._test(1, 0.01, rewards=[-3.5], dones=[1], log_probs=[-0.75]))
        # A single episode of the longest allowed length: everything is kept.
        T = MAX_EPISODE
        tests.append(self._test(T, 1.0, grid_rewards(T, -16, 16), self._single_episode(T)))
        # Every episode has length 1, E = 900. 27% of 900 is exactly 243, but in floating point
        # 27 / 100 * 900 = 243.00000000000003 (float64, and also in float32): ceil gives 244.
        # Rewards on a coarse grid around zero: negative returns and many ties.
        tests.append(self._test(900, 27.0, grid_rewards(900, -1, 1, 1 / 16), self._ones(900)))
        # Random lengths, exactly E = 875 episodes: K = 8.8% of 875 = 77 exactly, which all
        # three float64 orderings (p / 100 * E, p * E / 100, p * 0.01 * E) round up to 78.
        tests.append(
            self._test(5000, 8.8, grid_rewards(5000, -2, 4), exact_episode_dones(5000, 875))
        )
        # Exactly E = 625: K = 17.12% of 625 = 107, which float32 rounds up whatever the order.
        tests.append(
            self._test(20000, 17.12, grid_rewards(20000, -2, 4), exact_episode_dones(20000, 625))
        )
        # Exactly E = 10,000 length-1 episodes, so K = b and one basis point off changes keep.
        # Catches truncating b instead of rounding it: 4.6 * 100 = 459.99999999999994 in float64,
        # and with the float32 percent that a CUDA solve receives, 4.7f * 100.0f = 469.99997f.
        for percent in (4.6, 4.7):
            tests.append(self._test(10000, percent, grid_rewards(10000, -4, 4), self._ones(10000)))
        # A tiny percent keeps exactly one episode (E is about 500, K = ceil(0.05) = 1).
        T = 50000
        tests.append(
            self._test(T, 0.01, grid_rewards(T, -1, 3), episode_dones(T, uniform_lengths(1, 199)))
        )
        # percent = 100 is plain behavior cloning: every transition is kept.
        T = 30000
        tests.append(
            self._test(T, 100.0, grid_rewards(T, -1, 3), episode_dones(T, uniform_lengths(1, 300)))
        )
        # All rewards zero: every return ties, so the first K episodes (in buffer order) are kept.
        # Catches tie-breaking toward the later episode and unstable sorts / top-k.
        T = 4000
        zeros = torch.zeros(T, device=self.device)
        tests.append(self._test(T, 30.0, zeros, episode_dones(T, uniform_lengths(1, 40))))
        # Returns in {0, ..., 4}: the cut falls inside a large group of tied episodes. Catches
        # "keep every episode whose return is >= the K-th largest", which keeps the whole group.
        T = 6000
        tests.append(
            self._test(T, 45.0, grid_rewards(T, 0, 1, 1.0), episode_dones(T, uniform_lengths(1, 4)))
        )
        # All returns negative: catches sorting keys that mishandle the sign (raw float bits).
        T = 8000
        tests.append(
            self._test(
                T, 20.0, grid_rewards(T, -16, -1 / 64), episode_dones(T, uniform_lengths(1, 64))
            )
        )
        # Very long and very short episodes mixed (1 to 4 steps, or 5,000 to 16,384): episodes
        # span many thread blocks and many episodes share one block. Zero-mean rewards put long
        # and short episodes on both sides of the cut.
        T = 120000
        tests.append(self._test(T, 50.0, grid_rewards(T, -2, 2), episode_dones(T, mixed_lengths)))
        # Four episodes of reward 16 at the longest length (returns of exactly 2^18, the largest
        # allowed), then ~3,000 short episodes whose returns differ by multiples of 1/64. Each
        # episode's return is exact in float32, but a float32 prefix sum over the whole buffer
        # passes 2^20 (spacing 1/8) and its differences scramble the ranking of the short ones.
        n_long, T = 4 * MAX_EPISODE, 4 * MAX_EPISODE + 12000
        tests.append(self._test(T, 50.0, *self._prefix_trap(n_long, T)))
        # E = 262,144 episodes of length 1 at 99.99%: bp * E = 9,999 * 262,144 overflows int32.
        T = 262144
        tests.append(self._test(T, 99.99, grid_rewards(T, -4, 4), self._ones(T)))
        # The same E with the cut in the middle of a tied group (~2,000 episodes per return
        # level). Catches float tie-breakers such as G - 1e-6 * e: the index penalty reaches 0.26,
        # far more than the 1/64 between return levels, so late episodes sink below earlier
        # episodes with lower returns. (At 99.99% that happens to drop the right episodes.)
        tests.append(self._test(T, 50.0, grid_rewards(T, -1, 1), self._ones(T)))
        # A D4RL-sized dataset: 1M transitions, episodes cut at the 1,000-step limit or earlier.
        T = 1000000
        tests.append(self._test(T, 10.0, grid_rewards(T, -1, 4), episode_dones(T, d4rl_lengths)))
        return tests

    def _ones(self, T):
        return torch.ones(T, dtype=torch.uint8, device=self.device)

    def _single_episode(self, T):
        dones = torch.zeros(T, dtype=torch.uint8, device=self.device)
        dones[T - 1] = 1
        return dones

    def _prefix_trap(self, n_long, T):
        def make_rewards(device):
            small = torch.randint(0, 9, (T - n_long,), device=device).float() / 64
            return torch.cat([torch.full((n_long,), 16.0, device=device), small])

        def make_dones(device):
            long = torch.zeros(n_long, dtype=torch.uint8, device=device)
            long[MAX_EPISODE - 1 :: MAX_EPISODE] = 1
            short = episode_dones(T - n_long, uniform_lengths(1, 7)).materialize(device)
            return torch.cat([long, short])

        return Lazy(make_rewards, (T,), "float32"), Lazy(make_dones, (T,), "uint8")

    def generate_performance_test(self) -> Dict[str, Any]:
        # 16,777,216 transitions in about 16,384 episodes of 1 to 2,047 steps; keep the top 10%.
        T = 16777216
        return self._test(
            T, 10.0, grid_rewards(T, -1, 3), episode_dones(T, uniform_lengths(1, 2047))
        )
