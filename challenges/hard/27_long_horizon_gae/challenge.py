from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Constant, Empty, Normal, TensorSpec

# Values that final_values holds where it must be ignored: whatever a solution does with them
# there (multiply by a zero mask, add, compare) turns into a visibly wrong answer.
GARBAGE = [float("nan"), float("inf"), float("-inf"), 3.0e38, -1.0e30]


class _Flags(Bernoulli):
    """Random 0/1 flags that remember the tensor they produced, so that final_values can be built
    to match them. The runner materializes a test's inputs in order, flags first."""

    def materialize(self, device):
        self.last = super().materialize(device)
        return self.last


class _FinalValues(TensorSpec):
    """V(final observation) ~ Normal(0, std) where truncated = 1, garbage everywhere else."""

    def __init__(self, truncated, shape, std=1.0):
        super().__init__(shape)
        self.truncated, self.std = truncated, std

    def materialize(self, device):
        mask = self.truncated
        if isinstance(mask, _Flags):
            mask = mask.__dict__.pop("last")  # set by the truncated spec just before
        valid = torch.empty(self.shape, device=device).normal_(0.0, self.std)
        idx = torch.arange(mask.numel(), device=device).reshape(self.shape) % len(GARBAGE)
        garbage = torch.tensor(GARBAGE, device=device)[idx]
        return torch.where(mask.bool(), valid, garbage)


class Challenge(ChallengeBase):
    name = "Long-Horizon GAE"
    tags = ["PPO", "Actor-Critic"]
    # The reference scans in float64. A float32 solution, sequential or tree-ordered, makes
    # rounding errors of ~1e-7 relative per step that decay with gamma * lam <= 0.99 (an
    # effective horizon of <= 100 steps), so they do not grow with T. The largest error is
    # systematic: gamma * lam itself is rounded to float32 (relative error up to ~4e-8), and
    # that shifts A_t by about 4e-8 * sum_k k (gamma lam)^k delta_{t+k}, which grows like
    # (1 - gamma lam)^-1.5. At gamma * lam = 0.989, measured over 120 seeds of the three tests
    # that use it, sequential, chunked and tree-ordered float32 scans reach 0.25-0.59 of this
    # tolerance (on elements where A is near 0); every other test stays below 0.04. Each bug
    # the tests target is off by 1e-3 or more on at least one test.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        final_values: torch.Tensor,
        last_values: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        gamma: float,
        lam: float,
        T: int,
        N: int,
    ):
        for t in (rewards, values, terminated, truncated, final_values, advantages, returns):
            assert t.shape == (T, N)
        assert last_values.shape == (N,)
        for t in (rewards, values, final_values, last_values, advantages, returns):
            assert t.dtype == torch.float32
        assert terminated.dtype == truncated.dtype == torch.uint8

        term, trunc = terminated.bool(), truncated.bool()
        v = values.double()
        # V'_t, the value of the state that follows step t: the next row, last_values after the
        # final row, the true final observation where the episode was truncated (torch.where
        # never reads final_values elsewhere, even when it is NaN), and 0 where it terminated.
        next_v = torch.cat([v[1:], last_values.double()[None]])
        next_v = torch.where(trunc, final_values.double(), next_v)
        next_v = torch.where(term, 0.0, next_v)
        # Step t is the affine map x -> d_t + c_t * x, and A_t applies the maps of steps
        # t, t+1, ..., T-1 to A_T = 0. Either flag cuts the carry.
        d = rewards.double() + gamma * next_v - v
        c = (~(term | trunc)).double() * (gamma * lam)
        # Hillis-Steele scan: after the pass with offset k, (c_t, d_t) is the composition of the
        # maps of steps t .. min(t + 2k - 1, T - 1); composing a map with the one after it is
        # (c1, d1) o (c2, d2) = (c1 * c2, d1 + c1 * d2). After ceil(log2 T) passes every d_t
        # covers t .. T - 1, so d_t = A_t. The right-hand sides are evaluated before the slices
        # are overwritten, so every pass reads the previous pass's values.
        k = 1
        while k < T:
            d[:-k] = d[:-k] + c[:-k] * d[k:]
            c[:-k] = c[:-k] * c[k:]
            k *= 2
        advantages.copy_(d)
        returns.copy_(d + v)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "values": ("float32*", "in"),
            "terminated": ("uint8*", "in"),
            "truncated": ("uint8*", "in"),
            "final_values": ("float32*", "in"),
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
        gamma=0.999,
        lam=0.95,
        p_term=1e-3,
        p_trunc=1e-3,
        rewards=None,
        values=None,
        terminated=None,
        truncated=None,
        final_values=None,
        last_values=None,
        fv_std=1.0,
    ):
        """Inputs left as None are random. Given ones may be lists, tensors or lazy specs."""

        def given(x, dtype=torch.float32):
            if isinstance(x, list):
                return torch.tensor(x, device=self.device, dtype=dtype)
            return x

        terminated = (
            _Flags((T, N), p_term) if terminated is None else given(terminated, torch.uint8)
        )
        truncated = _Flags((T, N), p_trunc) if truncated is None else given(truncated, torch.uint8)
        if final_values is None:
            final_values = _FinalValues(truncated, (T, N), fv_std)
        return {
            "rewards": Normal((T, N)) if rewards is None else given(rewards),
            "values": Normal((T, N)) if values is None else given(values),
            "terminated": terminated,
            "truncated": truncated,
            "final_values": given(final_values),
            "last_values": Normal((N,)) if last_values is None else given(last_values),
            "advantages": Empty((T, N)),
            "returns": Empty((T, N)),
            "gamma": gamma,
            "lam": lam,
            "T": T,
            "N": N,
        }

    def _no_flags(self, T, N):
        return torch.zeros((T, N), dtype=torch.uint8, device=self.device)

    def _periodic_flags(self, T, rules):
        """A [T, len(rules)] uint8 tensor: column n is 1 where t % period == phase for one of the
        (period, phase) pairs in rules[n]."""
        t = torch.arange(T, device=self.device)
        cols = [torch.zeros(T, dtype=torch.bool, device=self.device) for _ in rules]
        for n, pairs in enumerate(rules):
            for period, phase in pairs:
                cols[n] |= t % period == phase
        return torch.stack(cols, dim=1).to(torch.uint8)

    def generate_example_test(self) -> Dict[str, Any]:
        nan = float("nan")
        return self._test(
            4,
            2,
            gamma=0.5,
            lam=0.5,
            rewards=[[1.0, 2.0], [2.0, 0.0], [0.0, 1.0], [1.0, 2.0]],
            values=[[2.0, 1.0], [1.0, 2.0], [2.0, 2.0], [1.0, 1.0]],
            terminated=[[0, 1], [0, 0], [0, 1], [0, 0]],
            truncated=[[0, 1], [1, 0], [0, 0], [0, 0]],
            final_values=[[nan, 8.0], [4.0, nan], [nan, nan], [nan, nan]],
            last_values=[2.0, 4.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked, and checked with a separate float64 NumPy loop:
        # advantages [[0.25, 1], [3, -1.25], [-1.25, -1], [1, 3]],
        # returns [[2.25, 2], [4, 0.75], [0.75, 1], [2, 4]].
        tests.append(self.generate_example_test())
        # One step, one environment per case: no flag bootstraps from last_values; truncated
        # bootstraps from final_values (not last_values = 100); terminated and both-flags do not
        # bootstrap at all (final_values = 50 at both-flags: terminated wins).
        nan = float("nan")
        tests.append(
            self._test(
                1,
                4,
                gamma=0.9,
                lam=0.8,
                rewards=[[1.0, 1.0, 1.0, 1.0]],
                values=[[0.5, 0.5, 0.5, 0.5]],
                terminated=[[0, 0, 1, 1]],
                truncated=[[0, 1, 0, 1]],
                final_values=[[nan, -2.0, nan, 50.0]],
                last_values=[3.0, 100.0, 100.0, 100.0],
            )
        )
        # The four cases at the last step, with a huge last_values: catches bootstrapping from
        # last_values at a truncated final step, and reading flags[t + 1] instead of flags[t].
        T = 8
        tests.append(
            self._test(
                T,
                4,
                gamma=0.9,
                lam=0.8,
                terminated=[[0, 0, 0, 0]] * (T - 1) + [[0, 1, 0, 1]],
                truncated=[[0, 0, 0, 0]] * (T - 1) + [[1, 0, 0, 1]],
                last_values=[100.0, 100.0, -100.0, -100.0],
                fv_std=10.0,
            )
        )
        # Only truncations: catches treating truncation as termination (no bootstrap) and as no
        # boundary at all (bootstrapping from the next episode's first value, or carrying A).
        tests.append(self._test(300, 3, gamma=0.99, lam=0.95, p_term=0.0, p_trunc=0.1))
        # Only terminations, frequent.
        tests.append(self._test(300, 3, gamma=0.99, lam=0.95, p_term=0.1, p_trunc=0.0))
        # Both flags at once at ~9% of steps, with large final_values there: terminated must win
        # the bootstrap, and the carry is cut either way.
        tests.append(self._test(1000, 5, p_term=0.3, p_trunc=0.3, fv_std=10.0))
        # gamma * lam = 1 is allowed for short rollouts: undiscounted sums up to each boundary.
        tests.append(self._test(64, 3, gamma=1.0, lam=1.0, p_term=0.03, p_trunc=0.03))
        # gamma = 0: no bootstrap and no carry, A = r - V (final_values is garbage, never used).
        tests.append(self._test(100, 4, gamma=0.0, lam=0.95, p_term=0.1, p_trunc=0.1))
        # lam = 0: one-step TD errors, still bootstrapping truncations from final_values.
        tests.append(self._test(5000, 2, gamma=0.99, lam=0.0, p_term=0.01, p_trunc=0.01))
        # All zeros: the answer is exactly 0 even though final_values is NaN/inf garbage.
        tests.append(
            self._test(
                16,
                8,
                rewards=Constant((16, 8), 0.0),
                values=Constant((16, 8), 0.0),
                terminated=self._no_flags(16, 8),
                truncated=self._no_flags(16, 8),
                last_values=Constant((8,), 0.0),
            )
        )
        # Negative constant rewards and values.
        tests.append(
            self._test(
                1000,
                2,
                gamma=0.99,
                lam=0.9,
                p_term=0.01,
                p_trunc=0.01,
                rewards=Constant((1000, 2), -1.0),
                values=Constant((1000, 2), -5.0),
                last_values=Constant((2,), -3.0),
            )
        )
        # Flags exactly at chunk boundaries (the first and last rows of power-of-two time tiles)
        # and an environment with no flags whose carry crosses every boundary. Catches fix-up
        # passes that apply the next tile's carry with the wrong row's coefficient, and tiles
        # that take V_{t+1} at their last row from anywhere but the next tile's first row.
        # T = 3 * 16,384 + 1 leaves a one-row tail tile; N = 5 leaves idle environment lanes.
        T = 3 * 16384 + 1
        tests.append(
            self._test(
                T,
                5,
                gamma=0.999,
                lam=0.99,
                terminated=self._periodic_flags(
                    T, [[(128, 127)], [], [(4096, 4095), (2048, 0)], [], [(8192, 0)]]
                ),
                truncated=self._periodic_flags(
                    T, [[(1024, 0)], [(1024, 1023)], [(4096, 4095)], [], [(16384, 16383)]]
                ),
            )
        )
        # One environment, a million steps, no episode boundary at all, gamma * lam = 0.989:
        # products of c_t underflow to 0 within each tile (harmless), while closed forms that
        # divide by (gamma * lam)^t overflow.
        T = 1 << 20
        tests.append(
            self._test(
                T,
                1,
                gamma=0.999,
                lam=0.99,
                terminated=self._no_flags(T, 1),
                truncated=self._no_flags(T, 1),
            )
        )
        # A realistic long rollout, a quarter of the performance test: over a thousand time tiles
        # in flight at once, so single-pass kernels really exercise their look-back (reading a
        # later tile's partial aggregate as if it were its final prefix shows up here).
        tests.append(self._test(1 << 20, 4, gamma=0.999, lam=0.99, p_term=2e-4, p_trunc=1e-4))
        # Non-power-of-two lengths with a single environment, and N at its upper limit.
        tests.append(self._test(999_999, 1, p_term=2e-4, p_trunc=1e-4))
        tests.append(self._test(20_000, 64, gamma=0.99, lam=0.95, p_term=1e-3, p_trunc=1e-3))
        tests.append(self._test(262_147, 7, p_term=1e-3, p_trunc=5e-4))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(4_194_304, 4, gamma=0.999, lam=0.95, p_term=2e-4, p_trunc=1e-4)
