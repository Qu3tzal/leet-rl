import math
from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import (
    Bernoulli,
    ChallengeBase,
    Constant,
    Empty,
    Normal,
    TensorSpec,
    Uniform,
    compare,
)


class Lazy(TensorSpec):
    """A tensor built by `make(device)` when the runner materializes the test, i.e. after it has
    seeded the RNG. Structured random inputs (valid distributions, rewards that land exactly on
    atoms) are then as reproducible as the built-in specs."""

    def __init__(self, make):
        self.make = make

    def materialize(self, device):
        return self.make(device)


def probs(B, K, spread=2.0, log=False):
    """Rows of softmax(spread * N(0, 1) logits), or their logs. A larger spread: peakier rows."""

    def make(device):
        logits = spread * torch.randn(B, K, device=device)
        return logits.log_softmax(-1) if log else logits.softmax(-1)

    return Lazy(make)


def one_hot(B, K):
    """Deterministic distributions: all the mass on one random atom per row."""

    def make(device):
        hot = torch.randint(0, K, (B, 1), device=device)
        return torch.zeros(B, K, device=device).scatter_(1, hot, 1.0)

    return Lazy(make)


def on_atoms(B, v_min, dz, low, high):
    """Rewards v_min + k dz for random integers k in [low, high). With a power-of-two dz every
    such reward, and b = (r - v_min) / dz, is exact in float32 whatever the formula."""

    def make(device):
        return v_min + dz * torch.randint(low, high, (B,), device=device).float()

    return Lazy(make)


class Challenge(ChallengeBase):
    name = "C51 Categorical Projection"
    tags = ["Distributional", "DQN"]
    # projected: b = (Tz - v_min) / dz is measured in atoms, so float32 rounding of b grows with
    # K. Over several float32 formulations (linspace atoms, 1 / dz, the affine form c + g j) the
    # worst error on one-hot rows is ~1.4e-7 (K - 1), 1.8e-5 at K = 128; atol leaves 2.5x margin.
    # Every real bug (a wrong atom, mass lost at l == u, a missing clamp, a wrong done mask) moves
    # a sizable share of some row's mass, far above it. Not covered, on purpose: CleanRL's
    # dz = atoms[1] - atoms[0] in float32, whose error in b grows like (K - 1)^2 (~2e-4 at
    # K = 128) and fails the K = 124 and K = 128 tests. The statement says to compute dz directly.
    atol = 5e-5
    rtol = 1e-5
    # loss: a mean over B rows of K nonnegative terms. Accumulating it in float32 across thousands
    # of programs (atomics, partial sums) drifts by up to ~1e-5 relative; 1e-4 still rejects a
    # wrong normalization, a sign, a clamped log-probability or a dropped tail of rows.
    loss_atol = 1e-5
    loss_rtol = 1e-4

    def reference_impl(
        self,
        next_probs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        log_probs: torch.Tensor,
        projected: torch.Tensor,
        loss: torch.Tensor,
        gamma: float,
        v_min: float,
        v_max: float,
        B: int,
        K: int,
    ):
        assert next_probs.shape == log_probs.shape == projected.shape == (B, K)
        assert rewards.shape == dones.shape == (B,)
        assert loss.shape == (1,)
        assert next_probs.dtype == rewards.dtype == log_probs.dtype == torch.float32
        assert projected.dtype == loss.dtype == torch.float32
        assert dones.dtype == torch.uint8
        assert K >= 2 and v_min < v_max

        device = next_probs.device
        p = next_probs.double()
        dz = (v_max - v_min) / (K - 1)
        z = v_min + dz * torch.arange(K, dtype=torch.float64, device=device)
        not_done = 1.0 - dones.double()

        # Distributional Bellman update of every atom, clipped to the support.
        tz = (rewards.double()[:, None] + gamma * not_done[:, None] * z).clamp_(v_min, v_max)
        # Position of each updated atom in units of atoms. Mathematically b is in [0, K - 1]; the
        # clamp only stops rounding from producing ceil(b) = K.
        b = tz.sub_(v_min).div_(dz).clamp_(0, K - 1)
        lower, upper = b.floor(), b.ceil()
        to_lower = p * (upper - b)
        to_upper = p * (b - lower)
        # b exactly on an atom (lower == upper): both weights above are 0, but the whole mass
        # belongs to that atom.
        to_lower = torch.where(lower == upper, p, to_lower)

        # Scatter-add into the flattened [B * K] target, where atom k of row i is i * K + k.
        row_start = K * torch.arange(B, device=device)[:, None]
        m = torch.zeros(B * K, dtype=torch.float64, device=device)
        m.index_add_(0, (row_start + lower.long()).flatten(), to_lower.flatten())
        m.index_add_(0, (row_start + upper.long()).flatten(), to_upper.flatten())
        m = m.view(B, K)

        projected.copy_(m)
        loss[0] = -(m * log_probs.double()).sum(dim=1).mean()

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "next_probs": ("float32*", "in"),
            "rewards": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "log_probs": ("float32*", "in"),
            "projected": ("float32*", "out"),
            "loss": ("float32*", "out"),
            "gamma": ("float", "in"),
            "v_min": ("float", "in"),
            "v_max": ("float", "in"),
            "B": ("int", "in"),
            "K": ("int", "in"),
        }

    def check(self, test, got, expected) -> Optional[str]:
        return compare(
            "projected", got["projected"], expected["projected"], self.atol, self.rtol
        ) or compare("loss", got["loss"], expected["loss"], self.loss_atol, self.loss_rtol)

    def _test(
        self,
        B,
        K,
        gamma=0.99,
        v_min=-10.0,
        v_max=10.0,
        rewards=None,
        dones=None,
        p_done=0.1,
        next_probs=None,
        log_probs=None,
    ):
        def given(x, dtype=torch.float32):
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "next_probs": probs(B, K) if next_probs is None else given(next_probs),
            "rewards": Normal((B,)) if rewards is None else given(rewards),
            "dones": Bernoulli((B,), p_done) if dones is None else given(dones, torch.uint8),
            "log_probs": probs(B, K, log=True) if log_probs is None else given(log_probs),
            "projected": Empty((B, K)),
            "loss": Empty((1,)),
            "gamma": gamma,
            "v_min": v_min,
            "v_max": v_max,
            "B": B,
            "K": K,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        q = [math.log(x) for x in (0.1, 0.2, 0.4, 0.2, 0.1)]
        return self._test(
            4,
            5,
            gamma=0.5,
            v_min=-2.0,
            v_max=2.0,
            next_probs=[
                [0.1, 0.2, 0.4, 0.2, 0.1],
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.5, 0.2, 0.1, 0.1, 0.1],
                [0.1, 0.1, 0.2, 0.3, 0.3],
            ],
            rewards=[0.5, 1.0, 2.0, -1.5],
            dones=[0, 1, 0, 0],
            log_probs=[q, q, q, q],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, rechecked with a separate float64 script (the hat-kernel form):
        # projected = [[0, .05, .45, .45, .05], [0, 0, 0, 1, 0], [0, 0, 0, .6, .4],
        # [.3, .55, .15, 0, 0]], loss = 1.635431. Rows 1-3 land sources exactly on atoms.
        tests.append(self.generate_example_test())
        # One transition, K = 2, terminal with an off-atom reward: b = (0.5 + 1) / 2 = 0.75, so
        # projected = [0.25, 0.75] whatever next_probs is (it sums to 1).
        tests.append(
            self._test(
                1,
                2,
                v_min=-1.0,
                v_max=1.0,
                next_probs=[[0.3, 0.7]],
                rewards=[0.5],
                dones=[1],
                log_probs=[[math.log(0.4), math.log(0.6)]],
            )
        )
        # K = 2 on a batch: every b lies in [0, 1], and l == u happens only at the two ends.
        tests.append(self._test(37, 2, gamma=0.9, v_min=-1.0, v_max=1.0, p_done=0.3))
        # r = 0, gamma = 1, no terminals: Tz = z exactly, so the projection is the identity and
        # every b is an integer. Catches the classic l == u bug (m_l += p (u - b) and
        # m_u += p (b - l) both add 0), which returns all zeros here. dz = 0.5 keeps b exact.
        tests.append(
            self._test(
                64, 17, gamma=1.0, v_min=-4.0, v_max=4.0, rewards=Constant((64,)), p_done=0.0
            )
        )
        # Terminal transitions with rewards on atoms, at the C51 size K = 51 (dz = 0.5): every
        # row is a point mass on one atom, which the l == u bug drops entirely.
        tests.append(
            self._test(
                256,
                51,
                v_min=-12.5,
                v_max=12.5,
                rewards=on_atoms(256, -12.5, 0.5, 0, 51),
                p_done=1.0,
            )
        )
        # gamma = 0.5 with rewards on the half-atom grid: b is an integer for every other source,
        # and both kinds of source share target atoms.
        tests.append(
            self._test(
                100,
                33,
                gamma=0.5,
                v_min=-8.0,
                v_max=8.0,
                rewards=on_atoms(100, -8.0, 0.25, 0, 65),
                p_done=0.2,
            )
        )
        # Rewards with std 15 on [-10, 10]: many sources clip at either end, and about one row in
        # five clips entirely (all of b = 0 or b = K - 1). Catches a missing clamp of Tz, and the
        # half fix "if l == u: l -= 1" that has no neighbor below at b = 0.
        tests.append(self._test(300, 51, rewards=Normal((300,), std=15.0), p_done=0.1))
        # Top-clipped sources where float32 rounds b = (v_max - v_min) / dz just above K - 1, so
        # ceil(b) = K: on [-100, 100] with K = 55 for x * (1 / dz) (what PyTorch does for a
        # division by a Python float), on [-2, 2] with K = 124 for a true division. Catches an
        # unclamped b (or u) indexing one atom past the row: scatter_add_ raises an out-of-bounds
        # error. (The mass sent there is ~1e-5 of a source, so a raw kernel's stray write into
        # the next row is invisible to the comparison: clamp anyway.)
        tests.append(
            self._test(64, 55, v_min=-100.0, v_max=100.0, rewards=Uniform((64,), 100.0, 300.0))
        )
        tests.append(self._test(64, 124, v_min=-2.0, v_max=2.0, rewards=Uniform((64,), 2.0, 6.0)))
        # Every transition terminal, rewards off the atoms (dz = 0.4): all the mass of a row
        # collapses onto the two atoms around r. Catches bootstrapping through a terminal.
        tests.append(self._test(200, 51, rewards=Normal((200,), std=3.0), p_done=1.0))
        # gamma = 0 bootstraps nothing even where dones = 0: the same collapse on every row.
        tests.append(self._test(128, 51, gamma=0.0, rewards=Normal((128,), std=3.0), p_done=0.5))
        # A small gamma squeezes the support: ~20 sources share each target atom. Catches a
        # gather that assumes a fixed small window of sources per target.
        tests.append(self._test(200, 51, gamma=0.1, rewards=Normal((200,), std=3.0)))
        # An Atari-style minibatch with many terminals: catches an inverted or ignored done mask.
        tests.append(self._test(32, 51, p_done=0.25))
        # Positive support (CartPole-style returns) with a +1 reward on every step.
        tests.append(
            self._test(333, 101, gamma=0.99, v_min=0.0, v_max=200.0, rewards=Constant((333,), 1.0))
        )
        # Negative support and costs (rewards in [-1, 0]), few atoms.
        tests.append(
            self._test(
                500,
                21,
                gamma=0.95,
                v_min=-50.0,
                v_max=0.0,
                rewards=Uniform((500,), -1.0, 0.0),
                p_done=0.05,
            )
        )
        # A very peaked online distribution (log-probabilities down to about -45). Catches
        # clamping the probabilities before the log, as CleanRL's c51 does with [1e-5, 1 - 1e-5].
        tests.append(self._test(256, 51, log_probs=probs(256, 51, spread=10.0, log=True)))
        # Zeros: deterministic next distributions (one-hot rows) and zero rewards.
        tests.append(
            self._test(64, 51, rewards=Constant((64,)), next_probs=one_hot(64, 51), p_done=0.2)
        )
        # The largest K, a long horizon, and a batch that is not a multiple of any block size.
        tests.append(self._test(1000, 128, gamma=0.999, v_min=-100.0, v_max=100.0, p_done=0.02))
        # A realistic large batch.
        tests.append(self._test(8192, 51, rewards=Normal((8192,), std=2.0), p_done=0.01))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(524288, 51, p_done=0.01)
