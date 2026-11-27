from typing import Any, Dict, List

import torch

from core.challenge_base import Bernoulli, ChallengeBase, Constant, Empty, Normal, TensorSpec


class WindowStarts(TensorSpec):
    """B window starts sampled uniformly, with replacement, from a full circular buffer of C slots.

    The write pointer sits at slot `ptr`: it holds the oldest transition and slot ptr - 1 the
    newest. A window of n slots that straddled the pointer would join the newest transition to the
    oldest one, so only the C - n + 1 starts ptr, ptr + 1, ..., ptr + C - n (mod C) are valid. With
    ptr = None the pointer is drawn at random when the test is materialized (reproducible: the
    runner seeds the RNG first), so windows wrap around slot C - 1 -> 0 unless ptr happens to be 0.
    """

    def __init__(self, B, C, n, ptr=None):
        super().__init__((B,), "int32")
        self.C, self.n, self.ptr = C, n, ptr

    def materialize(self, device):
        ptr = int(torch.randint(0, self.C, ())) if self.ptr is None else self.ptr
        offsets = torch.randint(0, self.C - self.n + 1, self.shape, device=device)
        return ((offsets + ptr) % self.C).to(torch.int32)


class Challenge(ChallengeBase):
    name = "N-Step Replay Targets"
    tags = ["DQN", "Replay"]
    # The reference works in float64. A float32 solution sums up to n + 1 = 65 terms and builds
    # gamma^k from a float32 gamma. At n = 64, gamma = 0.997 or 0.999 and |Q| ~ 10, its error
    # reaches 0.45 x (5e-5 + 5e-5 |target|) over 400K samples (the worst of the forward, Horner
    # and pow + pairwise-sum orders, measured), a 2x margin, while a wrong slot, done mask or
    # discount exponent moves targets by 1e-2 or more on the tests built to expose it.
    atol = 5e-5
    rtol = 5e-5

    def reference_impl(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        bootstrap_q: torch.Tensor,
        indices: torch.Tensor,
        targets: torch.Tensor,
        n: int,
        gamma: float,
        C: int,
        B: int,
    ):
        assert rewards.shape == dones.shape == bootstrap_q.shape == (C,)
        assert indices.shape == targets.shape == (B,)
        assert rewards.dtype == bootstrap_q.dtype == targets.dtype == torch.float32
        assert dones.dtype == torch.uint8 and indices.dtype == torch.int32
        assert 1 <= n <= min(C, 64)

        # slots[b, k] = (indices[b] + k) mod C: the k-th transition of sample b's window.
        k = torch.arange(n, device=indices.device)
        slots = (indices.long()[:, None] + k) % C
        r = rewards[slots].double()
        d = dones[slots].bool()
        # The window's first done (n if it has none). prod_{j<k} (1 - d_j) is 1 exactly for the
        # steps k <= first_done, and prod_{j<n} (1 - d_j) is 1 exactly when first_done == n.
        first_done = torch.where(d, k, n).amin(dim=1)
        alive = k <= first_done[:, None]
        discount = gamma ** torch.arange(n + 1, dtype=torch.float64, device=indices.device)
        g = (discount[:n] * alive * r).sum(dim=1)
        # Bootstrap from the next state of the window's last transition, slot i + n - 1.
        q = bootstrap_q[slots[:, -1]].double()
        g += torch.where(first_done == n, discount[n] * q, 0.0)
        targets.copy_(g)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "rewards": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "bootstrap_q": ("float32*", "in"),
            "indices": ("int32*", "in"),
            "targets": ("float32*", "out"),
            "n": ("int", "in"),
            "gamma": ("float", "in"),
            "C": ("int", "in"),
            "B": ("int", "in"),
        }

    def _test(
        self,
        C,
        B,
        n,
        gamma=0.99,
        p_done=0.02,
        ptr=None,
        rewards=None,
        dones=None,
        bootstrap_q=None,
        indices=None,
    ):
        def given(x, dtype=torch.float32):
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "rewards": Normal((C,)) if rewards is None else given(rewards),
            "dones": Bernoulli((C,), p_done) if dones is None else given(dones, torch.uint8),
            # Q-values are typically an order of magnitude larger than per-step rewards.
            "bootstrap_q": Normal((C,), std=10.0) if bootstrap_q is None else given(bootstrap_q),
            # ptr only matters for random starts; explicit indices name their pointer in a comment.
            "indices": WindowStarts(B, C, n, ptr)
            if indices is None
            else given(indices, torch.int32),
            "targets": Empty((B,)),
            "n": n,
            "gamma": gamma,
            "C": C,
            "B": B,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        # Write pointer at slot 7 (the oldest transition; slot 6 is the newest), so no window may
        # cross 6 -> 7, while 7 -> 0 -> 1 is an ordinary wrap-around.
        return self._test(
            8,
            4,
            3,
            gamma=0.5,
            rewards=[1.0, 2.0, -1.0, 0.5, 3.0, 1.0, -2.0, 4.0],
            dones=[0, 0, 1, 0, 0, 0, 0, 0],
            bootstrap_q=[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            indices=[7, 1, 2, 4],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example (targets [7.5, 1.5, -1.0, 11.75], also checked in float64 NumPy):
        # a window wrapping 7 -> 0 -> 1, a done mid-window and a done at the first step.
        tests.append(self.generate_example_test())
        # One slot, one sample, n = 1: one-step TD, r + gamma * q = 2 + 0.9 * 3 = 4.7...
        tests.append(
            self._test(1, 1, 1, gamma=0.9, rewards=[2.0], dones=[0], bootstrap_q=[3.0], indices=[0])
        )
        # ...and 2.0 once the transition is terminal: the bootstrap must be dropped.
        tests.append(
            self._test(1, 1, 1, gamma=0.9, rewards=[2.0], dones=[1], bootstrap_q=[3.0], indices=[0])
        )
        # n = 1 at scale: catches windows that read one slot too many or bootstrap from i + 1.
        tests.append(self._test(5000, 3000, 1, gamma=0.97, p_done=0.1))
        # A done at every 4th slot (3, 7, 11, ...) and every valid start sampled once (write
        # pointer at 20): each window holds exactly one done, at each position k = 0..3 in turn,
        # including the first step (target = r_i alone) and the last step (r_{i+3} counts, the
        # bootstrap does not). Catches masking the reward of the done step itself (product over
        # j <= k instead of j < k), reading the done flag of slot i + n (the "next episode starts
        # here" convention) and carrying rewards past the done. Q is huge, so a leaked bootstrap
        # is obvious.
        C, n = 40, 4
        tests.append(
            self._test(
                C,
                C - n + 1,
                n,
                gamma=0.9,
                dones=[int(s % 4 == 3) for s in range(C)],
                bootstrap_q=[1000.0 + s for s in range(C)],
                indices=[(20 + j) % C for j in range(C - n + 1)],
            )
        )
        # Wrap-around, no dones (write pointer at 50): the window ending exactly at slot C - 1
        # (start C - n, bootstrap from q[C - 1]), every start whose window crosses C - 1 -> 0, and
        # the window starting at 0. Catches a missing "mod C", wrapping one slot early (s >= C - 1)
        # or late (s > C), and bootstrapping from slot (i + n) mod C instead of (i + n - 1) mod C.
        C, n = 100, 8
        wrap = list(range(C - n, C)) + [0]
        tests.append(self._test(C, len(wrap), n, gamma=0.95, dones=[0] * C, indices=wrap))
        # The same buffer with random dones and every valid start sampled ~10 times (B = 1,000).
        tests.append(self._test(C, 1000, n, gamma=0.95, p_done=0.1, ptr=50))
        # n = C: the window is the whole buffer, so it can only start at the write pointer (2); it
        # wraps and bootstraps from slot 1.
        tests.append(self._test(6, 5, 6, gamma=0.8, dones=[0] * 6, indices=[2] * 5))
        # gamma = 0: only the first reward survives (0^0 = 1, not NaN from exp(0 * log 0)).
        tests.append(self._test(1000, 1000, 5, gamma=0.0, p_done=0.1))
        # gamma = 1: undiscounted sums.
        tests.append(self._test(1000, 2000, 16, gamma=1.0, p_done=0.05))
        # Every transition is terminal: target = r_i, whatever n and Q are.
        tests.append(self._test(512, 512, 8, p_done=1.0))
        # The longest window (n = 64) and no dones: always bootstraps, with gamma^64.
        tests.append(self._test(4096, 4096, 64, gamma=0.997, p_done=0.0))
        # The longest window with a done every 64th slot (63, 127, ...) and every valid start
        # sampled once (write pointer at 200): each window holds exactly one done, at each position
        # k = 0..63 in turn, and the windows from 449 on wrap. The only test with a first done past
        # position 31: catches first-done searches that pack the window's flags into a 32-bit
        # mask (a ballot or __ffs) and silently lose positions 32..63. Q is huge, as above.
        C, n = 512, 64
        tests.append(
            self._test(
                C,
                C - n + 1,
                n,
                gamma=0.99,
                dones=[int(s % 64 == 63) for s in range(C)],
                bootstrap_q=[1000.0 + s for s in range(C)],
                indices=[(200 + j) % C for j in range(C - n + 1)],
            )
        )
        # Many dones at random positions in long windows.
        tests.append(self._test(3000, 4000, 10, gamma=0.9, p_done=0.3))
        # All zeros.
        zeros = [0.0] * 16
        tests.append(self._test(16, 16, 4, rewards=zeros, dones=[0] * 16, bootstrap_q=zeros))
        # Negative rewards and Q-values (a cost-per-step task).
        tests.append(
            self._test(
                2048,
                2048,
                3,
                p_done=0.05,
                rewards=Normal((2048,), mean=-1.0, std=0.2),
                bootstrap_q=Constant((2048,), -50.0),
            )
        )
        # Non-power-of-two sizes: block tails everywhere.
        tests.append(self._test(10007, 3001, 7, gamma=0.98, p_done=0.05))
        # A realistic Rainbow setup: 1M-transition buffer, n = 3, a large GPU batch.
        tests.append(self._test(1_000_000, 32_768, 3, gamma=0.99, p_done=0.005))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # R2D2-style n = 5 over a 16M-slot buffer (151 MB): one target per sampled transition for a
        # whole round of updates (e.g. 256 minibatches of 4,096).
        return self._test(16_777_216, 1_048_576, 5, gamma=0.99, p_done=0.01)
