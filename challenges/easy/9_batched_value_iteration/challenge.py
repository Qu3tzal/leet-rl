from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, TensorSpec, Uniform


class Transitions(TensorSpec):
    """Random transition tensors P [M, S, A, S] (each row P[m, s, a, :] a distribution).

    Every row gives weight to one random successor plus each other state with probability
    `density`, with weights uniform in [0.1, 1.1) before normalization: sparse, uneven rows like
    a stochastic gridworld's. density = 0 gives deterministic (one-hot) transitions. The last
    `absorbing` states of every MDP are absorbing: P[m, s, a, s] = 1 for every action."""

    def __init__(self, M, S, A, density=0.1, absorbing=0):
        super().__init__((M, S, A, S))
        self.density, self.absorbing = density, absorbing

    def materialize(self, device):
        M, S, A, _ = self.shape
        keep = torch.rand(self.shape, device=device) < self.density
        keep.scatter_(3, torch.randint(0, S, (M, S, A, 1), device=device), True)
        weights = torch.rand(self.shape, device=device).add_(0.1).mul_(keep)
        P = weights.div_(weights.sum(dim=3, keepdim=True))
        if self.absorbing:
            P[:, S - self.absorbing :] = 0.0
            s = torch.arange(S - self.absorbing, S, device=device)
            P[:, s, :, s] = 1.0
        return P


class Rewards(Uniform):
    """Uniform rewards R [M, S, A], zero in the last `absorbing` states (terminal states)."""

    def __init__(self, shape, low=-1.0, high=1.0, absorbing=0):
        super().__init__(shape, low, high)
        self.absorbing = absorbing

    def materialize(self, device):
        R = super().materialize(device)
        if self.absorbing:
            R[:, R.shape[1] - self.absorbing :] = 0.0
        return R


class Challenge(ChallengeBase):
    name = "Batched Value Iteration"
    tags = ["Dynamic Programming", "Foundations"]
    # The reference iterates in float64. A float32 backup rounds its S-term sums at ~1e-7 of
    # max |V|, and the gamma-contraction keeps the accumulated error to about
    # min(K, 1 / (1 - gamma)) <= ~100 such roundings (the constraints bound that horizon). Measured
    # over every test and 4 seeds (cuBLAS bmm, sequential and 4-way FMA sums, the CUDA kernel, and
    # partial sums combined across lanes by shuffles), the worst error is
    # 0.02 x (1e-4 + 1e-4 |V|), on the 1,000-backup run. A missing or extra backup, an in-place
    # sweep or a wrong axis moves V by orders of magnitude more, and storing P in bfloat16 (rows
    # then no longer sum to 1: V off by up to a few percent) is rejected.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        P: torch.Tensor,
        R: torch.Tensor,
        V: torch.Tensor,
        gamma: float,
        K: int,
        M: int,
        S: int,
        A: int,
    ):
        assert P.shape == (M, S, A, S) and R.shape == (M, S, A) and V.shape == (M, S)
        assert P.dtype == R.dtype == V.dtype == torch.float32
        assert K >= 0

        p, r = P.double(), R.double()
        v = torch.zeros(M, S, dtype=torch.float64, device=P.device)
        for _ in range(K):
            # Synchronous backup: every Q_k(s, a) reads only V_k, never this iteration's values.
            # n indexes the next state s'.
            q = r + gamma * torch.einsum("msan,mn->msa", p, v)
            v = q.amax(dim=2)
        V.copy_(v)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "P": ("float32*", "in"),
            "R": ("float32*", "in"),
            "V": ("float32*", "out"),
            "gamma": ("float", "in"),
            "K": ("int", "in"),
            "M": ("int", "in"),
            "S": ("int", "in"),
            "A": ("int", "in"),
        }

    def _test(self, M, S, A, K, gamma=0.99, P=None, R=None, density=0.1, absorbing=0):
        """Random MDPs unless P or R is given (as nested lists, tensors or random specs)."""

        def given(x):
            if isinstance(x, TensorSpec):
                return x
            return torch.as_tensor(x, dtype=torch.float32).to(self.device)

        return {
            "P": Transitions(M, S, A, density, absorbing) if P is None else given(P),
            "R": Rewards((M, S, A), absorbing=absorbing) if R is None else given(R),
            "V": Empty((M, S)),
            "gamma": gamma,
            "K": K,
            "M": M,
            "S": S,
            "A": A,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        h = 0.5
        return self._test(
            2,
            3,
            2,
            3,
            gamma=0.5,
            # P[m][s][a] is the distribution of the next state after action a in state s.
            P=[
                [[[1, 0, 0], [0, 1, 0]], [[1, 0, 0], [0, h, h]], [[0, 0, 1], [0, 0, 1]]],
                [[[0, 1, 0], [h, 0, h]], [[0, 0, 1], [1, 0, 0]], [[0, 0, 1], [0, 0, 1]]],
            ],
            R=[[[0.125, 0.0], [0.0, 0.0], [1.0, 1.0]], [[-1.0, -2.0], [-1.0, -0.5], [0.0, 0.0]]],
        )

    def _chains(self, S):
        """Two deterministic corridors of S cells: action 0 moves left, action 1 moves right.
        Both end cells are absorbing goals that pay every step; every other step costs 0.01."""
        P = torch.zeros(2, S, 2, S)
        cells = torch.arange(S)
        P[:, cells, 0, (cells - 1).clamp(min=0)] = 1.0
        P[:, cells, 1, (cells + 1).clamp(max=S - 1)] = 1.0
        for end in (0, S - 1):
            P[:, end] = 0.0
            P[:, end, :, end] = 1.0
        R = torch.full((2, S, 2), -0.01)
        R[0, 0], R[0, S - 1] = 1.0, 0.5  # corridor 0: the better goal is on the left
        R[1, 0], R[1, S - 1] = 0.5, 1.0  # corridor 1: on the right
        return P, R

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example (exact rational arithmetic, independent of the reference):
        # V = [[0.21875, 0.4375, 1.75], [-1.5, -1, 0]].
        tests.append(self.generate_example_test())
        # One state, one action: V_3 = 2 (1 + 0.5 + 0.25) = 3.5.
        tests.append(self._test(1, 1, 1, 3, gamma=0.5, P=[[[[1.0]]]], R=[[[2.0]]]))
        # K = 0: V is the initial value, all zeros (and every element must still be written).
        tests.append(self._test(4, 8, 2, 0))
        # K = 1 with every reward negative: V = max_a R. Catches a max that starts from 0, and
        # starting the loop from V = max_a R (one backup too many).
        tests.append(self._test(16, 12, 4, 1, R=Uniform((16, 12, 4), -2.0, -0.5)))
        # gamma = 0: no bootstrapping, V = max_a R whatever K is.
        tests.append(self._test(16, 16, 4, 7, gamma=0.0))
        # gamma = 1: the K-step finite-horizon optimum. An off-by-one in K never decays here.
        tests.append(self._test(32, 16, 4, 50, gamma=1.0))
        # Deterministic (one-hot) transitions, as in a plain gridworld.
        tests.append(self._test(64, 49, 4, 40, gamma=0.95, density=0.0))
        # Terminal states: the last 4 states are absorbing with zero reward, every other reward
        # is a cost. Their values must stay exactly 0 (a stochastic shortest-path problem).
        tests.append(
            self._test(
                32,
                20,
                3,
                60,
                gamma=0.97,
                R=Rewards((32, 20, 3), -1.0, -0.1, absorbing=4),
                absorbing=4,
            )
        )
        # A = 1: no choice, so value iteration is iterative policy evaluation.
        tests.append(self._test(16, 37, 1, 100, gamma=0.9))
        # Corridors with goals at both ends and K = 5 much shorter than the corridor. Catches
        # in-place (Gauss-Seidel) updates, which let a goal's value travel the whole corridor in
        # one sweep, whichever direction the sweep goes.
        P, R = self._chains(24)
        tests.append(self._test(2, 24, 2, 5, gamma=0.9, P=P, R=R))
        # S = 5, A = 3 and M = 1,000: tails everywhere, with every reward negative. Catches padded
        # actions that win the max with a 0, and padded states whose -inf turns into NaN.
        tests.append(self._test(1000, 5, 3, 20, gamma=0.9, R=Uniform((1000, 5, 3), -1.0, -0.2)))
        # All rewards zero: V stays exactly zero.
        tests.append(self._test(8, 16, 4, 10, R=Constant((8, 16, 4), 0.0)))
        # A long run: 1,000 backups converge to V*, |V| up to ~100 (float32 accumulation).
        tests.append(self._test(8, 64, 4, 1000, gamma=0.99))
        # The largest MDPs (S = 64, A = 4: 64 KB of P each) with dense rows.
        tests.append(self._test(64, 64, 4, 100, density=1.0))
        # A realistic batch of procedurally generated MDPs.
        tests.append(self._test(512, 64, 4, 100, density=0.05))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(2048, 64, 4, 100, gamma=0.99)
