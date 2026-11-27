from typing import Any, Dict, List

import torch

from core.challenge_base import (
    Bernoulli,
    ChallengeBase,
    Constant,
    Integers,
    Normal,
    TensorSpec,
    Uniform,
)


class Challenge(ChallengeBase):
    name = "Tabular Q-Learning"
    tags = ["Q-Learning", "Foundations"]
    # The reference updates in float64. A float32 solution rounds every update, and its constants
    # too: written as (1 - alpha) Q + alpha y, the rounding of 1 - alpha (2e-8, i.e. 2e-7 of
    # alpha) shifts the fixed point of every entry, and gamma amplifies that over the effective
    # horizon. On the 4,096-step run (about 500 updates per entry, gamma = 0.99) that correct form
    # reaches 0.64 x (1e-5 + 1e-5 |Q|) over 50 seeds, while Q + alpha (y - Q) (plain, lerp, or the
    # FMA-contracted kernels) stays under 0.1 x. Hence 1e-4, as for other long recurrences. Every
    # wrong order, mask or index tried still moves entries by ~alpha x |y - Q|, thousands of times
    # this tolerance, and even fp16 tables are 20 times over it.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        Q: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        alpha: float,
        gamma: float,
        T: int,
        N: int,
        S: int,
        A: int,
    ):
        assert Q.shape == (N, S, A) and Q.dtype == torch.float32
        for x in (states, actions, rewards, next_states, dones):
            assert x.shape == (T, N)
        assert states.dtype == actions.dtype == next_states.dtype == torch.int32
        assert rewards.dtype == torch.float32 and dones.dtype == torch.uint8

        q = Q.double()  # a float64 copy of every agent's table, updated step by step
        agents = torch.arange(N, device=Q.device)
        s, a, s2 = states.long(), actions.long(), next_states.long()
        r, not_done = rewards.double(), 1.0 - dones.double()
        for t in range(T):
            # Every agent reads its own table as left by steps 0..t-1. Within a step each agent
            # touches only its own table, so the N updates of one step are independent.
            best_next = q[agents, s2[t]].amax(dim=1)
            target = r[t] + gamma * not_done[t] * best_next
            q_sa = q[agents, s[t], a[t]]
            q[agents, s[t], a[t]] = q_sa + alpha * (target - q_sa)
        Q.copy_(q)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "Q": ("float32*", "inout"),
            "states": ("int32*", "in"),
            "actions": ("int32*", "in"),
            "rewards": ("float32*", "in"),
            "next_states": ("int32*", "in"),
            "dones": ("uint8*", "in"),
            "alpha": ("float", "in"),
            "gamma": ("float", "in"),
            "T": ("int", "in"),
            "N": ("int", "in"),
            "S": ("int", "in"),
            "A": ("int", "in"),
        }

    def _test(
        self,
        T,
        N,
        S,
        A,
        alpha=0.1,
        gamma=0.99,
        p_done=0.05,
        Q=None,
        states=None,
        actions=None,
        rewards=None,
        next_states=None,
        dones=None,
    ):
        """Random transitions unless given (as lists, tensors or random specs)."""

        def given(x, dtype):
            if isinstance(x, TensorSpec):
                return x
            if torch.is_tensor(x):
                return x.to(device=self.device, dtype=dtype)
            return torch.tensor(x, device=self.device, dtype=dtype)

        def pick(x, default, dtype):
            return default if x is None else given(x, dtype)

        return {
            "Q": pick(Q, Normal((N, S, A)), torch.float32),
            "states": pick(states, Integers((T, N), 0, S), torch.int32),
            "actions": pick(actions, Integers((T, N), 0, A), torch.int32),
            "rewards": pick(rewards, Normal((T, N)), torch.float32),
            "next_states": pick(next_states, Integers((T, N), 0, S), torch.int32),
            "dones": pick(dones, Bernoulli((T, N), p_done), torch.uint8),
            "alpha": alpha,
            "gamma": gamma,
            "T": T,
            "N": N,
            "S": S,
            "A": A,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            3,
            2,
            3,
            2,
            alpha=0.5,
            gamma=0.5,
            Q=[[[0.5, 0.0], [0.0, 2.0], [0.0, 0.0]], [[0.0, 0.0], [4.0, 0.0], [0.0, -2.0]]],
            states=[[0, 1], [1, 1], [0, 2]],
            actions=[[1, 0], [1, 0], [1, 1]],
            rewards=[[1.0, 0.0], [-1.0, 0.0], [2.0, 1.0]],
            next_states=[[1, 1], [0, 1], [1, 1]],
            dones=[[0, 0], [0, 0], [1, 1]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        # Structured tests draw their indices from a private CPU generator, so they are the same
        # on every run and do not disturb the runner's seeding of the random specs.
        g = torch.Generator().manual_seed(32)

        def randint(high, shape):
            return torch.randint(0, high, shape, generator=g, dtype=torch.int32)

        tests = []
        # Hand-checked example (also checked by a separate float64 NumPy loop). Final tables:
        # agent 0 [[0.5, 1.5], [0, 0.75], [0, 0]], agent 1 [[0, 0], [2.25, 0], [0, -0.5]].
        # Agent 0's max at t = 1 must see the entry written at t = 0 (1, not the stale 0.5).
        tests.append(self.generate_example_test())
        # One agent, one state, one action, one step: 2 + 0.5 * (3 + 0.5 * 2 - 2) = 3.
        tests.append(
            self._test(
                1,
                1,
                1,
                1,
                alpha=0.5,
                gamma=0.5,
                Q=[[[2.0]]],
                states=[[0]],
                actions=[[0]],
                rewards=[[3.0]],
                next_states=[[0]],
                dones=[[0]],
            )
        )
        # Half the transitions are terminal and every table holds large values (~10): catches
        # bootstrapping through a done, and masking the reward along with the bootstrap.
        tests.append(self._test(16, 64, 8, 4, p_done=0.5, Q=Normal((64, 8, 4), mean=10.0)))
        # Self-loops (next_states == states) in tiny tables: the max over row s' reads the entry
        # the previous step just wrote, and often the entry this step is about to update. Catches
        # reading the table one step stale (prefetching Q along with the transitions), computing
        # the max after the write, and caching row maxima that are only ever raised.
        T, N, S = 64, 8, 3
        loops = randint(S, (T, N))
        tests.append(
            self._test(T, N, S, 2, alpha=0.5, gamma=0.9, states=loops, next_states=loops, p_done=0)
        )
        # The same (s, a) at every step, with rewards that change: order matters. Catches
        # parallelizing over t (computing every update from the initial table, then scattering)
        # and applying the steps in the wrong order.
        T, N = 12, 4
        tests.append(
            self._test(
                T,
                N,
                4,
                2,
                alpha=0.5,
                gamma=0.9,
                states=[[0, 1, 2, 3]] * T,
                actions=[[1, 0, 1, 0]] * T,
                next_states=[[2, 3, 0, 1]] * T,
                p_done=0,
            )
        )
        # alpha = 1: the entry is overwritten by its target.
        tests.append(self._test(32, 64, 8, 4, alpha=1.0, gamma=0.9))
        # gamma = 0: no bootstrapping, the entry moves towards the reward.
        tests.append(self._test(32, 64, 16, 4, alpha=0.3, gamma=0.0))
        # gamma = 1 (undiscounted) over a short horizon.
        tests.append(self._test(16, 128, 4, 3, alpha=0.2, gamma=1.0, p_done=0.1))
        # A = 1: the max over actions is a single entry.
        tests.append(self._test(64, 33, 16, 1, alpha=0.2, gamma=0.95))
        # All zeros: the tables stay exactly zero.
        T, N, S, A = 8, 8, 4, 4
        tests.append(
            self._test(
                T, N, S, A, Q=Constant((N, S, A), 0.0), rewards=Constant((T, N), 0.0), p_done=0.2
            )
        )
        # Every value and reward negative: catches a max that starts from 0 instead of the first
        # entry (or -inf).
        T, N, S, A = 32, 64, 8, 4
        tests.append(
            self._test(
                T,
                N,
                S,
                A,
                gamma=0.9,
                Q=Uniform((N, S, A), -10.0, -1.0),
                rewards=Uniform((T, N), -2.0, -0.5),
                p_done=0.0,
            )
        )
        # Non-power-of-two table (37 x 3) and agent count (1,000): block tails, and padded action
        # columns that must never win the max.
        tests.append(self._test(50, 1000, 37, 3, alpha=0.2, gamma=0.95))
        # The largest table (256 x 8 = 2,048 entries): the on-chip storage limit.
        tests.append(self._test(300, 100, 256, 8, alpha=0.5, gamma=0.99))
        # A long run on a small table: every entry is updated ~500 times (float32 accumulation).
        tests.append(self._test(4096, 8, 4, 2, alpha=0.1, gamma=0.99, p_done=0.01))
        # A realistic population of gridworld learners.
        tests.append(self._test(256, 2048, 64, 8, alpha=0.1, gamma=0.99, p_done=0.02))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(1024, 4096, 128, 4, alpha=0.1, gamma=0.99, p_done=0.01)
