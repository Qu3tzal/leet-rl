from typing import Any, Dict, List

import torch

from core.challenge_base import (
    Bernoulli,
    ChallengeBase,
    Constant,
    Empty,
    Integers,
    Normal,
    Uniform,
)


class Challenge(ChallengeBase):
    name = "Double DQN Loss"
    tags = ["Double DQN", "DQN"]
    # td_errors: three float32 roundings (gamma * q', r + ..., q - y) of values of magnitude at
    # most 20, 40 and 60, so at most ~7e-6 from the float64 reference. loss: the reference sums in
    # float64; a float32 tree or block-partial mean of up to 2^21 terms is within ~1e-6 relative
    # (one float atomicAdd per block also passes stress). A single serial float32
    # accumulator over all B terms (one atomicAdd per transition) is not: it is 6e-5 off at
    # B = 300,001, and the editorial's pitfalls explain why test 18 rejects it.
    # The argmax compares the float32 inputs themselves, so it is exact and cannot flip.
    atol = 1e-5
    rtol = 1e-5

    def reference_impl(
        self,
        q: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        q_next_online: torch.Tensor,
        q_next_target: torch.Tensor,
        td_errors: torch.Tensor,
        loss: torch.Tensor,
        gamma: float,
        kappa: float,
        B: int,
        A: int,
    ):
        for t in (q, q_next_online, q_next_target):
            assert t.shape == (B, A) and t.dtype == torch.float32
        for t in (actions, rewards, dones, td_errors):
            assert t.shape == (B,)
        assert loss.shape == (1,)
        assert rewards.dtype == td_errors.dtype == loss.dtype == torch.float32
        assert actions.dtype == torch.int32 and dones.dtype == torch.uint8

        # Double DQN: the online network selects the next action, the target network evaluates
        # it. torch.argmax returns the first maximal index, so ties go to the lowest action.
        next_actions = q_next_online.argmax(dim=1, keepdim=True)
        q_next = q_next_target.gather(1, next_actions).squeeze(1).double()
        q_taken = q.gather(1, actions.long().unsqueeze(1)).squeeze(1).double()
        # dones = 1: the next state is terminal, so the target does not bootstrap from it.
        y = rewards.double() + gamma * (1.0 - dones.double()) * q_next
        td = q_taken - y
        abs_td = td.abs()
        huber = torch.where(abs_td <= kappa, 0.5 * td * td, kappa * (abs_td - 0.5 * kappa))
        td_errors.copy_(td)
        loss.copy_(huber.mean())

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "q": ("float32*", "in"),
            "actions": ("int32*", "in"),
            "rewards": ("float32*", "in"),
            "dones": ("uint8*", "in"),
            "q_next_online": ("float32*", "in"),
            "q_next_target": ("float32*", "in"),
            "td_errors": ("float32*", "out"),
            "loss": ("float32*", "out"),
            "gamma": ("float", "in"),
            "kappa": ("float", "in"),
            "B": ("int", "in"),
            "A": ("int", "in"),
        }

    def _test(
        self,
        B,
        A,
        gamma=0.99,
        kappa=1.0,
        p_done=0.05,
        std=1.0,
        q=None,
        actions=None,
        rewards=None,
        dones=None,
        q_next_online=None,
        q_next_target=None,
    ):
        def given(x, default, dtype=torch.float32):
            # None: the default random spec; a list: those exact values; else a spec or tensor.
            if x is None:
                return default
            if isinstance(x, list):
                return torch.tensor(x, device=self.device, dtype=dtype)
            return x

        return {
            "q": given(q, Normal((B, A), 0.0, std)),
            "actions": given(actions, Integers((B,), 0, A), torch.int32),
            "rewards": given(rewards, Normal((B,), 0.0, std)),
            "dones": given(dones, Bernoulli((B,), p_done), torch.uint8),
            "q_next_online": given(q_next_online, Normal((B, A), 0.0, std)),
            "q_next_target": given(q_next_target, Normal((B, A), 0.0, std)),
            "td_errors": Empty((B,)),
            "loss": Empty((1,)),
            "gamma": gamma,
            "kappa": kappa,
            "B": B,
            "A": A,
        }

    def _randn(self, shape, seed):
        # For tests that need two inputs built from the same random numbers.
        g = torch.Generator(device=self.device).manual_seed(seed)
        return torch.randn(shape, generator=g, device=self.device)

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            3,
            gamma=0.5,
            kappa=2.0,
            q=[[1.0, 2.0, 0.5], [0.0, -1.0, 3.0], [2.0, 2.0, 1.0], [0.5, 1.5, -2.0]],
            actions=[1, 2, 0, 2],
            rewards=[1.0, 0.0, -1.0, 1.0],
            dones=[0, 0, 1, 0],
            q_next_online=[[0.5, 1.5, 1.0], [2.0, 2.0, 0.0], [1.0, 0.0, 3.0], [-1.0, -0.5, -3.0]],
            q_next_target=[[2.0, 0.5, 3.0], [1.0, 4.0, -1.0], [5.0, 5.0, 5.0], [0.0, -2.0, 1.0]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, confirmed by a separate float64 NumPy script:
        # next actions [1, 0, 2, 1], td_errors [0.75, 2.5, 3, -2], loss 2.3203125.
        tests.append(self.generate_example_test())
        # One transition, one action (hand-checked): y = 0.5 + 0.9 * 2 = 2.3, td = -0.8,
        # loss = 0.5 * 0.64 = 0.32.
        tests.append(
            self._test(
                1,
                1,
                gamma=0.9,
                q=[[1.5]],
                actions=[0],
                rewards=[0.5],
                dones=[0],
                q_next_online=[[-3.0]],
                q_next_target=[[2.0]],
            )
        )
        # One terminal transition with large next-state values: y must be the reward alone.
        tests.append(self._test(1, 18, dones=[1], q_next_target=Constant((1, 18), 20.0), std=2.0))
        # Half the transitions terminal, next values far from zero: catches ignoring dones and
        # the inverted mask (bootstrapping exactly on the terminal transitions).
        tests.append(self._test(4096, 18, p_done=0.5, q_next_target=Normal((4096, 18), 5.0, 2.5)))
        # Integer-valued online values in {0, 1, 2}: about six tied maxima per row. Catches
        # breaking ties toward the highest index (a >= in the scan instead of >).
        tests.append(
            self._test(1000, 18, q_next_online=Integers((1000, 18), 0, 3, dtype="float32"))
        )
        # Every online value -1: each row is a full tie, so the next action is always 0. The
        # values are negative and A = 5 is not a power of two: catches padding the action
        # dimension with 0 (instead of -inf) in a power-of-two tile, which selects a padded column.
        tests.append(self._test(999, 5, q_next_online=Constant((999, 5), -1.0)))
        # The target network's greedy action is the online network's worst one
        # (q_next_target = -q_next_online), so Double DQN and DQN disagree on every row. Catches
        # vanilla DQN (max of q_next_target) and swapping the roles of the two networks.
        x = self._randn((777, 6), seed=4)
        tests.append(self._test(777, 6, q_next_online=x, q_next_target=-x))
        # TD errors exactly at the Huber threshold, and on both sides of it, with kappa = 0.5 (all
        # values exact in float32). Every row: next action 0, y = 0 + 0.5 * 1 = 0.5, and the taken
        # Q-value is 0.5 + td for td in [-1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2], so
        # loss = (0.375 + 0.125 + 0.03125 + 0 + 0.03125 + 0.125 + 0.375 + 0.875) / 8 = 0.2421875.
        # At |td| = kappa both branches give kappa^2 / 2. Catches smooth L1 (Huber / kappa),
        # kappa * |td| - kappa / 2, and clipping the TD error before squaring it.
        tests.append(
            self._test(
                8,
                2,
                gamma=0.5,
                kappa=0.5,
                q=[
                    [-0.5, 9.0],
                    [9.0, 0.0],
                    [0.25, 9.0],
                    [9.0, 0.5],
                    [0.75, 9.0],
                    [9.0, 1.0],
                    [1.5, 9.0],
                    [9.0, 2.5],
                ],
                actions=[0, 1, 0, 1, 0, 1, 0, 1],
                rewards=[0.0] * 8,
                dones=[0] * 8,
                q_next_online=[[1.0, 0.0]] * 8,
                q_next_target=[[1.0, -9.0]] * 8,
            )
        )
        # kappa = 100: every TD error is in the quadratic branch (half the mean squared error).
        tests.append(self._test(2000, 18, kappa=100.0, std=2.5))
        # kappa = 0.01: nearly every TD error is in the linear branch. With the test above,
        # catches smooth_l1_loss with its default beta = 1 (ignoring kappa).
        tests.append(self._test(2000, 9, kappa=0.01, std=2.5))
        # gamma = 0: no bootstrapping at all, y = r (CartPole's two actions).
        tests.append(self._test(500, 2, gamma=0.0))
        # gamma = 1, and A = 33 leaves a 31-column tail in a 64-wide tile.
        tests.append(self._test(1025, 33, gamma=1.0, p_done=0.1))
        # All zeros: td_errors and loss are exactly 0, and every next action is 0.
        tests.append(
            self._test(
                64,
                4,
                q=Constant((64, 4), 0.0),
                rewards=Constant((64,), 0.0),
                dones=Constant((64,), 0, dtype="uint8"),
                q_next_online=Constant((64, 4), 0.0),
                q_next_target=Constant((64, 4), 0.0),
            )
        )
        # Everything negative (per-step penalties).
        B, A = 1234, 7
        tests.append(
            self._test(
                B,
                A,
                q=Uniform((B, A), -20.0, -1.0),
                rewards=Uniform((B,), -2.0, -1.0),
                q_next_online=Uniform((B, A), -20.0, -1.0),
                q_next_target=Uniform((B, A), -20.0, -1.0),
            )
        )
        # Online values increase along the row and every taken action is A - 1: both indices are
        # the last column. Catches a scan or a mask that stops one action short, and gathers with
        # a wrong index: a row stride of the padded width instead of A, or no row offset b * A.
        B, A = 333, 7
        tests.append(
            self._test(
                B,
                A,
                actions=Constant((B,), A - 1, dtype="int32"),
                q_next_online=torch.arange(A, dtype=torch.float32, device=self.device).repeat(B, 1),
            )
        )
        # A realistic minibatch: Nature DQN's 32 Atari transitions with 18 actions.
        tests.append(self._test(32, 18, p_done=0.1))
        # Block tails and many partial sums.
        tests.append(self._test(100003, 3, std=2.0))
        # More rows than one sweep of 1,024 blocks of 256 threads: catches a reduction that
        # forgets the grid-stride loop. Also the first size at which one float atomicAdd per
        # transition (a single serial accumulator) drifts beyond the loss tolerance (~5x).
        tests.append(self._test(300001, 4, gamma=0.97, kappa=2.0, std=2.0))
        # The largest action space, with a tail of rows.
        tests.append(self._test(2049, 256, kappa=1.5))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # 2^20 Atari transitions (18 actions): 240 MB of tensors. Only the online next-state row
        # must be read in full; the bandwidth floor is computed in the editorial.
        return self._test(1048576, 18, gamma=0.99, kappa=1.0, p_done=0.01)
