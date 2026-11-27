from typing import Any, Dict, List

import torch

from core.challenge_base import (
    ChallengeBase,
    Constant,
    Empty,
    Integers,
    Normal,
    TensorSpec,
    Uniform,
)

FLT_MAX = torch.finfo(torch.float32).max


def f32(x: float) -> float:
    """The float32 value nearest to x, as a Python float (exactly representable in float32)."""
    return float(torch.tensor(x, dtype=torch.float32))


def f32_next(x: float, toward: float) -> float:
    """The float32 neighbor of x (a float32 value) in the direction of `toward`: one ulp away."""
    x, toward = torch.tensor(x, dtype=torch.float32), torch.tensor(toward, dtype=torch.float32)
    return float(torch.nextafter(x, toward))


class OneOf(TensorSpec):
    """Elements drawn uniformly from a few given values: exact ties, values one ulp apart,
    uniforms exactly at epsilon. Lazy like the core specs, so the runner's per-test seed applies."""

    def __init__(self, shape, values, dtype="float32"):
        super().__init__(shape, dtype)
        self.values = list(values)

    def materialize(self, device):
        values = torch.tensor(self.values, device=device, dtype=self.dtype)
        return values[torch.randint(len(self.values), self.shape, device=device)]


class Challenge(ChallengeBase):
    name = "Epsilon-Greedy Action Selection"
    tags = ["DQN", "Q-Learning"]
    # Actions are integers and are compared exactly. No rounding can make two correct solutions
    # disagree: the argmax only compares the given float32 values (ties go to the lowest index)
    # and the coin flip compares a float32 uniform with epsilon, which is exactly representable
    # in float32 in every test. So there is one right answer, bit for bit.
    atol = 0.0
    rtol = 0.0

    def reference_impl(
        self,
        q_values: torch.Tensor,
        uniforms: torch.Tensor,
        random_actions: torch.Tensor,
        actions: torch.Tensor,
        epsilon: float,
        B: int,
        A: int,
    ):
        assert q_values.shape == (B, A)
        assert uniforms.shape == random_actions.shape == actions.shape == (B,)
        assert q_values.dtype == uniforms.dtype == torch.float32
        assert random_actions.dtype == actions.dtype == torch.int32

        greedy = torch.argmax(q_values, dim=1)  # documented to return the first maximal index
        explore = uniforms < epsilon  # strictly less: epsilon = 0 never explores
        actions.copy_(torch.where(explore, random_actions.long(), greedy))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "q_values": ("float32*", "in"),
            "uniforms": ("float32*", "in"),
            "random_actions": ("int32*", "in"),
            "actions": ("int32*", "out"),
            "epsilon": ("float", "in"),
            "B": ("int", "in"),
            "A": ("int", "in"),
        }

    def _test(self, B, A, epsilon, q_values=None, uniforms=None, random_actions=None):
        """Inputs default to Gaussian Q-values, uniforms in [0, 1) and uniform random actions.
        Each may instead be a lazy spec or a nested list of values."""

        def given(x, default, dtype):
            if x is None:
                return default
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "q_values": given(q_values, Normal((B, A)), torch.float32),
            "uniforms": given(uniforms, Uniform((B,)), torch.float32),
            "random_actions": given(random_actions, Integers((B,), 0, A), torch.int32),
            "actions": Empty((B,), "int32"),
            "epsilon": epsilon,
            "B": B,
            "A": A,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            3,
            0.5,
            q_values=[[0.5, 2.0, -1.0], [3.0, -2.0, 3.0], [1.0, 4.0, 0.0], [-3.0, -1.5, -1.5]],
            uniforms=[0.9, 0.7, 0.1, 0.5],
            random_actions=[0, 1, 2, 0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example: actions [1, 0, 2, 1] (greedy, greedy with a tie, random, and a
        # uniform exactly equal to epsilon, which is greedy with a tie).
        tests.append(self.generate_example_test())
        # Hand-checked corner rows, expected actions [0, 0, 0, 2, 0, 1]:
        #   -0.0 and +0.0 are equal, so they tie and index 0 wins (an order-preserving integer key
        #   trick ranks -0.0 below +0.0 and answers 1, and so does torch.topk, which orders by
        #   bit pattern and is caught only by this row); rows of -FLT_MAX catch a best index
        #   initialized to -1 or A; FLT_MAX ties; u = 0 explores even though action 3 is greedy.
        tests.append(
            self._test(
                6,
                4,
                0.5,
                q_values=[
                    [-0.0, 0.0, -1.0, -2.0],
                    [0.0, -0.0, 0.0, -0.0],
                    [-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX],
                    [-FLT_MAX, -FLT_MAX, -3.0e38, -FLT_MAX],
                    [FLT_MAX, 1.0, FLT_MAX, 0.0],
                    [1.0, 2.0, 3.0, 4.0],
                ],
                uniforms=[0.75, 0.6, 0.9, 0.5, f32_next(1.0, 0.0), 0.0],
                random_actions=[3, 2, 1, 0, 3, 1],
            )
        )
        # Minimal size: one environment with a single action.
        tests.append(self._test(1, 1, 0.5))
        # A = 1 on many rows: the only action is 0 on both branches (catches kernels that read
        # past a one-element row, by assuming A >= 2 or by loading pairs of floats).
        tests.append(self._test(1000, 1, 0.5))
        # One environment with the 18 Atari actions.
        tests.append(self._test(1, 18, 0.25))
        # epsilon = 0 is purely greedy, even where a uniform is exactly 0 (catches u <= epsilon).
        tests.append(self._test(2048, 18, 0.0, uniforms=OneOf((2048,), [0.0, 0.25, 0.5, 0.75])))
        # epsilon = 1 always explores, even for the largest float32 below 1 (catches comparing in
        # float16 or bfloat16, where 0.99999994 rounds up to 1).
        tests.append(
            self._test(2048, 18, 1.0, uniforms=OneOf((2048,), [0.0, 0.5, f32_next(1.0, 0.0)]))
        )
        # Uniforms exactly at epsilon and one ulp on either side; this epsilon (float32 of 0.3)
        # uses all 24 mantissa bits. Catches u <= epsilon and an epsilon rounded to lower precision.
        eps = f32(0.3)
        tests.append(
            self._test(
                4096,
                18,
                eps,
                uniforms=OneOf((4096,), [f32_next(eps, 0.0), eps, f32_next(eps, 1.0)]),
            )
        )
        # Integer-valued Q-values: repeated maxima at random positions in most rows. Catches
        # ties broken toward the highest index, or by whichever thread finished last.
        tests.append(self._test(3000, 18, 0.25, q_values=OneOf((3000, 18), [0.0, 1.0, 2.0, 3.0])))
        # The same in long rows (several elements per thread): catches warp reductions that keep
        # a lane's own candidate on equal values instead of the lower index.
        tests.append(self._test(257, 100, 0.25, q_values=OneOf((257, 100), [0.0, 1.0, 2.0, 3.0])))
        # All-zero Q-values (a zero-initialized head): every action ties, the answer is 0.
        tests.append(self._test(1000, 18, 0.5, q_values=Constant((1000, 18), 0.0)))
        # All negative, with A not a power of two: catches a running max started at 0, and masked
        # (padding) lanes filled with 0 instead of -inf, which wins with an index >= A.
        tests.append(self._test(1000, 18, f32(0.1), q_values=Uniform((1000, 18), -1.0e6, -1.0)))
        # Huge positive values: catches float16 (overflows to inf, so everything ties) and
        # bfloat16 (8 mantissa bits, so many values tie).
        tests.append(self._test(1000, 18, f32(0.1), q_values=Uniform((1000, 18), 1.0e38, 3.0e38)))
        # Huge negative values: catches a finite "minus infinity" sentinel such as -1e30 or -1e38.
        tests.append(self._test(1000, 18, f32(0.1), q_values=Uniform((1000, 18), -3.0e38, -1.0e38)))
        # Values one ulp (7.5e-9) apart near 0.1: a reduced-precision copy (bfloat16, float16,
        # TF32) turns them into ties, and so does a softmax: exp(-7.5e-9) rounds to exactly 1.
        x = f32(0.1)
        near = [x, f32_next(x, 1.0), f32_next(f32_next(x, 1.0), 1.0)]
        tests.append(self._test(2048, 18, 0.25, q_values=OneOf((2048, 18), near)))
        # A exactly one warp (a power of two, so no padding columns), then non-power-of-two
        # shapes that leave block tails, with A just under and just over a warp.
        tests.append(self._test(513, 32, 0.125))
        tests.append(self._test(1023, 31, 0.75))
        tests.append(self._test(4099, 33, f32(0.05)))
        # Long rows: the largest A, and a large non-power-of-two A.
        tests.append(self._test(64, 4096, 0.5))
        tests.append(self._test(300, 1000, f32(0.05)))
        # A realistic acting step: 4,096 Atari environments at CleanRL's final epsilon of 0.01.
        tests.append(self._test(4096, 18, f32(0.01)))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # Midway through DQN's linear annealing of epsilon from 1: half the rows explore.
        return self._test(3_000_000, 18, 0.5)
