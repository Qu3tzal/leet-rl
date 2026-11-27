import math
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, Uniform

# The hypernetwork parameters, in signature order, with the shape of each one.
WEIGHTS = {
    "hyper_w1_weight": lambda A, S, E: (S, A * E),
    "hyper_w1_bias": lambda A, S, E: (A * E,),
    "hyper_b1_weight": lambda A, S, E: (S, E),
    "hyper_b1_bias": lambda A, S, E: (E,),
    "hyper_wf_weight": lambda A, S, E: (S, E),
    "hyper_wf_bias": lambda A, S, E: (E,),
    "v1_weight": lambda A, S, E: (S, E),
    "v1_bias": lambda A, S, E: (E,),
    "v2_weight": lambda A, S, E: (E,),
    "v2_bias": lambda A, S, E: (1,),
}


class Challenge(ChallengeBase):
    name = "QMIX Mixing Network"
    tags = ["Multi-Agent"]
    # Everything is float32 (the runner disables TF32), so implementations differ only in the
    # order of their float32 sums: S <= 1,024 terms per generated weight, then A and E terms.
    # Errors grow with the magnitude of q_tot: measured against float64, the reference and four
    # independent float32 kernels stay within 4e-7 * max|q_tot| on every test, and use at most
    # 12% of atol + rtol * |q_tot| relative to each other. The worst float32 order (every sum
    # over S accumulated sequentially) uses at most 17% over 9 seeds of every test, and a
    # 3xTF32 matmul (error-compensated TF32) passes. A plain TF32 matmul uses 37x to 175x of it,
    # bf16 GEMMs fail 13 of 17 tests, and every wrong convention (layout, a missing abs, relu for
    # elu, a bias outside the activation) misses by 1e-2 or more.
    atol = 1e-4
    rtol = 1e-5

    def reference_impl(
        self,
        agent_qs: torch.Tensor,
        states: torch.Tensor,
        hyper_w1_weight: torch.Tensor,
        hyper_w1_bias: torch.Tensor,
        hyper_b1_weight: torch.Tensor,
        hyper_b1_bias: torch.Tensor,
        hyper_wf_weight: torch.Tensor,
        hyper_wf_bias: torch.Tensor,
        v1_weight: torch.Tensor,
        v1_bias: torch.Tensor,
        v2_weight: torch.Tensor,
        v2_bias: torch.Tensor,
        q_tot: torch.Tensor,
        B: int,
        A: int,
        S: int,
        E: int,
    ):
        assert agent_qs.shape == (B, A) and states.shape == (B, S) and q_tot.shape == (B,)
        params = dict(
            hyper_w1_weight=hyper_w1_weight,
            hyper_w1_bias=hyper_w1_bias,
            hyper_b1_weight=hyper_b1_weight,
            hyper_b1_bias=hyper_b1_bias,
            hyper_wf_weight=hyper_wf_weight,
            hyper_wf_bias=hyper_wf_bias,
            v1_weight=v1_weight,
            v1_bias=v1_bias,
            v2_weight=v2_weight,
            v2_bias=v2_bias,
        )
        for name, t in params.items():
            assert t.shape == WEIGHTS[name](A, S, E), name
        for t in (agent_qs, states, q_tot, *params.values()):
            assert t.dtype == torch.float32

        # pymarl's QMixer.forward (hypernet_layers = 1), one PyTorch operation at a time. Each
        # nn.Linear is x @ W + b with W stored [in, out]. The generated first-layer weights are
        # the largest tensor: [B, A * E], read as [B, A, E] (agent-major columns).
        w1 = torch.abs(torch.addmm(hyper_w1_bias, states, hyper_w1_weight)).view(B, A, E)
        b1 = torch.addmm(hyper_b1_bias, states, hyper_b1_weight).view(B, 1, E)
        hidden = F.elu(torch.bmm(agent_qs.view(B, 1, A), w1) + b1)  # [B, 1, E]
        w_final = torch.abs(torch.addmm(hyper_wf_bias, states, hyper_wf_weight)).view(B, E, 1)
        v = torch.relu(torch.addmm(v1_bias, states, v1_weight)) @ v2_weight + v2_bias  # [B]
        q_tot.copy_(torch.bmm(hidden, w_final).view(B) + v)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "agent_qs": ("float32*", "in"),
            "states": ("float32*", "in"),
            **{name: ("float32*", "in") for name in WEIGHTS},
            "q_tot": ("float32*", "out"),
            "B": ("int", "in"),
            "A": ("int", "in"),
            "S": ("int", "in"),
            "E": ("int", "in"),
        }

    def _test(self, B, A, S, E, agent_qs=None, states=None, q_mean=0.5, q_std=2.0, **given):
        """Random inputs by default: N(q_mean, q_std) agent Q-values, N(0, 1) states, and every
        layer initialized like nn.Linear (uniform in +-1/sqrt(fan_in)). Keyword arguments replace
        any input by a fixed value (a nested list or a TensorSpec)."""

        def value(x):
            if x is None or not isinstance(x, (list, tuple)):
                return x
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        test = {
            "agent_qs": Normal((B, A), q_mean, q_std) if agent_qs is None else value(agent_qs),
            "states": Normal((B, S)) if states is None else value(states),
        }
        for name, shape in WEIGHTS.items():
            fan_in = E if name.startswith("v2") else S
            bound = 1.0 / math.sqrt(fan_in)
            spec = given.get(name)
            test[name] = Uniform(shape(A, S, E), -bound, bound) if spec is None else value(spec)
        test.update({"q_tot": Empty((B,)), "B": B, "A": A, "S": S, "E": E})
        return test

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            2,
            2,
            2,
            agent_qs=[[1.0, 2.0], [-1.0, 0.5]],
            states=[[1.0, 0.0], [0.5, -1.0]],
            hyper_w1_weight=[[0.5, -1.0, 0.0, 1.0], [1.0, 0.5, -0.5, 0.0]],
            hyper_w1_bias=[0.0, 0.5, 0.0, -0.5],
            hyper_b1_weight=[[0.25, 0.0], [0.0, 1.0]],
            hyper_b1_bias=[-1.0, 0.0],
            hyper_wf_weight=[[1.0, 0.0], [0.0, -1.0]],
            hyper_wf_bias=[0.0, 0.5],
            v1_weight=[[1.0, -1.0], [0.5, 0.5]],
            v1_bias=[0.0, 0.0],
            v2_weight=[1.0, -0.5],
            v2_bias=[0.25],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example: q_tot = [1.778801, -1.288885] (float64 NumPy agrees). Sample 1
        # has negative first-layer pre-activations, so it goes through elu's exp branch.
        tests.append(self.generate_example_test())
        # One agent, one state feature, one embedding unit, hand-checked: w1 = |2 * -1 + 0.5| =
        # 1.5, b1 = 2 - 6 = -4, w_final = |-1| = 1, V = 2 * relu(2 - 1) - 0.5 = 1.5, so
        # q_tot = elu(3 * 1.5 - 4) + 1.5 = 2 and elu(-1 * 1.5 - 4) + 1.5 = e^-5.5 + 0.5 = 0.504087.
        tests.append(
            self._test(
                2,
                1,
                1,
                1,
                agent_qs=[[3.0], [-1.0]],
                states=[[2.0], [2.0]],
                hyper_w1_weight=[[-1.0]],
                hyper_w1_bias=[0.5],
                hyper_b1_weight=[[1.0]],
                hyper_b1_bias=[-6.0],
                hyper_wf_weight=[[-0.5]],
                hyper_wf_bias=[0.0],
                v1_weight=[[1.0]],
                v1_bias=[-1.0],
                v2_weight=[2.0],
                v2_bias=[-0.5],
            )
        )
        # A single sample.
        tests.append(self._test(1, 4, 12, 8))
        # A single agent: QMIX degenerates to a monotonic function of that agent's Q-value.
        tests.append(self._test(100, 1, 16, 8))
        # A single embedding unit: E = 1 leaves a block tail in every embedding tile.
        tests.append(self._test(257, 4, 24, 1))
        # All-zero states: every generated quantity is its bias alone. Catches |s W| + b in place
        # of |s W + b| (biases of both signs).
        tests.append(self._test(64, 3, 10, 8, states=Constant((64, 10), 0.0)))
        # All-zero agent Q-values: hidden = elu(b1(s)), the mixing weights do not matter.
        tests.append(self._test(50, 6, 20, 16, agent_qs=Constant((50, 6), 0.0)))
        # Only negative agent Q-values: nearly every pre-activation is negative. Catches relu (or
        # no activation) in place of elu, whose negative branch is exp(x) - 1.
        tests.append(self._test(500, 5, 40, 16, agent_qs=Uniform((500, 5), -10.0, -0.5)))
        # S = E and A = 1 make every hypernetwork matrix square. Catches states @ W.T (the
        # nn.Linear [out, in] storage) in place of states @ W: shapes no longer give it away.
        tests.append(self._test(200, 1, 32, 32))
        # One-hot agent Q-values: sample b only uses agent b % 8's block of generated weights.
        # Catches reading w1 as [B, E, A] instead of [B, A, E], or a wrong agent stride.
        onehot = [[5.0 * (a == b % 8) for a in range(8)] for b in range(96)]
        tests.append(self._test(96, 8, 32, 16, agent_qs=onehot))
        # Non-power-of-two sizes: tails in the sample, agent, state and embedding dimensions.
        tests.append(self._test(1000, 5, 100, 20))
        # E > 32 and a long state vector.
        tests.append(self._test(777, 3, 300, 50))
        # The largest A, S and E allowed.
        tests.append(self._test(129, 32, 1024, 64))
        # Large magnitudes: agent Q-values around SMAC's returns (up to ~20 and beyond), so q_tot
        # reaches ~2,000 and the relative tolerance matters.
        tests.append(self._test(2048, 10, 64, 32, q_mean=10.0, q_std=10.0))
        # A pymarl training batch on SMAC's 8m map: 32 episodes x 120 steps, 8 agents, a
        # 168-dimensional state, mixing_embed_dim = 32. A TF32 matmul fails here.
        tests.append(self._test(3840, 8, 168, 32))
        # Many samples with a tail (20,001 = 156 x 128 + 33).
        tests.append(self._test(20001, 8, 128, 32))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(131072, 8, 128, 32)
