import math
from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty

# Every hidden pre-activation of a test is either exactly 0 (integer-valued tests, where float32
# arithmetic is exact) or at least REL_MARGIN * (sum of the absolute values of its terms) away
# from 0. The float32 rounding of a pre-activation is ~1e-7 of that sum, so a careful float32
# solution and the float64 reference always agree on every ReLU mask.
REL_MARGIN = 2e-5


class Challenge(ChallengeBase):
    name = "Deterministic Policy Gradient"
    tags = ["DDPG", "Actor-Critic"]
    # The loss is a mean over B, so every gradient is (1/B) * sum_b (per-sample term): its size
    # does not grow with B, and float32 summation in any order (tree, blocked, atomics) stays
    # within ~1e-6 of the mean absolute per-sample term. The test networks are initialized with
    # 1/sqrt(fan_in) weights, so gradients are ~1e-3..1e-1 and losses O(1): rtol 1e-4 with atol
    # 1e-6 leaves a 10-100x margin over float32 noise, while a missing term, a wrong mask or a
    # wrong scale is off by far more.
    atol = 1e-6
    rtol = 1e-4

    def reference_impl(
        self,
        states: torch.Tensor,
        Wa1: torch.Tensor,
        ba1: torch.Tensor,
        Wa2: torch.Tensor,
        ba2: torch.Tensor,
        Wq1: torch.Tensor,
        bq1: torch.Tensor,
        wq2: torch.Tensor,
        bq2: torch.Tensor,
        actor_loss: torch.Tensor,
        grad_Wa1: torch.Tensor,
        grad_ba1: torch.Tensor,
        grad_Wa2: torch.Tensor,
        grad_ba2: torch.Tensor,
        max_action: float,
        B: int,
        S: int,
        D: int,
        H: int,
    ):
        assert states.shape == (B, S)
        assert Wa1.shape == grad_Wa1.shape == (S, H)
        assert ba1.shape == grad_ba1.shape == bq1.shape == wq2.shape == (H,)
        assert Wa2.shape == grad_Wa2.shape == (H, D)
        assert ba2.shape == grad_ba2.shape == (D,)
        assert Wq1.shape == (S + D, H)
        assert bq2.shape == actor_loss.shape == (1,)
        for t in (states, Wa1, ba1, Wa2, ba2, Wq1, bq1, wq2, bq2):
            assert t.dtype == torch.float32
        for t in (actor_loss, grad_Wa1, grad_ba1, grad_Wa2, grad_ba2):
            assert t.dtype == torch.float32

        with torch.enable_grad():
            # Only the actor's parameters require gradients: the critic is frozen.
            actor = [p.detach().double().requires_grad_() for p in (Wa1, ba1, Wa2, ba2)]
            wa1, b1, wa2, b2 = actor
            wq1, c1, wq2_, c2 = (p.double() for p in (Wq1, bq1, wq2, bq2))
            s = states.double()
            a = max_action * torch.tanh(torch.relu(s @ wa1 + b1) @ wa2 + b2)
            q = torch.relu(torch.cat([s, a], dim=1) @ wq1 + c1) @ wq2_ + c2
            loss = -q.mean()
            grads = torch.autograd.grad(loss, actor)
        actor_loss.copy_(loss.detach().reshape(1))
        for out, g in zip((grad_Wa1, grad_ba1, grad_Wa2, grad_ba2), grads):
            out.copy_(g)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "states": ("float32*", "in"),
            "Wa1": ("float32*", "in"),
            "ba1": ("float32*", "in"),
            "Wa2": ("float32*", "in"),
            "ba2": ("float32*", "in"),
            "Wq1": ("float32*", "in"),
            "bq1": ("float32*", "in"),
            "wq2": ("float32*", "in"),
            "bq2": ("float32*", "in"),
            "actor_loss": ("float32*", "out"),
            "grad_Wa1": ("float32*", "out"),
            "grad_ba1": ("float32*", "out"),
            "grad_Wa2": ("float32*", "out"),
            "grad_ba2": ("float32*", "out"),
            "max_action": ("float", "in"),
            "B": ("int", "in"),
            "S": ("int", "in"),
            "D": ("int", "in"),
            "H": ("int", "in"),
        }

    # ------------------------------------------------------------------ test construction
    def _normal_states(self, S):
        return lambda n: torch.randn((n, S), device=self.device)

    def _integers(self, shape, low, high):
        return torch.randint(low, high, shape, device=self.device).float()

    def _test(self, B, S, D, H, max_action=1.0, states=None, actor_out_scale=1.0, **given):
        """Random networks with 1/sqrt(fan_in) Gaussian weights and biases, unless given.

        `states` is a list of rows (fixed), or a function n -> [n, S] tensor that draws rows
        (default: standard normal), which is also used to redraw rows too close to a ReLU kink.
        """

        def param(name, shape, fan_in, scale=1.0):
            if name in given:
                v = given[name]
                v = v if torch.is_tensor(v) else torch.tensor(v, device=self.device)
                assert v.shape == shape, name
                return v.float()
            return torch.randn(shape, device=self.device) * (scale / math.sqrt(fan_in))

        sampler = self._normal_states(S) if states is None else states
        if callable(sampler):
            s = sampler(B)
        else:
            s, sampler = torch.tensor(states, device=self.device, dtype=torch.float32), None
        assert s.shape == (B, S)
        p = {
            "Wa1": param("Wa1", (S, H), S),
            "ba1": param("ba1", (H,), S),
            "Wa2": param("Wa2", (H, D), H, actor_out_scale),
            "ba2": param("ba2", (D,), H),
            "Wq1": param("Wq1", (S + D, H), S + D),
            "bq1": param("bq1", (H,), S + D),
            "wq2": param("wq2", (H,), H),
            "bq2": param("bq2", (1,), 1),
        }
        redraw = [k for k in ("ba1", "bq1") if k not in given]
        self._keep_relu_margin(s, p, max_action, S, sampler, redraw)
        return {
            "states": s,
            **p,
            "actor_loss": Empty((1,)),
            "grad_Wa1": Empty((S, H)),
            "grad_ba1": Empty((H,)),
            "grad_Wa2": Empty((H, D)),
            "grad_ba2": Empty((D,)),
            "max_action": max_action,
            "B": B,
            "S": S,
            "D": D,
            "H": H,
        }

    @staticmethod
    def _preactivations(s, p, max_action, S):
        """Both hidden pre-activations in float64, with the sums of the absolute values of their
        terms (the scale of their float32 rounding error)."""
        s = s.double()
        Wa1, ba1, Wa2, ba2, Wq1, bq1 = (
            p[k].double() for k in ("Wa1", "ba1", "Wa2", "ba2", "Wq1", "bq1")
        )
        z1 = s @ Wa1 + ba1
        m1 = s.abs() @ Wa1.abs() + ba1.abs()
        a = max_action * torch.tanh(torch.relu(z1) @ Wa2 + ba2)
        zq = s @ Wq1[:S] + a @ Wq1[S:] + bq1
        mq = s.abs() @ Wq1[:S].abs() + a.abs() @ Wq1[S:].abs() + bq1.abs()
        return z1, m1, zq, mq

    def _keep_relu_margin(self, s, p, max_action, S, sampler, redraw):
        """Redraws the state rows (or, for fixed states, the bias columns) whose pre-activations
        are nonzero but within rounding error of 0, so that no ReLU mask depends on rounding."""
        for _ in range(50):
            z1, m1, zq, mq = self._preactivations(s, p, max_action, S)
            bad1 = (z1 != 0) & (z1.abs() < REL_MARGIN * m1)
            badq = (zq != 0) & (zq.abs() < REL_MARGIN * mq)
            if not (bad1.any() or badq.any()):
                return
            if sampler is not None:
                rows = (bad1 | badq).any(dim=1).nonzero().squeeze(1)
                s[rows] = sampler(len(rows))
                continue
            for name, bad, fan_in in (("ba1", bad1, S), ("bq1", badq, p["Wq1"].shape[0])):
                cols = bad.any(dim=0)
                if cols.any():
                    assert name in redraw, f"fixed test input too close to a ReLU kink ({name})"
                    p[name][cols] = torch.randn(int(cols.sum()), device=s.device) / fan_in**0.5
        raise RuntimeError("could not keep the test inputs away from the ReLU kinks")

    # ------------------------------------------------------------------ tests
    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            2,
            1,
            2,
            max_action=2.0,
            states=[[1.0, -1.0], [0.5, 2.0]],
            Wa1=[[1.0, -1.0], [0.5, 1.0]],
            ba1=[0.0, 0.5],
            Wa2=[[1.0], [-0.25]],
            ba2=[0.0],
            Wq1=[[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]],
            bq1=[0.0, 0.0],
            wq2=[1.0, 2.0],
            bq2=[0.5],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, also verified in float64 NumPy with finite differences:
        # actor_loss = -2.9505230, grad_Wa1 = [[-0.5764606, -0.0524968], [1.6263964, -0.2099872]],
        # grad_ba1 = [-0.3664734, -0.1049936], grad_Wa2 = [[0.2367376], [0.8399487]],
        # grad_ba2 = [-0.3664734].
        tests.append(self.generate_example_test())
        # Minimal sizes: one sample, one state feature, one action, one hidden unit (both active).
        # Checked independently in float64: z1 = 1.25, z2 = -0.5, a = -1.3863515,
        # zq = 2.6363515, actor_loss = -3.4545272, grad_Wa1 = -5.6624237,
        # grad_ba1 = -2.8312118, grad_Wa2 = 4.4237685, grad_ba2 = 3.5390148.
        tests.append(
            self._test(
                1,
                1,
                1,
                1,
                max_action=3.0,
                states=[[2.0]],
                Wa1=[[0.5]],
                ba1=[0.25],
                Wa2=[[-0.8]],
                ba2=[0.5],
                Wq1=[[0.5], [-1.0]],
                bq1=[0.25],
                wq2=[1.5],
                bq2=[-0.5],
            )
        )
        # One sample of a realistic network: the mean over the batch is that sample.
        tests.append(self._test(1, 17, 6, 256))
        # All-zero states: every row is the same and grad_Wa1 = states^T delta is exactly 0.
        tests.append(self._test(16, 8, 2, 32, states=[[0.0] * 8] * 16))
        # Negative states only.
        tests.append(
            self._test(
                96,
                9,
                3,
                48,
                max_action=1.5,
                states=lambda n: -0.5 - 2.5 * torch.rand((n, 9), device=self.device),
            )
        )
        # Saturating tanh: output biases put z2 near -150, -4, 2.5 and 300 in the four action
        # dimensions (+- a few units across samples), so tanh'(z2) ranges from exactly 0 to
        # moderate. Catches tanh written as (e^z - e^-z) / (e^z + e^-z), which overflows to NaN
        # past |z| = 88, and (with max_action = 2) a chain rule using 1 - a^2 for 1 - tanh^2.
        tests.append(
            self._test(
                512, 12, 4, 64, max_action=2.0, actor_out_scale=3.0, ba2=[-150.0, -4.0, 2.5, 300.0]
            )
        )
        # relu'(0) = 0 in the actor: integer states and first-layer weights make many actor
        # pre-activations exactly 0, in float32 as in float64. Catches masks written z >= 0.
        ints = lambda n: self._integers((n, 5), -2, 3)  # noqa: E731
        tests.append(
            self._test(
                64,
                5,
                3,
                32,
                max_action=1.5,
                states=ints,
                Wa1=self._integers((5, 32), -1, 2),
                ba1=self._integers((32,), -1, 2),
            )
        )
        # relu'(0) = 0 in the critic: a zero output layer makes every action exactly 0 (and
        # tanh'(0) = 1), and integer critic weights make many critic pre-activations exactly 0.
        tests.append(
            self._test(
                64,
                5,
                3,
                32,
                max_action=1.5,
                states=ints,
                Wa2=torch.zeros((32, 3), device=self.device),
                ba2=[0.0, 0.0, 0.0],
                Wq1=self._integers((8, 32), -1, 2),
                bq1=self._integers((32,), -1, 2),
            )
        )
        # S = D: the action rows Wq1[S:] and the state rows Wq1[:D] have the same shape, so
        # taking the wrong rows of the concatenated layer still runs; it must not pass.
        tests.append(self._test(40, 4, 4, 24, max_action=1.0))
        # max_action at the ends of its range: the actions are scaled, and so is dL/dtanh.
        tests.append(self._test(100, 6, 2, 64, max_action=10.0))
        tests.append(self._test(100, 6, 2, 64, max_action=0.01))
        # Non-power-of-two sizes that leave tails in every blocked dimension (Hopper-like).
        tests.append(self._test(1000, 11, 3, 300, max_action=1.0))
        # Humanoid-like scale with the DDPG paper's 400 hidden units.
        tests.append(self._test(333, 45, 17, 400, max_action=0.4))
        # The largest feature, action and hidden sizes.
        tests.append(self._test(64, 128, 32, 512, max_action=1.0))
        # A realistic DDPG minibatch (HalfCheetah: S = 17, D = 6).
        tests.append(self._test(256, 17, 6, 256, max_action=1.0))
        # A large batch: the gradients are means over 8,192 samples.
        tests.append(self._test(8192, 17, 6, 256, max_action=1.0))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(65536, 17, 6, 256, max_action=1.0)
