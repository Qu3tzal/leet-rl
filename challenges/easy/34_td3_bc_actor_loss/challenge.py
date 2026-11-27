from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, Uniform, compare


class Challenge(ChallengeBase):
    name = "TD3+BC Actor Loss"
    tags = ["TD3+BC", "Offline RL"]
    # loss: the reference sums in float64. A float32 tree or block-partial sum of 10^6-10^7 terms
    # is accurate to ~1e-6 relative, and the Q term -alpha * sum(q) / sum(|q|) is bounded by alpha,
    # so 1e-5 leaves a safe margin while any wrong normalization is off by a factor.
    # grad_actions: see check(); its tolerance is relative to the size of the two terms.
    atol = 1e-5
    rtol = 1e-5

    def reference_impl(
        self,
        q_pi: torch.Tensor,
        dq_da: torch.Tensor,
        pi_actions: torch.Tensor,
        data_actions: torch.Tensor,
        loss: torch.Tensor,
        grad_actions: torch.Tensor,
        alpha: float,
        B: int,
        D: int,
    ):
        assert q_pi.shape == (B,) and loss.shape == (1,)
        for t in (dq_da, pi_actions, data_actions, grad_actions):
            assert t.shape == (B, D)
        for t in (q_pi, dq_da, pi_actions, data_actions, loss, grad_actions):
            assert t.dtype == torch.float32

        q = q_pi.double()
        diff = pi_actions.double() - data_actions.double()
        # lambda normalizes the Q term by the batch's mean |Q|. It is a constant: the official
        # implementation detaches it, so no gradient flows through the normalizer.
        lmbda = alpha / q.abs().mean()
        # F.mse_loss(pi, action) averages over all B * D elements.
        loss.copy_(-lmbda * q.mean() + diff.square().mean())
        grad_actions.copy_(-lmbda / B * dq_da.double() + 2.0 / (B * D) * diff)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "q_pi": ("float32*", "in"),
            "dq_da": ("float32*", "in"),
            "pi_actions": ("float32*", "in"),
            "data_actions": ("float32*", "in"),
            "loss": ("float32*", "out"),
            "grad_actions": ("float32*", "out"),
            "alpha": ("float", "in"),
            "B": ("int", "in"),
            "D": ("int", "in"),
        }

    def check(
        self, test: Dict[str, Any], got: Dict[str, Any], expected: Dict[str, torch.Tensor]
    ) -> Optional[str]:
        error = compare("loss", got["loss"], expected["loss"], self.atol, self.rtol)
        if error:
            return error
        # grad_actions scales like 1 / B (about 1e-7 at the performance size), so any fixed atol
        # would accept all zeros. Each element is the sum of a Q term and a BC term that can
        # cancel, so float32 rounding is relative to the size of the terms, not of the result.
        # The tolerance is rtol times |lambda / B * dq_da| + 2 / (B D) * (|pi| + |data|).
        g, e = got["grad_actions"], expected["grad_actions"]
        if not torch.is_tensor(g):
            return f"grad_actions: expected a tensor, got {type(g).__name__}"
        if g.numel() != e.numel():
            return f"grad_actions: expected shape {tuple(e.shape)}, got {tuple(g.shape)}"
        B, D = test["B"], test["D"]
        lmbda = test["alpha"] / test["q_pi"].double().abs().mean()
        scale = lmbda / B * test["dq_da"].double().abs() + 2.0 / (B * D) * (
            test["pi_actions"].double().abs() + test["data_actions"].double().abs()
        )
        g, e = g.detach().reshape(e.shape).double(), e.double()
        err = (g - e).abs()
        bad = ~(err <= self.rtol * scale)  # NaN and inf are bad
        n_bad = int(bad.sum())
        if not n_bad:
            return None
        idx = tuple(torch.nonzero(bad)[0].tolist())
        return (
            f"grad_actions: {n_bad:,} of {e.numel():,} elements differ (tolerance {self.rtol:g} "
            f"times the size of the Q and BC terms). First at index {list(idx)}: "
            f"got {g[idx].item():.7g}, expected {e[idx].item():.7g}"
        )

    def _test(
        self,
        B,
        D,
        alpha=2.5,
        q_mean=0.0,
        q_std=1.0,
        q_pi=None,
        dq_da=None,
        pi_actions=None,
        data_actions=None,
    ):
        def given(x, default):
            # None: the default random spec; a list: those exact values; else a spec as given.
            if x is None:
                return default
            if isinstance(x, list):
                return torch.tensor(x, device=self.device, dtype=torch.float32)
            return x

        # Actions are tanh-squashed (the policy) or clipped (the dataset) to [-1, 1].
        return {
            "q_pi": given(q_pi, Normal((B,), q_mean, q_std)),
            "dq_da": given(dq_da, Normal((B, D))),
            "pi_actions": given(pi_actions, Uniform((B, D), -1.0, 1.0)),
            "data_actions": given(data_actions, Uniform((B, D), -1.0, 1.0)),
            "loss": Empty((1,)),
            "grad_actions": Empty((B, D)),
            "alpha": alpha,
            "B": B,
            "D": D,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            2,
            alpha=2.5,
            q_pi=[4.0, -2.0, 8.0, 6.0],
            dq_da=[[1.5, -2.0], [0.5, 0.0], [0.0, 4.0], [-1.0, 2.0]],
            pi_actions=[[0.5, -0.25], [0.0, 1.0], [-0.75, 0.5], [0.25, 0.0]],
            data_actions=[[0.0, 0.25], [0.0, 0.0], [0.25, 0.5], [-0.25, 0.0]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, confirmed in float64 NumPy and by autograd on the official loss:
        # lambda = 0.5, loss = -1.65625,
        # grad = [[-0.0625, 0.125], [-0.0625, 0.25], [-0.25, -0.5], [0.25, -0.25]].
        tests.append(self.generate_example_test())
        # One sample, one action dimension, negative Q (hand-checked): lambda = 2.5 / 3,
        # loss = 2.5 + 1 = 3.5, grad = -(2.5 / 3) * 2 + 2 * 1 = 1 / 3.
        tests.append(
            self._test(1, 1, q_pi=[-3.0], dq_da=[[2.0]], pi_actions=[[0.5]], data_actions=[[-0.5]])
        )
        # One sample with several action dimensions: the BC mean divides by D even when B = 1.
        tests.append(self._test(1, 6, q_mean=20.0, q_std=5.0))
        # D = 1 (Pendulum-like), with a tail: per-sample sums and means coincide here.
        tests.append(self._test(1000, 1))
        # alpha = 0 is pure behavior cloning. Catches the per-sample squared norm averaged over B
        # (the BC term summed over D: 17 times too large) and a missing factor 2 in the gradient.
        tests.append(self._test(300, 17, alpha=0.0))
        # Tiny mean |Q| makes lambda ~ 3e4 and the Q term dominate. Catches an epsilon added to the
        # denominator (the official code has none) and a missing 1 / B on the Q gradient.
        tests.append(self._test(4096, 6, q_std=1e-4))
        # All Q negative (per-step penalties, e.g. AntMaze with rewards shifted by -1). Catches
        # lambda = alpha / mean(Q) without the absolute value, which flips the sign of the Q term.
        tests.append(self._test(2000, 8, q_mean=-150.0, q_std=20.0))
        # Q of both signs around zero. Catches alpha / |mean(Q)| instead of alpha / mean(|Q|).
        tests.append(self._test(1500, 6, q_mean=0.5, q_std=10.0))
        # All Q positive. If lambda is not detached, the Q term -alpha * sum(Q) / sum(|Q|) is the
        # constant -alpha, so its gradient vanishes: catches the missing detach.
        tests.append(self._test(512, 3, q_mean=300.0, q_std=50.0))
        # dq_da = 0 and pi_actions = data_actions: loss = -alpha exactly, gradient exactly 0.
        tests.append(
            self._test(
                128,
                4,
                q_pi=Constant((128,), 1.0),
                dq_da=Constant((128, 4), 0.0),
                pi_actions=Constant((128, 4), 0.25),
                data_actions=Constant((128, 4), 0.25),
            )
        )
        # The largest alpha, and non-power-of-two sizes that leave block tails (5,439 elements).
        tests.append(self._test(777, 7, alpha=10.0, q_mean=3.0, q_std=2.0))
        tests.append(self._test(33333, 3, q_mean=-5.0, q_std=5.0))
        # The paper's minibatch: 256 transitions of HalfCheetah (6-dimensional actions).
        tests.append(self._test(256, 6, q_mean=400.0, q_std=100.0))
        # Large enough for many partial sums: Humanoid's 17-dimensional actions.
        tests.append(self._test(65536, 17, q_mean=100.0, q_std=50.0))
        # More than 256 x 256 = 65,536 values of q_pi. Catches a q_pi reduction that reads one
        # value per thread from at most 256 blocks of 256 (no grid-stride loop), which every
        # smaller test misses. 2^17 - 1 rows of 3 leave tails in every pass.
        tests.append(self._test(131071, 3, q_mean=50.0, q_std=40.0))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # Ant's 8-dimensional actions and a 2^20 batch: 138 MB of tensors, so memory traffic (not
        # launches) dominates; the bandwidth floor is ~0.14 ms on an RTX 4090.
        return self._test(1048576, 8, q_mean=100.0, q_std=50.0)
