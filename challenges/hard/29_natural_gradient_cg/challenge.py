from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, TensorSpec, compare


class ScaledJacobian(TensorSpec):
    """Gaussian Jacobian whose columns (parameters) get log-uniform scales in
    [scale * 10^-spread, scale].

    Parameters with very different sensitivities spread the Fisher's eigenvalues over orders of
    magnitude, as in real networks, so that 10 CG iterations do not fully converge and the number
    of iterations visibly matters. With scale = 1 and B (A - 1) >= P, lambda_max(F) is about 1;
    low-rank tests (B (A - 1) < P) use a smaller scale to stay near 1."""

    def __init__(self, shape, spread=1.5, scale=1.0):
        super().__init__(shape)
        self.spread, self.scale = spread, scale

    def materialize(self, device):
        scale = self.scale * 10.0 ** (-self.spread * torch.rand(self.shape[-1], device=device))
        return torch.randn(self.shape, device=device) * scale


class Policy(TensorSpec):
    """[B, A] action probabilities: a softmax of Gaussian logits times `temperature`. A fraction
    `masked` of the actions (never action 0) get probability exactly 0, and a fraction `one_hot` of
    the states get a deterministic (one-hot) policy."""

    def __init__(self, shape, temperature=1.0, masked=0.0, one_hot=0.0):
        super().__init__(shape)
        self.temperature, self.masked, self.one_hot = temperature, masked, one_hot

    def materialize(self, device):
        B, A = self.shape
        logits = torch.randn(B, A, device=device) * self.temperature
        drop = torch.rand(B, A, device=device) < self.masked
        drop[:, 0] = False
        probs = torch.softmax(logits.masked_fill(drop, float("-inf")), dim=1)
        hard = torch.nn.functional.one_hot(probs.argmax(1), A).float()
        deterministic = torch.rand(B, 1, device=device) < self.one_hot
        return torch.where(deterministic, hard, probs)


class Challenge(ChallengeBase):
    name = "Natural Gradient via Conjugate Gradient"
    tags = ["TRPO"]
    # x is compared normwise: every element must be within atol * max|x_ref| + rtol * |x_ref_i|
    # (see check), because CG's rounding errors are normwise. The reference runs CG in float64.
    # Float32 CG drifts from the exact-arithmetic iterates by up to about kappa * eps once it has
    # resolved the small eigenvalues, so the inputs bound the condition number of F + damping I
    # by 150 and iters by 15 (as the statement says). Within those bounds, careful float32
    # implementations with different reduction orders (cuBLAS GEMVs, fused per-state kernels with
    # atomics, a materialized Fisher) stay within 2e-6 of the reference over 12 seeds; at
    # kappa ~ 1,000 with 20 iterations they would drift to 1e-4. The bugs the tests target (an
    # iteration too many or too few, a converged direct solve, a missing p p^T term, no 1/B,
    # uniform instead of p-weighted centering) move x by more than 1e-2 on the tests that target
    # them; bf16 products by ~1e-3.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        jac: torch.Tensor,
        probs: torch.Tensor,
        g: torch.Tensor,
        x: torch.Tensor,
        damping: float,
        iters: int,
        B: int,
        A: int,
        P: int,
    ):
        assert jac.shape == (B, A, P)
        assert probs.shape == (B, A)
        assert g.shape == (P,) and x.shape == (P,)
        assert jac.dtype == probs.dtype == g.dtype == x.dtype == torch.float32

        J = jac.double().reshape(B * A, P)  # row b * A + a is d logit[b, a] / d theta
        p = probs.double()

        def fisher_vector_product(v):
            u = (J @ v).view(B, A)  # J_b v for every state b
            w = p * u - p * (p * u).sum(1, keepdim=True)  # (diag(p_b) - p_b p_b^T) J_b v
            return (w.reshape(-1) @ J) / B + damping * v  # mean over states of J_b^T w_b

        # Conjugate gradient on (F + damping I) x = g, from x = 0.
        xk = torch.zeros(P, dtype=torch.float64, device=jac.device)
        r = g.double().clone()  # residual g - (F + damping I) x
        d = r.clone()  # search direction
        rho = torch.dot(r, r)
        threshold = 1e-20 * rho  # stop once |r| <= 1e-10 |g|; g = 0 stops at once
        for _ in range(iters):
            if rho <= threshold:
                break
            z = fisher_vector_product(d)
            alpha = rho / torch.dot(d, z)
            xk += alpha * d
            r -= alpha * z
            rho_new = torch.dot(r, r)
            d = r + (rho_new / rho) * d
            rho = rho_new
        x.copy_(xk)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "jac": ("float32*", "in"),
            "probs": ("float32*", "in"),
            "g": ("float32*", "in"),
            "x": ("float32*", "out"),
            "damping": ("float", "in"),
            "iters": ("int", "in"),
            "B": ("int", "in"),
            "A": ("int", "in"),
            "P": ("int", "in"),
        }

    def check(self, test, got, expected):
        # CG errors are normwise: rounding perturbs every element by about eps * max|x|, so the
        # absolute tolerance scales with the largest element of the reference solution.
        scale = expected["x"].abs().max().item()
        return compare("x", got["x"], expected["x"], self.atol * scale, self.rtol)

    def _test(
        self, B, A, P, damping=0.01, iters=10, jac=None, probs=None, g=None, spread=1.5, scale=1.0
    ):
        def given(v):
            return torch.tensor(v, device=self.device, dtype=torch.float32)

        if jac is None:
            jac = ScaledJacobian((B, A, P), spread, scale)
        elif not isinstance(jac, TensorSpec):
            jac = given(jac)
        if probs is None:
            probs = Policy((B, A))
        elif not isinstance(probs, TensorSpec):
            probs = given(probs)
        if g is None:
            g = Normal((P,))
        elif not isinstance(g, TensorSpec):
            g = given(g)
        return {
            "jac": jac,
            "probs": probs,
            "g": g,
            "x": Empty((P,)),
            "damping": damping,
            "iters": iters,
            "B": B,
            "A": A,
            "P": P,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            2,
            3,
            damping=0.5,
            iters=2,
            jac=[[[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], [[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]],
            probs=[[0.5, 0.5], [0.75, 0.25]],
            g=[1.0, 1.0, 1.0],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked by hand and with exact fractions: F = [[1/2, -1/8, 0], [-1/8, 1/8, 0], 0],
        # x = [88/71, 136/71, 136/71] = [1.2394366, 1.9154930, 1.9154930] after two iterations
        # (the exact solve would give [1.2307692, 1.8461538, 2]).
        tests.append(self.generate_example_test())
        # One state, two actions, one parameter, one iteration: a scalar steepest-descent step.
        # F = 0.25 * 0.75 * (3 - 1)^2 = 0.75, so x = 2 / (0.75 + 0.25) = 2.
        tests.append(
            self._test(
                1,
                2,
                1,
                damping=0.25,
                iters=1,
                jac=[[[3.0], [1.0]]],
                probs=[[0.25, 0.75]],
                g=[2.0],
            )
        )
        # Deterministic policies have zero Fisher (diag(p) - p p^T = 0 for one-hot p), so
        # x = g / damping after one iteration. Catches the diag(p)-only Fisher (missing - p p^T)
        # and centering by the uniform mean instead of the p-weighted one. It also needs the
        # stopping rule: in float32 the residual then shrinks ~1e-7 per iteration, so stopping
        # only at an exactly zero residual lets it underflow until d.z = 0 and alpha = rho / 0.
        # With the smallest damping that happens on ~95% of random inputs (cuBLAS or hand-written
        # dot products).
        tests.append(
            self._test(64, 4, 96, damping=0.001, iters=15, probs=Policy((64, 4), one_hot=1))
        )
        # A zero policy gradient: rho_0 = 0, so CG stops at once and x = 0 exactly (no 0 / 0).
        tests.append(self._test(32, 4, 64, g=Constant((64,), 0.0)))
        # A zero Jacobian: F = 0 and x = g / damping, the same underflow trap as above.
        tests.append(self._test(16, 3, 50, damping=0.001, iters=15, jac=Constant((16, 3, 50), 0.0)))
        # iters = 1 is a plain steepest-descent step x = (g.g / g.Hg) g.
        tests.append(self._test(128, 6, 300, damping=0.01, iters=1))
        # The hardest allowed conditioning (kappa ~ 100, spectrum spread over four decades) and
        # far from converged after 10 iterations: one iteration more or less, or a direct
        # solve, moves x by 1.5% of max|x| or more (150 times the tolerance).
        tests.append(self._test(256, 8, 500, damping=0.01, iters=10, spread=2.0))
        # The most iterations at that conditioning, and damping = 1 (x close to g / 2).
        tests.append(self._test(200, 5, 640, damping=0.01, iters=15, spread=2.0))
        tests.append(self._test(100, 8, 256, damping=1.0, iters=10))
        # Fewer constraints than parameters (B (A - 1) = 8 < P): F has rank 8, CG converges in 9
        # iterations and the remaining ones run on a residual at rounding level.
        tests.append(self._test(4, 3, 300, damping=0.02, iters=15, scale=0.5))
        # Masked actions (probability exactly 0) and a mix of deterministic states.
        tests.append(
            self._test(300, 10, 400, probs=Policy((300, 10), 2.0, masked=0.5, one_hot=0.2))
        )
        # Non-power-of-two shapes that leave block tails, and many actions (Atari has 18). B = 389
        # is prime, so splitting the states into equal contiguous ranges (one per SM, or 16 per
        # block...) always leaves a partial last range: with 128 SMs, 98 ranges of 4 states and a
        # last one of 1. Catches a floor instead of a ceiling in the range count (the last states
        # are dropped). A last range not clamped to B reads past jac instead, which only fails
        # when that memory happens to be nonzero.
        tests.append(self._test(389, 5, 1000, iters=7))
        tests.append(self._test(100, 18, 777, damping=0.015, iters=12))
        tests.append(self._test(50, 64, 256, damping=0.03))
        # Two actions and the largest P (rank-1 Fisher per state, rank 64 in all).
        tests.append(self._test(64, 2, 8192, damping=0.05, scale=0.35))
        # A realistic TRPO batch (10 iterations, damping 0.1 as in Spinning Up).
        tests.append(self._test(1024, 6, 2730, damping=0.1, iters=10))
        # A tiny policy gradient (entries ~1e-6, so rho_0 = |g|^2 ~ 3e-10 and d.z ~ 3e-11), as real
        # gradients often are. CG is invariant to the scale of g, so x is 1e-6 times an ordinary
        # answer, but absolute constants break: Baselines' absolute stopping test r.r < 1e-10
        # stops after an iteration or two (x off by 7-20%), and Spinning Up's
        # alpha = rho / (d.z + 1e-8) shrinks every step (x off by ~98%).
        tests.append(self._test(192, 4, 320, iters=10, spread=2.0, g=Normal((320,), std=1e-6)))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(2048, 8, 2048, damping=0.1, iters=10)
