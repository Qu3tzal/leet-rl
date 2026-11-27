import math
from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, TensorSpec, Uniform, compare


class Features(TensorSpec):
    """Observations whose features (columns) each have their own location and scale, as real
    observation vectors do: obs[b, d] = offset[d] + scale[d] * N(0, 1), with offset[d] uniform
    in [offset - spread, offset + spread] and log(scale[d]) uniform in
    [log(min_scale), log(max_scale)]."""

    def __init__(self, shape, offset=0.0, spread=0.0, min_scale=1.0, max_scale=1.0):
        super().__init__(shape)
        self.offset, self.spread = offset, spread
        self.min_scale, self.max_scale = min_scale, max_scale

    def materialize(self, device):
        B, D = self.shape
        offset = torch.empty(D, device=device).uniform_(-self.spread, self.spread).add_(self.offset)
        lo, hi = math.log(self.min_scale), math.log(self.max_scale)
        scale = torch.empty(D, device=device).uniform_(lo, hi).exp_()
        return torch.randn(B, D, device=device).mul_(scale).add_(offset)


class Challenge(ChallengeBase):
    name = "Running Observation Normalization"
    tags = ["PPO", "Foundations"]
    # The statistics are column reductions over up to 131,072 rows. A careful float32 tree
    # reduction is accurate to ~1e-6, but a sequential float32 accumulation down a column (one
    # thread per feature, plain sum or Welford) drifts by ~2^-24 * sqrt(B / 3), about 2e-5 at
    # B = 65,536; 1e-4 accepts both. Every targeted bug below moves some output by 0.5 % or more.
    # `check` adds a slack to `normalized` for features whose mean is far from zero, see there.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        obs: torch.Tensor,
        mean: torch.Tensor,
        var: torch.Tensor,
        count: torch.Tensor,
        normalized: torch.Tensor,
        clip: float,
        eps: float,
        B: int,
        D: int,
    ):
        assert obs.shape == normalized.shape == (B, D)
        assert mean.shape == var.shape == (D,)
        assert count.shape == (1,)
        for t in (obs, mean, var, count, normalized):
            assert t.dtype == torch.float32

        # float64 throughout, so the reference is exact to well below float32 rounding even when
        # the features sit 1e4 standard deviations away from zero.
        x = obs.double()
        mu, v, n = mean.double(), var.double(), count.double()

        # Moments of the batch (population variance: divide by B, not B - 1).
        batch_mean = x.mean(dim=0)
        batch_var = (x - batch_mean).square().mean(dim=0)

        # Chan et al.'s parallel merge of (count, mean, var) with (B, batch_mean, batch_var).
        delta = batch_mean - mu
        total = n + B
        new_mean = mu + delta * B / total
        new_var = (v * n + batch_var * B + delta.square() * n * B / total) / total

        # Normalize the batch with the *updated* statistics, then clip.
        z = (x - new_mean) / torch.sqrt(new_var + eps)
        normalized.copy_(z.clamp(-clip, clip))
        mean.copy_(new_mean)
        var.copy_(new_var)
        count.copy_(total)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "obs": ("float32*", "in"),
            "mean": ("float32*", "inout"),
            "var": ("float32*", "inout"),
            "count": ("float32*", "inout"),
            "normalized": ("float32*", "out"),
            "clip": ("float", "in"),
            "eps": ("float", "in"),
            "B": ("int", "in"),
            "D": ("int", "in"),
        }

    def check(
        self, test: Dict[str, Any], got: Dict[str, Any], expected: Dict[str, torch.Tensor]
    ) -> Optional[str]:
        for name in ("mean", "var", "count"):
            error = compare(name, got[name], expected[name], self.atol, self.rtol)
            if error:
                return error

        # normalized = (obs - mean') / sigma' is ill-conditioned in mean' when |mean'| >> sigma':
        # float32 resolves a mean of magnitude |m| only to about |m| * 2^-24, and any float32
        # computation of mean' (from the old mean and the batch mean) carries a few such rounding
        # errors, which the normalization then divides by sigma'. So each feature d gets an extra
        # absolute slack of 2^-17 * (|mean_d| + |mean'_d|) / sigma'_d (2^-17 = 128 * 2^-24). It
        # is negligible unless the mean sits thousands of standard deviations from zero.
        g, e = got["normalized"], expected["normalized"]
        if not torch.is_tensor(g):
            return f"normalized: expected a tensor, got {type(g).__name__}"
        if g.numel() != e.numel():
            return f"normalized: expected shape {tuple(e.shape)}, got {tuple(g.shape)}"
        g = g.detach().reshape(e.shape).double()
        e = e.double()
        sigma = torch.sqrt(expected["var"].double() + test["eps"])
        slack = 2.0**-17 * (test["mean"].double().abs() + expected["mean"].double().abs()) / sigma
        tol = self.atol + self.rtol * e.abs() + slack
        bad = ~((g - e).abs() <= tol)  # also flags NaN
        n_bad = int(bad.sum())
        if not n_bad:
            return None
        idx = tuple(torch.nonzero(bad)[0].tolist())
        return (
            f"normalized: {n_bad:,} of {e.numel():,} elements differ. First at index "
            f"{list(idx)}: got {g[idx].item():.7g}, expected {e[idx].item():.7g} "
            f"(allowed error {tol[idx].item():.3g})"
        )

    def _test(
        self,
        B,
        D,
        obs=None,
        mean=None,
        var=None,
        count=1e-4,
        clip=10.0,
        eps=1e-8,
    ):
        def given(x):
            if x is None or isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        return {
            "obs": Features((B, D), spread=2.0, min_scale=0.5, max_scale=2.0)
            if obs is None
            else given(obs),
            "mean": Normal((D,)) if mean is None else given(mean),
            "var": Uniform((D,), 0.5, 2.0) if var is None else given(var),
            "count": Constant((1,), count) if isinstance(count, float) else given(count),
            "normalized": Empty((B, D)),
            "clip": clip,
            "eps": eps,
            "B": B,
            "D": D,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            4,
            2,
            obs=[[-4.0, -4.0], [0.0, 0.0], [4.0, 1.0], [8.0, 3.0]],
            mean=[-2.0, 1.0],
            var=[4.0, 1.0],
            count=[4.0],
            clip=2.0,
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked (and checked in exact rational arithmetic): mean [0, 0.5], var [16, 4],
        # count [8], normalized [[-1, -2], [0, -0.25], [1, 0.25], [2, 1.25]] (-2.25 is clipped).
        tests.append(self.generate_example_test())
        # One observation, hand-checked: delta = 2, total = 4, mean 1.5, var (2*3 + 0 + 4*3/4)/4
        # = 2.25, normalized (3 - 1.5) / 1.5 = 1. The batch variance of a single row is 0:
        # an unbiased (B - 1) variance divides by zero here.
        tests.append(self._test(1, 1, obs=[[3.0]], mean=[1.0], var=[2.0], count=[3.0]))
        # One environment, many features (B = 1, tails of feature blocks).
        tests.append(self._test(1, 1000, count=50.0))
        # SB3's initial state (mean 0, var 1, count 1e-4) and data far from that prior: the
        # 1e-4 pseudo-count still adds delta^2 * 1e-4 / B ~ 3 % to the variance. Catches
        # ignoring the prior (copying the batch statistics) and the unbiased variance.
        tests.append(
            self._test(
                8,
                37,
                obs=Features((8, 37), offset=50.0, spread=5.0),
                mean=Constant((37,), 0.0),
                var=Constant((37,), 1.0),
            )
        )
        # Large offset, first update: 1e4 + N(0, 1). E[x^2] - E[x]^2 in float32 subtracts two
        # numbers ~1e8 whose rounding error (~8) exceeds the variance itself: all precision is
        # lost. The running mean is 0, so shifting the data by it does not help either. (The
        # prior's pseudo-count adds 1e8 * 1e-4 / 256 ~ 39 to the variance: that is correct.)
        # B is kept at 256 because even stable float32 algorithms lose digits at this offset,
        # and a sequential one (Welford down each column) drifts like sqrt(B).
        tests.append(
            self._test(
                256,
                64,
                obs=Features((256, 64), offset=1e4),
                mean=Constant((64,), 0.0),
                var=Constant((64,), 1.0),
            )
        )
        # Large offset, mid-training: the running mean is already at the data's location.
        tests.append(
            self._test(
                4096,
                48,
                obs=Features((4096, 48), offset=1e4),
                mean=Constant((48,), 1e4),
                var=Constant((48,), 1.0),
                count=1e6,
            )
        )
        # Clipping active on both sides, and new statistics that differ a lot from the old ones
        # (count 100, B 256): catches normalizing with the old statistics, or before the update.
        tests.append(
            self._test(256, 130, obs=Features((256, 130), spread=3.0), count=100.0, clip=0.5)
        )
        # clip = 0 (endpoint): every normalized value is 0.
        tests.append(self._test(5, 7, count=12.0, clip=0.0))
        # clip effectively disabled, data far from the running mean: normalized values ~40 must
        # not be clipped at a hard-coded 10.
        tests.append(
            self._test(
                64,
                50,
                obs=Features((64, 50), offset=20.0),
                mean=Constant((50,), 0.0),
                var=Constant((50,), 0.01),
                count=1e5,
                clip=1e6,
            )
        )
        # Tiny features (scale 1e-3, variance ~1e-6) with the default eps = 1e-8:
        # sqrt(var + eps) and sqrt(var) + eps differ by 0.5 % here.
        tests.append(
            self._test(
                128,
                33,
                obs=Features((128, 33), min_scale=1e-3, max_scale=1e-3),
                mean=Constant((33,), 0.0),
                var=Constant((33,), 0.0),
                count=10.0,
            )
        )
        # eps = 1 (endpoint): eps goes inside the square root and is not stored in var.
        tests.append(self._test(96, 20, count=40.0, eps=1.0))
        # All zeros with count = 0: the variance stays 0 and only eps prevents 0 / 0.
        tests.append(
            self._test(
                16,
                8,
                obs=Constant((16, 8), 0.0),
                mean=Constant((8,), 0.0),
                var=Constant((8,), 0.0),
                count=0.0,
            )
        )
        # Negative observations and running mean; non-power-of-two shapes (block tails).
        tests.append(
            self._test(
                333,
                77,
                obs=Features((333, 77), offset=-50.0, spread=10.0, min_scale=0.5, max_scale=4.0),
                mean=Normal((77,), mean=-45.0, std=5.0),
                var=Uniform((77,), 1.0, 9.0),
                count=1000.0,
            )
        )
        # Widest batch (D = 4,096) with count = 0 (endpoint): the old statistics get no weight.
        tests.append(self._test(3, 4096, count=0.0))
        # Longest columns (B = 131,072): long reductions and split-B tails.
        tests.append(self._test(131072, 5, count=3e5))
        # A realistic MuJoCo-sized batch (Humanoid has 376 features) from mid-training, with
        # features of very different scales.
        tests.append(
            self._test(
                8192,
                376,
                obs=Features((8192, 376), spread=5.0, min_scale=0.1, max_scale=10.0),
                count=2e5,
            )
        )
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(65536, 512, count=1e6)
