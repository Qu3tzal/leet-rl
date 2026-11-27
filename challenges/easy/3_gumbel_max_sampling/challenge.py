import math
from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Normal, TensorSpec, Uniform, compare


class Gumbel(TensorSpec):
    """Standard Gumbel noise -log(-log U), U uniform in (0, 1), as a rollout worker draws it.
    torch.rand returns float32 values in [0, 1): at most 1 - 2^-24, but occasionally 0 or tiny
    (on CUDA, values below 2^-24 occur). Clamping U to at least 2^-24 keeps the noise in
    [-2.81, 16.64]."""

    def materialize(self, device):
        u = torch.rand(self.shape, device=device)
        # In place, so that the performance test needs no temporaries beyond the tensor itself.
        return u.clamp_(min=2.0**-24).log_().neg_().log_().neg_()


class Lazy(TensorSpec):
    """A tensor built by `make(device)` when the test runs, after the runner has seeded the RNG,
    for structured inputs (ramps, per-row offsets, planted ties) that stay random across stress
    rounds."""

    def __init__(self, shape, make):
        super().__init__(shape, "float32")
        self.make = make

    def materialize(self, device):
        t = self.make(device)
        assert t.shape == self.shape and t.dtype == self.dtype
        return t


class Challenge(ChallengeBase):
    name = "Gumbel-Max Categorical Sampling"
    tags = ["PPO", "Policy Gradient"]
    # log_probs: the reference works in float64. A careful float32 solution is off by the
    # rounding of logit - logsumexp (half an ulp of |logits| <= 1,000 is 3e-5) plus the relative
    # error of a sum of up to 65,536 exponentials (~1e-6 for tree or blocked sums), so atol = 1e-4
    # covers it, and rtol = 1e-5 adds ~80 ulps for the largest log-probs (about -36 with genuine
    # noise). Every wrong action, wrong normalizer, overflow or half-precision shortcut tried is
    # off by 3e-3 (bf16) or (much) more.
    atol = 1e-4
    rtol = 1e-5
    # actions: an action is accepted when its perturbed score, recomputed in float64 (where
    # logits + gumbel is exact to ~1e-16), is within
    # SCORE_EPS * (1 + max|logits| + max|gumbel| + ln A) of the row's best. A float32 solution may
    # form the scores as logits + gumbel, (logits - max) + gumbel or log_softmax(logits) + gumbel.
    # For two competing actions that is at most two roundings per score, each half an ulp (6e-8
    # relative) of a value no larger than max|logits| + 2 max|gumbel| + ln A, so they can swap
    # only when within ~2.4e-7 of that:
    # SCORE_EPS covers it two to four times over. The gap between the best and second-best
    # perturbed score is O(1) (exponentially distributed for flat rows), so a solution that
    # samples the wrong way still fails on most rows.
    SCORE_EPS = 1e-6

    def reference_impl(
        self,
        logits: torch.Tensor,
        gumbel: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        B: int,
        A: int,
    ):
        assert logits.shape == gumbel.shape == (B, A)
        assert actions.shape == log_probs.shape == (B,)
        assert logits.dtype == gumbel.dtype == log_probs.dtype == torch.float32
        assert actions.dtype == torch.int32

        # Rows are processed in chunks of about 4M elements only to bound the float64 temporaries
        # (32 MB each) on the performance test.
        rows = max(1, 2**22 // A)
        for start in range(0, B, rows):
            end = min(B, start + rows)
            x = logits[start:end].double()
            # In float64 the sum of two float32 numbers is exact unless their exponents differ by
            # more than 29, and even then it is off by ~1e-16 relative: these are the true scores
            # for every purpose here.
            scores = x + gumbel[start:end].double()
            # torch.argmax returns the first maximal index: ties go to the lowest action.
            a = torch.argmax(scores, dim=1)
            actions[start:end] = a.int()
            log_probs[start:end] = torch.log_softmax(x, dim=1).gather(1, a[:, None]).squeeze(1)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "logits": ("float32*", "in"),
            "gumbel": ("float32*", "in"),
            "actions": ("int32*", "out"),
            "log_probs": ("float32*", "out"),
            "B": ("int", "in"),
            "A": ("int", "in"),
        }

    def check(self, test, got, expected) -> Optional[str]:
        a, e = got["actions"], expected["actions"]
        if not torch.is_tensor(a):
            return f"actions: expected a tensor, got {type(a).__name__}"
        if a.numel() != e.numel():
            return f"actions: expected shape {tuple(e.shape)}, got {tuple(a.shape)}"
        if a.dtype.is_floating_point or a.dtype == torch.bool:
            return f"actions: expected integer action indices, got dtype {a.dtype}"
        a = a.reshape(-1).to(e.device, torch.int64)
        B, A = test["B"], test["A"]
        # Log-probs are compared at the actions the solution chose, so that a legitimate
        # near-tie resolved the other way is not counted twice.
        want = expected["log_probs"].clone()

        # Only rows that differ from the reference need a closer look. They are re-scored in
        # float64 in chunks of about 4M elements, like the reference.
        rows = torch.nonzero(a != e.long()).flatten()
        chunk = max(1, 2**22 // A)
        n_bad, detail = 0, None  # wrong rows over all chunks, and a description of the first
        for start in range(0, rows.numel(), chunk):
            r = rows[start : start + chunk]
            picked = a[r]
            out_of_range = (picked < 0) | (picked >= A)
            p = picked.clamp(0, A - 1)[:, None]
            x, g = test["logits"][r].double(), test["gumbel"][r].double()
            scores = x + g
            best = scores.max(dim=1).values
            scale = 1 + x.abs().amax(dim=1) + g.abs().amax(dim=1) + math.log(A)
            eps = self.SCORE_EPS * scale
            score = scores.gather(1, p).squeeze(1)
            worse = score < best - eps
            # The lowest index wins ties, and ties between identical (logit, noise) pairs are
            # reproduced bit for bit by every float32 implementation, so those are enforced. Equal
            # scores from different pairs may round apart in float32 and are covered by eps.
            lower = torch.arange(A, device=x.device)[None, :] < p
            same = (x == x.gather(1, p)) & (g == g.gather(1, p)) & lower
            lower_tie = same.any(dim=1)
            bad = out_of_range | worse | lower_tie
            n_bad += int(bad.sum())
            if detail is None and bad.any():
                i = int(torch.nonzero(bad)[0])
                row, choice, ref = int(r[i]), int(picked[i]), int(e[r[i]])
                detail = f"Row {row}: got {choice}"
                if out_of_range[i]:
                    detail += f", which is outside [0, {A})"
                elif lower_tie[i]:
                    first = int(torch.nonzero(same[i])[0])
                    detail += (
                        f", but action {first} has the same logit and noise (an exact tie), "
                        "and ties go to the lowest index"
                    )
                else:
                    detail += (
                        f" with perturbed score {score[i].item():.7g}, but action {ref} scores "
                        f"{best[i].item():.7g}"
                    )
            if not n_bad:
                lse = torch.logsumexp(x, dim=1)
                want[r] = (x.gather(1, p).squeeze(1) - lse).float()
        if n_bad:
            return f"actions: {n_bad:,} of {B:,} rows are wrong. {detail}"

        error = compare("log_probs", got["log_probs"], want, self.atol, self.rtol)
        return f"{error} (log-probs are checked at the actions you returned)" if error else None

    def _test(self, B, A, logits=None, gumbel=None):
        """logits/gumbel: None (random), a nested list or a TensorSpec."""

        def given(x):
            if isinstance(x, TensorSpec):
                return x
            return torch.tensor(x, device=self.device, dtype=torch.float32)

        return {
            "logits": Normal((B, A), 0.0, 2.0) if logits is None else given(logits),
            "gumbel": Gumbel((B, A)) if gumbel is None else given(gumbel),
            "actions": Empty((B,), "int32"),
            "log_probs": Empty((B,)),
            "B": B,
            "A": A,
        }

    def _planted_ties(self, B, A):
        """Every row holds the same (logit, noise) pair, (30, 5), at two to five positions spread
        over the row (adjacent, a warp apart, a block apart...). Their score, 35, beats every other
        action (logits with standard deviation 2, noise <= 16.64), so the answer is the lowest of
        the planted positions, and the log-prob is about -ln(number of copies)."""
        r = torch.arange(B, device=self.device)[:, None]
        offsets = torch.tensor([0, 1, 32, 1030, 2100], device=self.device)
        base = (r * 977 + 13) % (A - 2101)
        # Row r plants copies at the first 2 + (r % 4) offsets, in a row-dependent order of
        # positions, so the lowest one is not always the first offset.
        pos = (base + offsets[None, :]) % A
        pos = torch.where(r % 2 == 1, (A - 1) - pos, pos)
        keep = torch.arange(5, device=self.device)[None, :] < 2 + r % 4

        def plant(value, background):
            def make(device):
                t = background(device)
                rr = r.expand(-1, 5)[keep.expand(B, -1)].to(device)
                t[rr, pos[keep.expand(B, -1)].to(device)] = value
                return t

            return Lazy((B, A), make)

        logits = plant(30.0, lambda d: torch.empty(B, A, device=d).normal_(0.0, 2.0))
        gumbel = plant(5.0, lambda d: Gumbel((B, A)).materialize(d))
        return self._test(B, A, logits, gumbel)

    def _ramps(self, B, A, span=20.0):
        """Even rows increase along the actions and odd rows decrease, from -span to +span times a
        random slope in [0.5, 1): in increasing rows the running maximum moves in every block."""

        def make(device):
            v = torch.linspace(-span, span, A, device=device)
            slope = torch.empty(B, 1, device=device).uniform_(0.5, 1.0)
            sign = 1.0 - 2.0 * (torch.arange(B, device=device)[:, None] % 2)
            return sign * slope * v

        return self._test(B, A, Lazy((B, A), make))

    def _offsets(self, B, A):
        """Logits with standard deviation 2 plus a per-row offset uniform in [-950, 950]."""

        def make(device):
            offset = torch.empty(B, 1, device=device).uniform_(-950.0, 950.0)
            return torch.empty(B, A, device=device).normal_(0.0, 2.0) + offset

        return self._test(B, A, Lazy((B, A), make))

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            3,
            4,
            logits=[[1.0, 2.0, 0.5, -1.0], [0.0, 0.0, 0.0, 0.0], [100.0, 100.0, 99.0, -100.0]],
            gumbel=[[0.3, -0.4, 1.2, 0.1], [-0.5, 0.8, 0.8, 0.2], [0.0, -0.2, 1.5, 0.0]],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked in float64 NumPy: actions [2, 1, 2], log_probs [-1.995182, -1.386294, -1.861995].
        # Row 0: the noise picks a non-greedy action. Row 1: an exact tie between actions 1 and 2.
        # Row 2: logits of 100 overflow a naive exp.
        tests.append(self.generate_example_test())
        # One action: the sample is always 0 and its log-prob exactly 0.
        tests.append(self._test(1, 1, logits=[[3.5]], gumbel=[[-1.25]]))
        # Two actions (a Bernoulli policy), with a tail of rows.
        tests.append(self._test(4097, 2))
        # Pong's six actions: with at most 16 actions, a warp-per-row reduction merges lanes that
        # both saw nothing (m = -inf), and an unguarded exp(-inf - (-inf)) is NaN.
        tests.append(self._test(5000, 6))
        # Zero noise: the sample is the greedy action, argmax of the logits.
        tests.append(self._test(256, 37, gumbel=Constant((256, 37), 0.0)))
        # Flat rows with zero noise: every action ties, so the answer is action 0 and the
        # log-prob -ln(1000) = -6.907755. Catches "last maximum wins" (>= instead of > in a
        # scan). The +100 and +1,000 rows overflow a naive exp; the -1,000 row underflows it to 0.
        flat = [0.0, 100.0, -100.0, 1000.0, -1000.0, -3.5]
        tests.append(
            self._test(6, 1000, logits=[[c] * 1000 for c in flat], gumbel=Constant((6, 1000), 0.0))
        )
        # The same maximal (logit, noise) pair at several positions per row: catches parallel and
        # blocked argmax reductions that do not break ties by index when combining partial results.
        tests.append(self._planted_ties(96, 2500))
        # Large positive logits: exp(x) overflows to inf for x > 88.7 without the max subtraction.
        tests.append(self._test(64, 1000, Uniform((64, 1000), 90.0, 110.0)))
        # Large negative logits: exp(x) underflows to exactly 0 for x < -103.3 (between -87.3 and
        # -103.3 it is a denormal that still logs accurately), so log(sum) = -inf without the max
        # subtraction. And with every score negative and A = 1000 not a power of two, padding
        # masked lanes with 0 instead of -inf makes an out-of-range action win.
        tests.append(self._test(64, 1000, Uniform((64, 1000), -130.0, -110.0)))
        # Per-row offsets of up to +-950 do not change the distribution (softmax is shift
        # invariant), but they do expose a missing max subtraction and imprecise normalizers.
        tests.append(self._offsets(256, 512))
        # Ramps: catches an online log-sum-exp that forgets to rescale its running sum when the
        # running maximum grows.
        tests.append(self._ramps(32, 4096))
        # Ramps across nearly the whole allowed range [-1,000, 1,000]: the shift inside the
        # log-sum-exp must be the row maximum. Shifting by another constant (the first logit, the
        # row mean, the maximum of the first block, each lane's first logit) is exact on paper,
        # and every other test keeps each row within ~40 of its maximum, where that happens to
        # work. Here exp(x - shift) overflows to inf. A = 3,000 spans three 1,024-wide blocks.
        tests.append(self._ramps(16, 3000, span=1000.0))
        # A large action space: many blocks per row, and A = 50,000 is not a multiple of any
        # block size.
        tests.append(self._test(4, 50000))
        # Non-power-of-two shapes: tails of row and action blocks.
        tests.append(self._test(1000, 333))
        # A realistic batch: 4,096 environments, 1,024 actions.
        tests.append(self._test(4096, 1024))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(65536, 1024)
