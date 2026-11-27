from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec, compare

# The clipped objective's gradient jumps where a ratio crosses 1 - clip_eps or 1 + clip_eps, so
# the generators keep every ratio at least this far from both edges. A float32 solution computes
# the ratio to within ~1e-5 even for logits of magnitude 100, far inside this margin.
RATIO_MARGIN = 2e-3

# The reference, the generators and check() work on chunks of rows of about this many elements
# at a time, so that their float64 temporaries stay small (the GPU is shared).
CHUNK = 1 << 22


def _row_chunks(B, A):
    rows = max(1, CHUNK // A)
    return [slice(start, min(start + rows, B)) for start in range(0, B, rows)]


class _Minibatch:
    """One consistent PPO minibatch, drawn the first time any of its tensors is materialized, i.e.
    after the runner has seeded the RNG. old_log_probs depends on the logits and actions (it is
    chosen so that every ratio keeps RATIO_MARGIN from the clip edges), so the tensors cannot be
    independent lazy specs."""

    def __init__(
        self,
        B,
        A,
        clip_eps,
        logit_mean,
        logit_std,
        sampled_actions,
        ratios,
        log_ratio,
        adv_sign,
    ):
        self.B, self.A, self.clip_eps = B, A, clip_eps
        self.logit_mean, self.logit_std = logit_mean, logit_std
        self.sampled_actions, self.ratios, self.log_ratio = sampled_actions, ratios, log_ratio
        self.adv_sign = adv_sign
        self.tensors = None

    def get(self, key, device):
        if self.tensors is None:
            self.tensors = self._draw(device)
        return self.tensors[key]

    def _draw(self, device):
        B, A, eps = self.B, self.A, self.clip_eps
        logits = torch.randn(B, A, device=device).mul_(self.logit_std).add_(self.logit_mean)
        logits.clamp_(-100.0, 100.0)
        if self.sampled_actions:
            # As in a real rollout, the actions were sampled from the policy: the argmax of the
            # logits plus Gumbel noise -log(-log U) (computed in place, to save memory).
            gumbel = torch.rand(B, A, device=device).log_().neg_().log_().neg_()
            actions = gumbel.add_(logits).argmax(dim=1)
            del gumbel
        else:
            # Uniform actions: with peaked logits many have a vanishingly small probability.
            actions = torch.randint(0, A, (B,), device=device)
        lse = torch.cat([torch.logsumexp(logits[c].double(), dim=1) for c in _row_chunks(B, A)])
        log_prob = logits.gather(1, actions[:, None]).squeeze(1).double() - lse

        if self.ratios == "one":
            # The first epoch on a fresh rollout: the policy has not moved yet, so r = 1.
            assert eps >= 2 * RATIO_MARGIN
            ratio = torch.ones(B, dtype=torch.float64, device=device)
        else:
            u = torch.rand(B, dtype=torch.float64, device=device)
            if self.ratios == "outside":
                # Every ratio outside [1 - eps, 1 + eps], half below and half above.
                lo, hi = 1 - eps - RATIO_MARGIN, 1 + eps + RATIO_MARGIN
                assert 0.5 < lo and hi < 1.8
                below = torch.rand(B, device=device) < 0.5
                ratio = torch.where(below, 0.5 + (lo - 0.5) * u, hi + (1.8 - hi) * u)
            else:
                ratio = torch.exp((2 * u - 1) * self.log_ratio)
            # Push ratios that landed within the margin of an edge out to the margin.
            for edge in (1 - eps, 1 + eps):
                d = ratio - edge
                pushed = edge + torch.where(d >= 0, RATIO_MARGIN, -RATIO_MARGIN)
                ratio = torch.where(d.abs() < RATIO_MARGIN, pushed, ratio)
        old_log_probs = (log_prob - ratio.log()).float()

        advantages = torch.randn(B, device=device)
        if self.adv_sign:
            advantages = advantages.abs_().mul_(self.adv_sign)
        return {
            "logits": logits,
            "actions": actions.int(),
            "old_log_probs": old_log_probs,
            "advantages": advantages,
        }


class _Field(TensorSpec):
    """One tensor of a _Minibatch."""

    def __init__(self, batch, key, shape, dtype="float32"):
        super().__init__(shape, dtype)
        self.batch, self.key = batch, key

    def materialize(self, device):
        return self.batch.get(self.key, device)


class Challenge(ChallengeBase):
    name = "Fused PPO Policy Gradient"
    tags = ["PPO"]
    # loss: an average of B float32 terms of size O(1), each computed to ~1e-6 relative.
    atol = 1e-5
    rtol = 1e-5
    # grad_logits carries the 1 / B of the mean, and its rows have very different sizes, so a
    # fixed absolute tolerance cannot fit every test. Row b of B * grad_logits is
    # G_b (p - onehot(a_b)) + ent_coef * p * (log p + H_b) with |G_b| <= |A_b| r_b: both terms are
    # bounded by s_b = |A_b| r_b + ent_coef. Each element is compared with a relative tolerance
    # plus an absolute one of grad_atol * s_b / B, i.e. relative to its own row. The absolute part
    # covers the elements a float32 solution cannot get to relative accuracy: G_b (p_a - 1) when
    # p_a rounds to ~1 (error ~ 6e-8 |G_b|), and log p_j + H_b ~ 0 in the entropy term. A missing
    # term, a wrong mask or a wrong index changes elements by O(s_b p_j), far above it.
    grad_rtol = 1e-4
    grad_atol = 1e-5

    def reference_impl(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        loss: torch.Tensor,
        grad_logits: torch.Tensor,
        clip_eps: float,
        ent_coef: float,
        B: int,
        A: int,
    ):
        assert logits.shape == grad_logits.shape == (B, A)
        assert actions.shape == old_log_probs.shape == advantages.shape == (B,)
        assert loss.shape == (1,)
        assert logits.dtype == old_log_probs.dtype == advantages.dtype == torch.float32
        assert loss.dtype == grad_logits.dtype == torch.float32
        assert actions.dtype == torch.int32

        # The definition, differentiated by autograd in float64. Rows are independent, so they
        # are processed in chunks (each contributing its share of the two means) to bound memory.
        total = torch.zeros((), dtype=torch.float64, device=logits.device)
        with torch.enable_grad():
            for chunk in _row_chunks(B, A):
                z = logits[chunk].double().requires_grad_()
                log_p = torch.log_softmax(z, dim=1)
                log_prob = log_p.gather(1, actions[chunk].long()[:, None]).squeeze(1)
                ratio = torch.exp(log_prob - old_log_probs[chunk].double())
                adv = advantages[chunk].double()
                surrogate = torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
                entropy = -(log_p.exp() * log_p).sum(dim=1)
                chunk_loss = (-surrogate.sum() - ent_coef * entropy.sum()) / B
                (grad,) = torch.autograd.grad(chunk_loss, z)
                grad_logits[chunk] = grad
                total += chunk_loss.detach()
        loss[0] = total

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "logits": ("float32*", "in"),
            "actions": ("int32*", "in"),
            "old_log_probs": ("float32*", "in"),
            "advantages": ("float32*", "in"),
            "loss": ("float32*", "out"),
            "grad_logits": ("float32*", "out"),
            "clip_eps": ("float", "in"),
            "ent_coef": ("float", "in"),
            "B": ("int", "in"),
            "A": ("int", "in"),
        }

    def grad_row_atol(self, test, rows):
        """Absolute tolerance of grad_logits[rows]: grad_atol * (|A_b| r_b + ent_coef) / B."""
        logits = test["logits"][rows]
        log_prob = logits.gather(1, test["actions"][rows].long()[:, None]).squeeze(1)
        log_ratio = log_prob - torch.logsumexp(logits, dim=1) - test["old_log_probs"][rows]
        scale = test["advantages"][rows].abs() * log_ratio.exp() + test["ent_coef"]
        return self.grad_atol * scale.double() / test["B"]

    def check(self, test, got, expected):
        error = compare("loss", got["loss"], expected["loss"], self.atol, self.rtol)
        if error:
            return error
        g, e = got["grad_logits"], expected["grad_logits"]
        if not torch.is_tensor(g) or g.numel() != e.numel():
            return compare("grad_logits", g, e, 0.0, 0.0)  # its type and shape messages
        g = g.detach().reshape(e.shape)
        n_bad, worst, first = 0, 0.0, None
        for rows in _row_chunks(test["B"], test["A"]):
            gc, ec = g[rows].double(), e[rows].double()
            err = (gc - ec).abs()
            allowed = self.grad_row_atol(test, rows)[:, None] + self.grad_rtol * ec.abs()
            bad = ~(err <= allowed)  # NaN never passes
            n = int(bad.sum())
            if not n:
                continue
            n_bad += n
            finite = bad & torch.isfinite(err)
            if finite.any():
                worst = max(worst, err[finite].max().item())
            if first is None:
                b, j = torch.nonzero(bad)[0].tolist()
                first = (rows.start + b, j, gc[b, j].item(), ec[b, j].item(), allowed[b, j].item())
        if not n_bad:
            return None
        b, j, got_bj, expected_bj, allowed_bj = first
        return (
            f"grad_logits: {n_bad:,} of {e.numel():,} elements differ"
            + (f", max abs error {worst:.3g}" if worst else "")
            + f". First at index [{b}, {j}]: got {got_bj:.7g}, expected {expected_bj:.7g} "
            f"(tolerance {allowed_bj:.3g})"
        )

    def _test(
        self,
        B,
        A,
        clip_eps=0.2,
        ent_coef=0.01,
        logit_mean=0.0,
        logit_std=1.0,
        sampled_actions=True,
        ratios="uniform",
        log_ratio=0.5,
        adv_sign=0,
    ):
        batch = _Minibatch(
            B, A, clip_eps, logit_mean, logit_std, sampled_actions, ratios, log_ratio, adv_sign
        )
        return {
            "logits": _Field(batch, "logits", (B, A)),
            "actions": _Field(batch, "actions", (B,), "int32"),
            "old_log_probs": _Field(batch, "old_log_probs", (B,)),
            "advantages": _Field(batch, "advantages", (B,)),
            "loss": Empty((1,)),
            "grad_logits": Empty((B, A)),
            "clip_eps": clip_eps,
            "ent_coef": ent_coef,
            "B": B,
            "A": A,
        }

    def _given(self, logits, actions, old_log_probs, advantages, clip_eps, ent_coef):
        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        B, A = len(logits), len(logits[0])
        return {
            "logits": given(logits),
            "actions": given(actions, torch.int32),
            "old_log_probs": given(old_log_probs),
            "advantages": given(advantages),
            "loss": Empty((1,)),
            "grad_logits": Empty((B, A)),
            "clip_eps": clip_eps,
            "ent_coef": ent_coef,
            "B": B,
            "A": A,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._given(
            logits=[[1.0, 2.0, 0.5], [0.0, -1.0, 1.0], [0.5, 0.5, -0.5]],
            actions=[1, 0, 2],
            old_log_probs=[-0.5, -1.0, -2.5],
            advantages=[1.0, -1.0, -0.5],
            clip_eps=0.2,
            ent_coef=0.1,
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked against an independent float64 NumPy computation (finite differences and the
        # closed form): ratios [1.036274, 0.665241, 1.892702], loss 0.1448353, grad_logits
        # [[0.0755665, -0.1190625, 0.0434960], [-0.0046923, -0.0047272, 0.0094196],
        #  [-0.1310335, -0.1310335, 0.2620670]]. Row 1 is clipped (only entropy flows), row 2 is
        # outside the clip range on the pessimistic side, so its gradient flows.
        tests.append(self.generate_example_test())
        # A single action: p = 1, so the gradient is exactly zero, and the loss is
        # -min(r A, clip(r) A) = -min(2.6998, 2.4) = -2.4 with r = e^0.3.
        tests.append(self._given([[0.7]], [0], [-0.3], [2.0], 0.2, 0.01))
        # The smallest non-trivial problem.
        tests.append(self._test(1, 2))
        # First epoch on a fresh rollout: old_log_probs are the current log-probabilities, r = 1,
        # and the loss reduces to the vanilla policy gradient plus the entropy bonus.
        tests.append(self._test(64, 6, ratios="one"))
        # clip_eps = 0: every row with r != 1 sits on one side of the (empty) trust region.
        tests.append(self._test(128, 5, clip_eps=0.0))
        # clip_eps = 1: the lower clip edge is 0, only ratios above 2 can clip.
        tests.append(self._test(128, 5, clip_eps=1.0, log_ratio=1.5))
        # Every ratio outside the clip range and every advantage negative: rows with r < 1 - eps
        # are clipped, rows with r > 1 + eps are NOT (the min keeps the pessimistic unclipped
        # term). Catches zeroing the gradient whenever r leaves [1 - eps, 1 + eps], and max for min.
        tests.append(self._test(200, 7, ratios="outside", adv_sign=-1))
        # The same with positive advantages: now only r > 1 + eps is clipped.
        tests.append(self._test(200, 7, ratios="outside", adv_sign=1))
        # No entropy bonus, then an entropy-dominated loss: catches dH/dz = -p (log p + 1)
        # (forgetting that the probabilities sum to one) and a wrong sign on the bonus.
        tests.append(self._test(100, 10, ent_coef=0.0))
        tests.append(self._test(100, 10, ent_coef=1.0))
        # All zeros: a uniform policy (entropy log 4, gradient zero) and zero advantages.
        tests.append(self._given([[0.0] * 4] * 8, [0] * 8, [0.0] * 8, [0.0] * 8, 0.2, 0.05))
        # Logits near +90, then all in about [-100, -97]: unless the row maximum is subtracted
        # first, exp overflows to inf in float32, or lands among the denormals (below 1e-42, with
        # only a few bits of precision left) or flushes to zero.
        tests.append(self._test(64, 50, logit_mean=90.0, logit_std=3.0))
        tests.append(self._test(64, 50, logit_mean=-99.0, logit_std=0.5))
        # Very peaked policies and uniform random actions: most p_j and many p[a] underflow to 0
        # in float32. Catches log(softmax(z)) (-inf, then 0 * -inf = NaN in the entropy) and
        # r = p[a] / exp(old) (0 / 0); work with log-probabilities throughout.
        tests.append(self._test(256, 64, logit_std=25.0, sampled_actions=False, log_ratio=1.0))
        # Non-power-of-two shapes: tails of row blocks and of the action dimension.
        tests.append(self._test(37, 1000))
        tests.append(self._test(999, 33))
        tests.append(self._test(16, 4096, logit_std=2.0))
        # Every power-of-two range of A that the sizes above miss (65-128, 129-256, 257-512 and
        # 1,025-2,048). Kernels often specialize on the row length (a register array sized per
        # power of two, another code path for rows longer than the performance test's); a typo in
        # that dispatch, such as sending 1,025-2,048 to the 1,024-element variant, passed every
        # other test.
        tests.append(self._test(64, 100))
        tests.append(self._test(48, 200))
        tests.append(self._test(32, 300))
        tests.append(self._test(24, 1500))
        # A realistic Atari minibatch (18 actions).
        tests.append(self._test(2048, 18))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(65536, 1024)
