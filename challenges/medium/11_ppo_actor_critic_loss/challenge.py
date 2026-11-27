from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec, compare

STAT_NAMES = ["pg_loss", "v_loss", "entropy", "approx_kl", "clipfrac"]

# clipfrac counts |ratio - 1| > clip_eps, a discontinuous predicate. The generators keep every
# ratio at least this far (relative) from 1 - clip_eps and 1 + clip_eps, about 100 times the
# float32 error of a log-softmax, so the count never depends on rounding.
MARGIN = 1e-3


class Joint(TensorSpec):
    """One input of a joint draw. old_log_probs depends on logits and actions (the ratios are
    controlled), so all the inputs of a test are drawn together, by `draw(device)`, when the runner
    materializes the first of them after seeding the RNG."""

    def __init__(self, draw, key, shape, dtype="float32"):
        super().__init__(shape, dtype)
        self.draw, self.key = draw, key

    def materialize(self, device):
        return self.draw(device)[self.key]


class Draw:
    def __init__(self, fn):
        self.fn, self.cache = fn, None

    def __call__(self, device):
        if self.cache is None:
            self.cache = self.fn(device)
        return self.cache


def keep_off_boundaries(ratio, clip_eps):
    """Moves every ratio within 2 * MARGIN (relative) of 1 +- clip_eps to that distance."""
    for b in {1.0 - clip_eps, 1.0 + clip_eps}:
        if b > 0:
            near = (ratio - b).abs() < 2 * MARGIN * b
            pushed = torch.where(ratio >= b, b * (1 + 2 * MARGIN), b * (1 - 2 * MARGIN))
            ratio = torch.where(near, pushed, ratio)
    return ratio


class Challenge(ChallengeBase):
    name = "PPO Actor-Critic Loss"
    tags = ["PPO", "Actor-Critic"]
    # The reference works in float64. A float32 solution loses up to ~ulp(|logit|) = 1.5e-5 in
    # each log-probability (so in each ratio, relatively), and ~1e-6 relative in reductions over
    # up to 2^20 rows. Measured over 12 seeds, float32 implementations (eager log_softmax,
    # torch.distributions.Categorical, logsumexp - E[x] entropy, a fused blocked kernel) use at
    # most 0.5% of this tolerance. Every bug the targeted tests aim at moves an output by more than
    # 1e-3. clipfrac cannot flip: see MARGIN.
    atol = 1e-4
    rtol = 1e-4

    def reference_impl(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
        values: torch.Tensor,
        loss: torch.Tensor,
        stats: torch.Tensor,
        clip_eps: float,
        vf_clip: float,
        vf_coef: float,
        ent_coef: float,
        B: int,
        A: int,
    ):
        assert logits.shape == (B, A) and logits.dtype == torch.float32
        assert actions.shape == (B,) and actions.dtype == torch.int32
        for t in (old_log_probs, advantages, returns, old_values, values):
            assert t.shape == (B,) and t.dtype == torch.float32
        assert loss.shape == (1,) and stats.shape == (5,)
        assert loss.dtype == stats.dtype == torch.float32

        # Policy loss: the clipped surrogate on the probability ratio of the taken actions.
        log_pi = torch.log_softmax(logits.double(), dim=1)  # [B, A]
        logp = log_pi.gather(1, actions.long().unsqueeze(1)).squeeze(1)
        logratio = logp - old_log_probs.double()
        ratio = torch.exp(logratio)
        adv = advantages.double()
        pg_loss = torch.max(-adv * ratio, -adv * ratio.clamp(1 - clip_eps, 1 + clip_eps)).mean()

        # Value loss: the worse of the unclipped and the clipped prediction, as in CleanRL.
        v, v_old, ret = values.double(), old_values.double(), returns.double()
        v_clipped = v_old + (v - v_old).clamp(-vf_clip, vf_clip)
        v_loss = 0.5 * torch.max((v - ret) ** 2, (v_clipped - ret) ** 2).mean()

        # Mean entropy of the current policy (nats); logits are finite, so log_pi is too.
        entropy = -(log_pi.exp() * log_pi).sum(dim=1).mean()

        # Diagnostics: the k3 KL estimator and the fraction of ratios outside the clip range.
        approx_kl = ((ratio - 1) - logratio).mean()
        clipfrac = ((ratio - 1).abs() > clip_eps).double().mean()

        loss[0] = pg_loss - ent_coef * entropy + vf_coef * v_loss
        stats.copy_(torch.stack([pg_loss, v_loss, entropy, approx_kl, clipfrac]))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "logits": ("float32*", "in"),
            "actions": ("int32*", "in"),
            "old_log_probs": ("float32*", "in"),
            "advantages": ("float32*", "in"),
            "returns": ("float32*", "in"),
            "old_values": ("float32*", "in"),
            "values": ("float32*", "in"),
            "loss": ("float32*", "out"),
            "stats": ("float32*", "out"),
            "clip_eps": ("float", "in"),
            "vf_clip": ("float", "in"),
            "vf_coef": ("float", "in"),
            "ent_coef": ("float", "in"),
            "B": ("int", "in"),
            "A": ("int", "in"),
        }

    def check(self, test, got, expected):
        # The default comparison, but naming the statistic that differs.
        g, e = got["stats"], expected["stats"]
        if torch.is_tensor(g) and g.numel() == 5:
            g = g.reshape(5)
            for i, name in enumerate(STAT_NAMES):
                error = compare(
                    f"stats[{i}] ({name})", g[i : i + 1], e[i : i + 1], self.atol, self.rtol
                )
                if error:
                    return error
        return compare("stats", g, e, self.atol, self.rtol) or compare(
            "loss", got["loss"], expected["loss"], self.atol, self.rtol
        )

    def _test(
        self,
        B,
        A,
        clip_eps=0.2,
        vf_clip=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        logits="normal",
        logratio_mean=0.0,
        logratio_std=0.2,
        adv_mean=0.0,
        adv_std=1.0,
        value_scale=1.0,
        value_step=0.3,
    ):
        """A random minibatch. `logits` is "normal", "zeros", "shifted" (rows near +-95), "peaky"
        (one logit 110 above the others in half the rows) or "ramp" (increasing along each row).
        Log-ratios are Normal(logratio_mean, logratio_std) clamped to [-3, 3] and kept off the
        clip boundaries. returns ~ N(0, value_scale^2), old_values = returns + N(0, (value_scale /
        2)^2) and values = old_values + N(0, value_step^2)."""

        def fn(device):
            f64 = dict(device=device, dtype=torch.float64)
            if logits == "zeros":
                x = torch.zeros(B, A, device=device)
            elif logits == "shifted":
                shift = torch.where(torch.rand(B, device=device) < 0.5, 95.0, -95.0)
                x = 2.0 * torch.randn(B, A, device=device) + shift[:, None]
            elif logits == "peaky":
                x = torch.randn(B, A, device=device)
                peak = torch.randint(0, A, (B,), device=device)
                rows = torch.arange(B, device=device)[torch.rand(B, device=device) < 0.5]
                x[rows, peak[rows]] = 110.0
            elif logits == "ramp":
                ramp = torch.linspace(0.0, 8.0, A, device=device)
                x = ramp + 0.5 * torch.randn(B, A, device=device)
            else:
                x = torch.randn(B, A, device=device)
            actions = torch.randint(0, A, (B,), device=device, dtype=torch.int32)
            logp = x.gather(1, actions.long()[:, None]).squeeze(1).double()
            logp -= torch.logsumexp(x.double(), dim=1)
            logratio = (torch.randn(B, **f64) * logratio_std + logratio_mean).clamp(-3.0, 3.0)
            ratio = keep_off_boundaries(logratio.exp(), clip_eps)
            old_log_probs = (logp - ratio.log()).float()
            # The guarantee of the statement, for the float32 inputs actually handed out.
            ratio = (logp - old_log_probs.double()).exp()
            for b in {1.0 - clip_eps, 1.0 + clip_eps}:
                assert b <= 0 or bool(((ratio - b).abs() >= MARGIN * b).all())
            returns = torch.randn(B, **f64) * value_scale
            old_values = returns + 0.5 * value_scale * torch.randn(B, **f64)
            values = old_values + value_step * torch.randn(B, **f64)
            return {
                "logits": x,
                "actions": actions,
                "old_log_probs": old_log_probs,
                "advantages": (torch.randn(B, **f64) * adv_std + adv_mean).float(),
                "returns": returns.float(),
                "old_values": old_values.float(),
                "values": values.float(),
            }

        draw = Draw(fn)
        return {
            "logits": Joint(draw, "logits", (B, A)),
            "actions": Joint(draw, "actions", (B,), "int32"),
            **{k: Joint(draw, k, (B,)) for k in ("old_log_probs", "advantages", "returns")},
            **{k: Joint(draw, k, (B,)) for k in ("old_values", "values")},
            "loss": Empty((1,)),
            "stats": Empty((5,)),
            "clip_eps": clip_eps,
            "vf_clip": vf_clip,
            "vf_coef": vf_coef,
            "ent_coef": ent_coef,
            "B": B,
            "A": A,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "logits": given([[1.0, 2.0, 0.5], [0.0, 0.0, 0.0], [-1.0, 0.5, 2.0], [3.0, -2.0, 0.0]]),
            "actions": given([1, 0, 2, 0], torch.int32),
            "old_log_probs": given([-0.9, -0.75, -0.5, -0.1]),
            "advantages": given([1.0, -1.0, -0.5, 2.0]),
            "returns": given([1.0, 0.0, -1.0, 2.0]),
            "old_values": given([0.5, 0.2, -0.5, 0.0]),
            "values": given([1.5, -0.1, 0.5, 1.8]),
            "loss": Empty((1,)),
            "stats": Empty((5,)),
            "clip_eps": 0.2,
            "vf_clip": 0.5,
            "vf_coef": 0.5,
            "ent_coef": 0.01,
            "B": 4,
            "A": 3,
        }

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked independently in float64 NumPy: loss = -0.1707538 and stats = [-0.4611178,
        # 0.595, 0.7135997, 0.0505392, 0.75] (the statement walks through it).
        tests.append(self.generate_example_test())
        # One action: log-probability 0 and entropy 0 whatever the logit.
        tests.append(self._test(1, 1))
        # A single sample.
        tests.append(self._test(1, 7, logratio_std=0.5))
        # clip_eps = 0: every ratio counts as clipped and the surrogate is -A * min(ratio, 1) for
        # A > 0. With vf_coef = ent_coef = 0 the loss is the policy loss alone.
        tests.append(self._test(300, 6, clip_eps=0.0, vf_coef=0.0, ent_coef=0.0))
        # The first minibatch of every epoch: the policy has not moved, old_log_probs are the
        # current log-probabilities, so ratio = 1, approx_kl = 0 and clipfrac = 0.
        tests.append(self._test(513, 10, logratio_std=0.0))
        # vf_clip = 0: the clipped prediction is old_values itself.
        tests.append(self._test(200, 4, vf_clip=0.0))
        # clip_eps and vf_clip differ and both clip often: catches clipping the value with
        # clip_eps (CleanRL shares one clip_coef) and centering the value clip on returns.
        tests.append(
            self._test(777, 12, clip_eps=0.1, vf_clip=1.0, value_step=1.5, logratio_std=0.3)
        )
        # Advantages far from normalized and every ratio above 1: catches re-normalizing the
        # advantages inside the loss and the reversed estimator (ratio^-1 - 1) + log ratio.
        tests.append(
            self._test(1000, 9, adv_mean=3.0, adv_std=2.0, logratio_mean=0.3, logratio_std=0.1)
        )
        # Rows near +95 and -95: exp overflows (or underflows) without the max subtraction.
        tests.append(self._test(64, 33, logits="shifted"))
        # One logit 110 above the rest in half the rows: their softmax underflows to exactly 0.
        # Catches the entropy as -sum p * log(p) (0 * -inf = NaN) and the ratio as a quotient of
        # probabilities (the taken action often has probability ~1e-48).
        tests.append(self._test(256, 20, logits="peaky"))
        # Many actions with increasing logits: the running max moves in every chunk of a
        # streaming log-sum-exp, so a missing rescale of the running sums shows; 4,000 also
        # leaves a column tail for any power-of-two chunk of 64 or more.
        tests.append(self._test(37, 4000, logits="ramp"))
        # All zeros: uniform policy (entropy log 8), no advantage, perfect critic.
        tests.append(
            self._test(
                64,
                8,
                logits="zeros",
                logratio_std=0.0,
                adv_std=0.0,
                value_scale=0.0,
                value_step=0.0,
            )
        )
        # Large ratios (up to e^3), large negative and positive values, heavy value clipping.
        tests.append(
            self._test(
                500,
                15,
                clip_eps=0.3,
                vf_clip=0.5,
                logratio_std=1.0,
                value_scale=10.0,
                value_step=3.0,
                ent_coef=0.1,
                vf_coef=1.0,
            )
        )
        # Non-power-of-two shapes: tails of row blocks and of the action dimension.
        tests.append(self._test(1025, 18))
        tests.append(self._test(1023, 5, vf_clip=10.0))
        # A realistic Atari minibatch (18 actions) with CleanRL's defaults.
        tests.append(self._test(8192, 18))
        # Many row blocks, with a tail, for the two-stage reduction.
        tests.append(self._test(100_003, 64))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(1_048_576, 64)
