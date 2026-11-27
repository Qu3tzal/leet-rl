import math
from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec, compare

# Inputs are drawn so that every probability ratio stays this far from the clip edges
# 1 - clip_eps and 1 + clip_eps: float32 rounding (~1e-6 relative) can then never flip a sample
# between the clipped and the unclipped branch of the surrogate.
RATIO_MARGIN = 0.02


def param_sizes(D, H, A):
    """Sizes of W1 [D, H], b1 [H], Wp [H, A], bp [A], wv [H], bv [1], in their order in params."""
    return [D * H, H, H * A, A, H, 1]


def unpack(theta, D, H, A):
    """Views of the flat parameter vector, in the documented order."""
    W1, b1, Wp, bp, wv, bv = torch.split(theta, param_sizes(D, H, A))
    return W1.view(D, H), b1, Wp.view(H, A), bp, wv, bv


def policy_and_value(theta, obs, D, H, A):
    """The shared-trunk actor-critic: log-probabilities [B, A] and values [B]."""
    W1, b1, Wp, bp, wv, bv = unpack(theta, D, H, A)
    h = torch.tanh(obs @ W1 + b1)
    return torch.log_softmax(h @ Wp + bp, dim=1), h @ wv + bv


def ppo_loss(theta, obs, actions, old_log_probs, advantages, returns, coefs, D, H, A):
    """The PPO loss of the minibatch (CleanRL's formulation), in the dtype of theta."""
    clip_eps, vf_coef, ent_coef = coefs
    log_pi, value = policy_and_value(theta, obs, D, H, A)
    ratio = torch.exp(log_pi.gather(1, actions[:, None]).squeeze(1) - old_log_probs)
    surrogate = torch.min(ratio * advantages, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantages)
    pg_loss = -surrogate.mean()
    v_loss = 0.5 * ((value - returns) ** 2).mean()
    entropy = -(log_pi.exp() * log_pi).sum(1).mean()
    return pg_loss + vf_coef * v_loss - ent_coef * entropy


class JointDraw:
    """Draws all the random tensors of one test together, the first time one of them is
    materialized, i.e. after the runner has seeded the RNG. They cannot be independent lazy specs:
    old_log_probs depend on the policy, and the Adam state on the gradient."""

    def __init__(self, draw):
        self.draw, self.values = draw, None

    def get(self, name, device):
        if self.values is None:
            self.values = self.draw(device)
        return self.values[name]


class Joint(TensorSpec):
    """One tensor of a JointDraw."""

    def __init__(self, joint, name, shape, dtype):
        super().__init__(shape, dtype)
        self.joint, self.name = joint, name

    def materialize(self, device):
        return self.joint.get(self.name, device)


class Challenge(ChallengeBase):
    name = "PPO Update Step"
    tags = ["PPO"]
    # The outputs live on very different scales (parameters ~1, Adam moments ~ the gradient and
    # its square), so each one gets its own tolerance in check(). See TOLERANCES.
    atol = 1e-6
    rtol = 1e-6

    def reference_impl(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        params: torch.Tensor,
        adam_m: torch.Tensor,
        adam_v: torch.Tensor,
        loss: torch.Tensor,
        step: int,
        clip_eps: float,
        vf_coef: float,
        ent_coef: float,
        lr: float,
        beta1: float,
        beta2: float,
        adam_eps: float,
        max_grad_norm: float,
        B: int,
        D: int,
        H: int,
        A: int,
    ):
        P = sum(param_sizes(D, H, A))
        assert obs.shape == (B, D) and obs.dtype == torch.float32
        assert actions.shape == (B,) and actions.dtype == torch.int32
        for t in (old_log_probs, advantages, returns):
            assert t.shape == (B,) and t.dtype == torch.float32
        for t in (params, adam_m, adam_v):
            assert t.shape == (P,) and t.dtype == torch.float32
        assert loss.shape == (1,) and loss.dtype == torch.float32
        assert step >= 1

        # Forward and backward in float64 with autograd.
        theta = params.double().requires_grad_()
        total = ppo_loss(
            theta,
            obs.double(),
            actions.long(),
            old_log_probs.double(),
            advantages.double(),
            returns.double(),
            (clip_eps, vf_coef, ent_coef),
            D,
            H,
            A,
        )
        (grad,) = torch.autograd.grad(total, theta)

        # Global gradient-norm clipping, as torch.nn.utils.clip_grad_norm_.
        grad = grad * (max_grad_norm / (grad.norm() + 1e-6)).clamp(max=1.0)

        # Adam, as torch.optim.Adam (no weight decay, no amsgrad).
        m = beta1 * adam_m.double() + (1 - beta1) * grad
        v = beta2 * adam_v.double() + (1 - beta2) * grad * grad
        step_size = lr / (1 - beta1**step)
        denom = v.sqrt() / math.sqrt(1 - beta2**step) + adam_eps
        params.copy_(theta.detach() - step_size * m / denom)
        adam_m.copy_(m)
        adam_v.copy_(v)
        loss.copy_(total.detach().reshape(1))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "obs": ("float32*", "in"),
            "actions": ("int32*", "in"),
            "old_log_probs": ("float32*", "in"),
            "advantages": ("float32*", "in"),
            "returns": ("float32*", "in"),
            "params": ("float32*", "inout"),
            "adam_m": ("float32*", "inout"),
            "adam_v": ("float32*", "inout"),
            "loss": ("float32*", "out"),
            "step": ("int", "in"),
            "clip_eps": ("float", "in"),
            "vf_coef": ("float", "in"),
            "ent_coef": ("float", "in"),
            "lr": ("float", "in"),
            "beta1": ("float", "in"),
            "beta2": ("float", "in"),
            "adam_eps": ("float", "in"),
            "max_grad_norm": ("float", "in"),
            "B": ("int", "in"),
            "D": ("int", "in"),
            "H": ("int", "in"),
            "A": ("int", "in"),
        }

    # Each output is compared with its own (atol, rtol): parameters are O(1) and move by ~lr,
    # the moments live on the scale of the gradient and of its square. Measured on every test over
    # ten seeds, the editorial solutions use at most this fraction of each tolerance:
    #   params 0.09, adam_m 0.29, adam_v 0.13, loss 0.03
    # and so does the worst summation order (gradients accumulated one row at a time). That
    # includes the float32 scalars that CUDA and JAX receive: beta2 = 0.999 rounds to
    # 0.99900001, which shifts 1 - beta2 by 1.3e-5 relative, hence adam_v's rtol. The logits
    # near 100 of one test cost ~1e-5 of relative precision in float32; adam_m's atol also
    # accepts a kernel that accumulates the logits onto the bias (the dot product h @ Wp starts
    # from bp instead of adding it last), which uses 0.4 of it. A wrong term, mask or index
    # changes some output by far more (see the targeted tests below).
    TOLERANCES = {
        "params": (1e-6, 1e-6),
        "adam_m": (3e-7, 1e-5),
        "adam_v": (1e-10, 1e-4),
        "loss": (1e-5, 1e-5),
    }

    def check(self, test, got, expected):
        for name, e in expected.items():
            error = compare(name, got[name], e, *self.TOLERANCES[name])
            if error:
                return error
        return None

    def _test(
        self,
        B,
        D,
        H,
        A,
        *,
        step=10,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        lr=1e-3,
        beta1=0.9,
        beta2=0.999,
        adam_eps=1e-8,
        max_grad_norm=0.5,
        obs_std=1.0,
        logit_std=1.0,
        logit_shift=0.0,
        adv_mean=0.0,
        adv_std=1.0,
        ret_mean=0.0,
        ratios=(0.5, 1.6),
    ):
        """A random minibatch, network and Adam state, drawn lazily (see JointDraw)."""
        P = sum(param_sizes(D, H, A))

        def draw(dev):
            f64 = torch.float64

            def randn(*shape):
                return torch.randn(shape, device=dev, dtype=f64)

            obs = obs_std * randn(B, D)
            theta = torch.cat(
                [
                    randn(D * H) / math.sqrt(D),  # W1: unit-variance pre-activations
                    0.1 * randn(H),  # b1
                    logit_std * randn(H * A) * 2 / math.sqrt(H),  # Wp
                    0.1 * randn(A) + logit_shift,  # bp
                    randn(H) / math.sqrt(H),  # wv
                    0.1 * randn(1),  # bv
                ]
            )
            # Round to float32 first: everything below derives from the values the solution sees.
            obs, theta = obs.float().double(), theta.float().double()

            # Actions as if sampled in the rollout: half from the policy itself, half uniform.
            log_pi, _ = policy_and_value(theta, obs, D, H, A)
            actions = torch.multinomial(0.5 * log_pi.exp() + 0.5 / A, 1).squeeze(1)
            # Ratios drawn from `ratios`, then pushed RATIO_MARGIN away from the clip edges.
            ratio = torch.empty(B, device=dev, dtype=f64).uniform_(*ratios)
            for edge in (1 - clip_eps, 1 + clip_eps):
                d = ratio - edge
                push = torch.where(d >= 0, RATIO_MARGIN, -RATIO_MARGIN)
                ratio = torch.where(d.abs() < RATIO_MARGIN, edge + push, ratio)
            old_log_probs = (log_pi.gather(1, actions[:, None]).squeeze(1) - ratio.log()).float()
            advantages = (adv_mean + adv_std * randn(B)).float()
            returns = (ret_mean + randn(B)).float()

            # A realistic Adam state after step - 1 steps: moments on the scale of each tensor's
            # gradient, so that no element's normalized update hinges on rounding (v is never ~0).
            theta.requires_grad_()
            loss = ppo_loss(
                theta,
                obs,
                actions,
                old_log_probs.double(),
                advantages.double(),
                returns.double(),
                (clip_eps, vf_coef, ent_coef),
                D,
                H,
                A,
            )
            (g,) = torch.autograd.grad(loss, theta)
            sizes = param_sizes(D, H, A)
            rms = torch.stack([x.square().mean().sqrt() for x in torch.split(g, sizes)])
            rms = rms.clamp(min=1e-3 * float(rms.max()) + 1e-12)
            scale = torch.repeat_interleave(rms, torch.tensor(sizes, device=dev))
            m = (1 - beta1 ** (step - 1)) * scale * randn(P)
            v = (1 - beta2 ** (step - 1)) * scale**2 * torch.empty_like(scale).uniform_(0.5, 2.0)
            return {
                "obs": obs.float(),
                "actions": actions.int(),
                "old_log_probs": old_log_probs,
                "advantages": advantages,
                "returns": returns,
                "params": theta.detach().float(),
                "adam_m": m.float(),
                "adam_v": v.float(),
            }

        joint = JointDraw(draw)
        shapes = {
            "obs": ((B, D), "float32"),
            "actions": ((B,), "int32"),
            "old_log_probs": ((B,), "float32"),
            "advantages": ((B,), "float32"),
            "returns": ((B,), "float32"),
            "params": ((P,), "float32"),
            "adam_m": ((P,), "float32"),
            "adam_v": ((P,), "float32"),
        }
        test = {name: Joint(joint, name, *spec) for name, spec in shapes.items()}
        return {
            **test,
            "loss": Empty((1,)),
            "step": step,
            "clip_eps": clip_eps,
            "vf_coef": vf_coef,
            "ent_coef": ent_coef,
            "lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "adam_eps": adam_eps,
            "max_grad_norm": max_grad_norm,
            "B": B,
            "D": D,
            "H": H,
            "A": A,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "obs": given([[1.0, -0.5], [0.5, 2.0]]),
            "actions": given([1, 0], torch.int32),
            "old_log_probs": given([-1.3, -0.5]),
            "advantages": given([1.0, -0.5]),
            "returns": given([0.5, -0.2]),
            # W1 = [[0.5, -0.25], [0.25, 0.75]], b1 = [0.1, -0.1], Wp = [[1, -1], [0.5, 0.25]],
            # bp = [0, 0.2], wv = [0.8, -0.6], bv = [0.05]
            "params": given(
                [0.5, -0.25, 0.25, 0.75, 0.1, -0.1, 1.0, -1.0, 0.5, 0.25, 0.0, 0.2, 0.8, -0.6, 0.05]
            ),
            "adam_m": given([0.0] * 15),
            "adam_v": given([0.0] * 15),
            "loss": Empty((1,)),
            "step": 1,
            "clip_eps": 0.2,
            "vf_coef": 0.5,
            "ent_coef": 0.01,
            "lr": 0.01,
            "beta1": 0.9,
            "beta2": 0.999,
            "adam_eps": 1e-8,
            "max_grad_norm": 0.25,
            "B": 2,
            "D": 2,
            "H": 2,
            "A": 2,
        }

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        no_clip = 1e6  # max_grad_norm that never clips
        tests = []
        # The example, checked against an independent float64 NumPy computation with a
        # hand-derived backward: loss -0.25540757, gradient norm 0.33185342 (clipped by 0.7533),
        # adam_m[0:4] = [0.007182027, -0.002182521, 0.013349806, -0.000129256].
        tests.append(self.generate_example_test())
        # Minimal sizes: one sample, one input feature, one hidden unit, two actions.
        tests.append(self._test(1, 1, 1, 2, step=3))
        # Tiny odd sizes: every tile of a kernel is a tail.
        tests.append(self._test(3, 5, 7, 3))
        # clip_eps = 0: every ratio is outside the (empty) trust region on one side.
        tests.append(self._test(64, 8, 16, 4, clip_eps=0.0))
        # clip_eps huge: never clipped, the plain importance-weighted policy gradient.
        tests.append(self._test(64, 8, 16, 4, clip_eps=1000.0))
        # Many ratios far outside [1 - eps, 1 + eps] with advantages of both signs: catches
        # min/max swapped and "no gradient whenever the ratio is outside the range" (the clip only
        # removes the gradient when it would push the ratio further out).
        tests.append(self._test(128, 16, 32, 6, ratios=(0.3, 2.5)))
        # The three loss terms in isolation, with beta1 = 0 so that adam_m is exactly the
        # gradient, and no clipping: entropy only (catches a wrong entropy gradient such as
        # -p log p without the + entropy term, or the bonus with the wrong sign)...
        tests.append(
            self._test(
                256,
                12,
                40,
                5,
                adv_std=0.0,
                vf_coef=0.0,
                ent_coef=0.5,
                beta1=0.0,
                max_grad_norm=no_clip,
            )
        )
        # ...value only (catches the missing 0.5, and a value gradient that skips the trunk)...
        tests.append(
            self._test(
                256,
                12,
                40,
                5,
                adv_std=0.0,
                vf_coef=1.0,
                ent_coef=0.0,
                beta1=0.0,
                max_grad_norm=no_clip,
            )
        )
        # ...and the clipped surrogate only (catches a missing ratio factor in
        # d(ratio * adv) / d log pi, and a softmax Jacobian without the -p term).
        tests.append(
            self._test(
                256,
                12,
                40,
                5,
                ratios=(0.3, 2.5),
                vf_coef=0.0,
                ent_coef=0.0,
                beta1=0.0,
                max_grad_norm=no_clip,
            )
        )
        # All-zero observations and advantages: W1's gradient is exactly zero.
        tests.append(self._test(100, 10, 20, 4, obs_std=0.0, adv_std=0.0))
        # Negative advantages and returns, with a nonzero mean: catches normalizing the
        # advantages (CleanRL's norm_adv), which this challenge does not do.
        tests.append(self._test(200, 10, 20, 4, adv_mean=-2.0, ret_mean=-3.0))
        # Strong clipping: catches per-tensor clipping and moments updated with the unclipped
        # gradient.
        tests.append(self._test(300, 20, 50, 8, max_grad_norm=0.01))
        # A tiny gradient (norm ~1e-4) clipped to 2e-5, at step 1 with adam_eps on the scale of
        # the clipped entries, where Adam's first update lr * g / (|g| + adam_eps) depends on the
        # scale of g. The 1e-6 of clip_grad_norm_ then changes the clipping coefficient by a few
        # percent: catches min(1, max_grad_norm / norm) without it.
        tests.append(
            self._test(
                64,
                8,
                16,
                4,
                step=1,
                lr=1e-2,
                adam_eps=1e-6,
                max_grad_norm=2e-5,
                adv_std=1e-4,
                vf_coef=1e-4,
                ent_coef=1e-4,
            )
        )
        # Adam at step 2 with a large eps: catches eps added before the bias correction
        # ((sqrt(v) + eps) / sqrt(1 - beta2^t)) and bias corrections with t - 1 or t + 1. Without
        # clipping, also catches a gradient summed instead of averaged over the minibatch.
        tests.append(self._test(300, 20, 50, 8, step=2, adam_eps=1e-2, max_grad_norm=no_clip))
        # Adam endpoints: beta1 = 0 (no momentum), a fast beta2, bias corrections ~ 1.
        tests.append(self._test(300, 20, 50, 8, step=1000, beta1=0.0, beta2=0.9))
        # Logits around 100 with a wide spread: exp(logits) overflows float32, so this catches a
        # softmax without max subtraction and log(softmax) instead of log_softmax (log 0 = -inf).
        tests.append(self._test(500, 16, 64, 18, logit_shift=100.0, logit_std=5.0))
        # Non-power-of-two sizes with partial row blocks.
        tests.append(self._test(1000, 37, 100, 7))
        # The largest allowed network, and the largest batch (512 gradient shards of 32 rows).
        tests.append(self._test(512, 128, 256, 32, lr=2.5e-4, adam_eps=1e-5))
        tests.append(self._test(16384, 24, 64, 6))
        # A realistic PPO minibatch (the performance configuration, at another Adam step).
        tests.append(self._test(4096, 64, 256, 16, lr=2.5e-4, adam_eps=1e-5))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(4096, 64, 256, 16, step=100, lr=2.5e-4, adam_eps=1e-5)
