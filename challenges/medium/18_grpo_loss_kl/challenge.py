from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec


class _Joint:
    """Draws several correlated inputs (old = current minus a log-ratio, ref = current plus a
    drift, a mask with at least one token per row...) in one go. The first part the runner
    materializes draws them all, with the RNG state the runner seeded for this test, so these
    inputs are as reproducible as the built-in lazy specs and change with every stress seed."""

    def __init__(self, sample):
        self.sample, self.cache = sample, {}

    def part(self, name, shape, dtype="float32"):
        return _Part(self, name, shape, dtype)


class _Part(TensorSpec):
    def __init__(self, joint, name, shape, dtype):
        super().__init__(shape, dtype)
        self.joint, self.name = joint, name

    def materialize(self, device):
        if not self.joint.cache:
            self.joint.cache = self.joint.sample(device)
        return self.joint.cache.pop(self.name)


class Challenge(ChallengeBase):
    name = "GRPO Loss with KL Penalty"
    tags = ["LLM RL"]
    # The output is one scalar: a mean of O(1) per-token terms. The reference sums in float64; a
    # float32 solution's rounding error (any summation order) stays below 1e-6 even for the
    # 16.8M-token performance test, and every bug the targeted tests encode moves the loss by
    # more than 1e-3. The loss can be near 0 (group-normalized advantages cancel), hence atol.
    atol = 1e-5
    rtol = 1e-5

    def reference_impl(
        self,
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
        loss: torch.Tensor,
        eps_low: float,
        eps_high: float,
        beta: float,
        aggregation: int,
        B: int,
        L: int,
    ):
        for t in (log_probs, old_log_probs, ref_log_probs, mask):
            assert t.shape == (B, L)
        assert advantages.shape == (B,) and loss.shape == (1,)
        assert log_probs.dtype == old_log_probs.dtype == ref_log_probs.dtype == torch.float32
        assert advantages.dtype == loss.dtype == torch.float32
        assert mask.dtype == torch.uint8
        assert aggregation in (0, 1)

        lp, old, ref = log_probs.double(), old_log_probs.double(), ref_log_probs.double()
        adv = advantages.double()[:, None]  # one advantage per sequence, shared by its tokens
        ratio = torch.exp(lp - old)
        clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
        surrogate = torch.minimum(ratio * adv, clipped * adv)
        log_rho = ref - lp
        kl = torch.exp(log_rho) - log_rho - 1.0  # k3 estimator of KL(policy || reference)
        token_loss = -(surrogate - beta * kl)
        # Select, do not multiply: padding may hold values whose exp overflows (0 * inf = NaN).
        valid = mask.bool()
        token_loss = torch.where(valid, token_loss, 0.0)
        row_sum = token_loss.sum(dim=1)
        row_count = valid.sum(dim=1).double()
        if aggregation == 0:  # GRPO: average each sequence over its tokens, then over sequences
            result = (row_sum / row_count).mean()
        else:  # DAPO token-level: every response token in the batch weighs the same
            result = row_sum.sum() / row_count.sum()
        loss[0] = result

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "log_probs": ("float32*", "in"),
            "old_log_probs": ("float32*", "in"),
            "ref_log_probs": ("float32*", "in"),
            "advantages": ("float32*", "in"),
            "mask": ("uint8*", "in"),
            "loss": ("float32*", "out"),
            "eps_low": ("float", "in"),
            "eps_high": ("float", "in"),
            "beta": ("float", "in"),
            "aggregation": ("int", "in"),
            "B": ("int", "in"),
            "L": ("int", "in"),
        }

    # ------------------------------------------------------------------ test builders
    def _given(self, B, L, lp, old, ref, adv, mask, eps_low, eps_high, beta, aggregation):
        def t(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        return {
            "log_probs": t(lp),
            "old_log_probs": t(old),
            "ref_log_probs": t(ref),
            "advantages": t(adv),
            "mask": t(mask, torch.uint8),
            "loss": Empty((1,)),
            "eps_low": eps_low,
            "eps_high": eps_high,
            "beta": beta,
            "aggregation": aggregation,
            "B": B,
            "L": L,
        }

    def _test(
        self,
        B,
        L,
        aggregation,
        eps_low=0.2,
        eps_high=0.28,
        beta=0.04,
        lengths="uniform",
        p_keep=None,
        lp_range=None,
        ratio_std=0.2,
        ratio_band=None,
        drift=(0.0, 0.3),
        group=8,
        adv_sign=None,
        pad=None,
    ):
        """Random inputs shaped like a GRPO batch.

        lengths: "uniform" (right-padded responses of 1..L tokens), "full", or a list of lengths.
        p_keep: instead, a scattered mask (multi-turn: tool outputs masked out), each token kept
            with probability p_keep, plus one forced token so that no row is empty.
        lp_range: current log-probs uniform in it; default -Exponential(1) (mostly likely tokens).
        ratio_std / ratio_band: log(ratio) ~ N(0, ratio_std), or ratio uniform in ratio_band.
        drift: (mean, std) of ref - log_probs; None makes ref equal to log_probs exactly.
        group: advantages are group-normalized binary rewards over groups of this many sequences
            (B must be a multiple); adv_sign forces them positive (+1) or negative (-1).
        pad: if given, padding positions hold garbage of magnitude up to pad.
        """

        def sample(device):
            def uniform(low, high, shape=(B, L)):
                return torch.empty(shape, device=device).uniform_(low, high)

            if lp_range is None:
                lp = -torch.empty((B, L), device=device).exponential_(1.0).clamp_(max=30.0)
            else:
                lp = uniform(*lp_range)
            if ratio_band is None:
                log_ratio = (torch.randn((B, L), device=device) * ratio_std).clamp_(-5.0, 5.0)
            else:
                log_ratio = torch.log(uniform(*ratio_band))
            # Log-probabilities are <= 0; clamping old at 0 keeps |lp - old| <= 5 as well.
            old = (lp - log_ratio).clamp_(max=0.0) if lp_range is None else lp - log_ratio
            if drift is None:
                ref = lp.clone()
            else:
                x = (torch.randn((B, L), device=device) * drift[1] + drift[0]).clamp_(-5.0, 5.0)
                ref = (lp + x).clamp_(max=0.0)

            if p_keep is not None:
                keep = torch.rand((B, L), device=device) < p_keep
                keep[torch.arange(B, device=device), torch.randint(0, L, (B,), device=device)] = 1
            else:
                if lengths == "uniform":
                    n = torch.randint(1, L + 1, (B,), device=device)
                elif lengths == "full":
                    n = torch.full((B,), L, device=device)
                else:
                    n = torch.tensor(lengths, device=device)
                keep = torch.arange(L, device=device)[None, :] < n[:, None]

            if adv_sign is None:
                rewards = (torch.rand((B // group, group), device=device) < 0.5).float()
                adv = (rewards - rewards.mean(1, keepdim=True)) / (
                    rewards.std(1, keepdim=True) + 1e-4
                )
                adv = adv.reshape(B)
            else:
                adv = adv_sign * uniform(0.1, 2.0, (B,))

            if pad is not None:
                for t in (lp, old, ref):
                    garbage = uniform(-pad, pad)
                    t.copy_(torch.where(keep, t, garbage))
            return {
                "log_probs": lp,
                "old_log_probs": old,
                "ref_log_probs": ref,
                "advantages": adv,
                "mask": keep.to(torch.uint8),
            }

        assert adv_sign is not None or B % group == 0
        joint = _Joint(sample)
        return {
            "log_probs": joint.part("log_probs", (B, L)),
            "old_log_probs": joint.part("old_log_probs", (B, L)),
            "ref_log_probs": joint.part("ref_log_probs", (B, L)),
            "advantages": joint.part("advantages", (B,)),
            "mask": joint.part("mask", (B, L), "uint8"),
            "loss": Empty((1,)),
            "eps_low": eps_low,
            "eps_high": eps_high,
            "beta": beta,
            "aggregation": aggregation,
            "B": B,
            "L": L,
        }

    def _example(self, aggregation):
        # Sequence 0 (A = +1, four tokens) and sequence 1 (A = -1, two tokens, then padding
        # holding arbitrary values). Ratios exp(lp - old) are 1, e^0.25, e^0.5, e^-0.5 and
        # e^0.5, e^-0.5: inside the band, above it and below it, for both signs of A.
        return self._given(
            2,
            4,
            lp=[[-1.0, -0.75, -0.5, -2.0], [-0.5, -1.5, 3.0, 0.0]],
            old=[[-1.0, -1.0, -1.0, -1.5], [-1.0, -1.0, -4.0, 0.0]],
            ref=[[-1.0, -1.0, -1.0, -1.0], [-0.5, -1.0, 9.0, 0.0]],
            adv=[1.0, -1.0],
            mask=[[1, 1, 1, 1], [1, 1, 0, 0]],
            eps_low=0.2,
            eps_high=0.3,
            beta=0.1,
            aggregation=aggregation,
        )

    def generate_example_test(self) -> Dict[str, Any]:
        return self._example(0)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked by hand and with a separate float64 script: per-token losses
        # [-1, -1.2811453, -1.2893469, -0.5347025] and [1.6487213, 0.8148721], so the GRPO loss
        # is 0.102749006 and the token-level loss -0.273600225.
        tests.append(self._example(0))
        tests.append(self._example(1))
        # A single token: both aggregations reduce to that token's loss.
        tests.append(self._test(1, 1, 0, adv_sign=1))
        # One single-token sequence next to a full one (L = 1,000): the two aggregations differ
        # by ~1,000x in how they weigh them. Catches swapping the modes, dividing each sequence
        # by L instead of by its own length, and dividing mode 1 by B * L.
        tests.append(self._test(2, 1000, 0, lengths=[1, 1000], adv_sign=1, ratio_std=0.4))
        tests.append(self._test(2, 1000, 1, lengths=[1000, 1], adv_sign=-1, ratio_std=0.4))
        # Ratios spread over both clip edges (DAPO's clip-higher: eps_low != eps_high), for
        # positive and negative advantages. Catches a symmetric clip, swapped eps_low/eps_high,
        # max instead of min, and dropping the unclipped term.
        tests.append(
            self._test(
                16, 256, 1, eps_low=0.2, eps_high=0.28, ratio_band=(0.65, 1.45), lp_range=(-6, -1)
            )
        )
        tests.append(
            self._test(
                16, 256, 0, eps_low=0.1, eps_high=0.4, ratio_band=(0.8, 1.55), lp_range=(-6, -1)
            )
        )
        # eps_low = eps_high = 0: the clipped ratio is exactly 1.
        tests.append(self._test(8, 64, 0, eps_low=0.0, eps_high=0.0, ratio_std=0.3, beta=0.0))
        # The policy has become more confident than the reference (ref < lp everywhere), with a
        # large beta. k3 is not symmetric, so this catches the reversed direction
        # exp(lp - ref) - (lp - ref) - 1, and the k1 / k2 estimators.
        tests.append(self._test(8, 128, 1, beta=0.5, drift=(-1.0, 0.3)))
        # lp == ref: the KL term is exactly 0 (catches a missing "- 1" in k3), with a beta big
        # enough that any leftover would show.
        tests.append(self._test(8, 128, 0, beta=1.0, drift=None))
        # All zeros (lp = old = ref, A = 0): the loss is exactly 0.
        zeros = [[0.0] * 8] * 4
        tests.append(
            self._given(
                4,
                8,
                lp=zeros,
                old=zeros,
                ref=zeros,
                adv=[0.0] * 4,
                mask=[[1] * 8, [1] * 3 + [0] * 5] * 2,
                eps_low=0.2,
                eps_high=0.28,
                beta=0.04,
                aggregation=1,
            )
        )
        # beta = 0 with a strongly drifted reference: no KL term at all.
        tests.append(self._test(8, 128, 1, beta=0.0, drift=(0.0, 2.0)))
        # Log-ratios and KL arguments out to the limits of the constraints (|x| <= 5), with
        # negative advantages so that every token loss is positive (no cancellation). Catches
        # safety clamps that some libraries add and the definition does not have: verl's dual
        # clip of negative advantages (clip_ratio_c = 3 caps -s at 3|A|) and its clamp of
        # low_var_kl to [-10, 10] (k3 reaches e^5 - 6 = 142 here).
        tests.append(
            self._test(
                16,
                256,
                1,
                beta=0.1,
                adv_sign=-1,
                lp_range=(-60.0, -10.0),
                ratio_std=2.5,
                drift=(2.5, 2.0),
            )
        )
        # Scattered masks (multi-turn rollouts with tool outputs masked out): the response is not
        # a prefix, so lengths cannot be read off the first 0. The masked positions hold finite
        # garbage (|x| <= 20), so reading the wrong tokens shows. Negative advantages only.
        tests.append(self._test(24, 333, 0, p_keep=0.3, adv_sign=-1, pad=20.0))
        # Padding holds huge garbage (exp overflows to inf, even in float64): a solution that
        # multiplies by the mask instead of selecting gets 0 * inf = NaN.
        tests.append(self._test(16, 200, 1, pad=1000.0, beta=0.1))
        # Very unlikely tokens (log-probs near -100): exp(lp) underflows in float32, so a
        # ratio computed as exp(lp) / exp(old) is 0 / 0. Only the difference is safe.
        tests.append(self._test(8, 96, 0, lp_range=(-110.0, -90.0), drift=(0.5, 0.5), beta=0.2))
        # Non-power-of-two sizes that leave tails in every block and vector width.
        tests.append(self._test(7, 4099, 1, adv_sign=1))
        tests.append(self._test(40, 1027, 0))
        # GRPO mode on rows longer than the few thousand tokens one thread block usually reduces: a
        # row's mean is its total over its count. Catches averaging the means of a row's chunks,
        # which is wrong as soon as the chunks hold different numbers of response tokens.
        tests.append(
            self._test(
                8,
                12289,
                0,
                lengths=[12289, 9000, 5000, 4097, 4096, 2500, 1, 12288],
                adv_sign=1,
                ratio_std=0.5,
            )
        )
        # Many short responses: B = 1,500 rows, more than one finalize pass covers.
        tests.append(self._test(1500, 40, 1, adv_sign=1, eps_low=0.1, eps_high=0.1))
        # A realistic micro-batch: 8 prompts x 8 samples, responses up to 2,048 tokens.
        tests.append(self._test(64, 2048, 0))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # 128 prompts x 8 samples, responses right-padded to 16,384 tokens.
        return self._test(1024, 16384, 0, eps_low=0.2, eps_high=0.28, beta=0.04)
