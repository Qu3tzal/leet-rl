from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Constant, Empty, Integers, Normal, TensorSpec


class _Column0(TensorSpec):
    """A random matrix whose column 0 is overwritten: with `last` None every row gets `first`,
    otherwise the rows get a linear ramp from `first` to `last`. With hidden[:, 0] = 1 this adds
    weight[v, 0] to logit v, which shifts or tilts every row of logits."""

    def __init__(self, base, first, last=None):
        super().__init__(base.shape)
        self.dtype, self.base, self.first, self.last = base.dtype, base, first, last

    def materialize(self, device):
        t = self.base.materialize(device)
        if self.last is None:
            t[:, 0] = self.first
        else:
            t[:, 0] = torch.linspace(self.first, self.last, t.shape[0], device=device)
        return t


class Challenge(ChallengeBase):
    name = "Fused LM-Head Log-Probs"
    tags = ["LLM RL"]
    # Products of two bf16 numbers are exact in float32, so implementations differ only in the
    # order (and rounding mode) of the float32 accumulation over H. Tensor-core MMAs accumulate
    # with truncation; measured logit errors reach ~1.3e-6 * sum_k |h_k w_k| at H = 8,192
    # (6e-7 at H = 2,048), against ~5e-8 for the reference's true-fp32 SGEMM. The tests keep
    # sum_k |h_k w_k| / temperature <= ~150, or use small-integer inputs whose logits are exact,
    # so logit errors stay below ~2e-4 and log-probs and entropies (which combine two such errors)
    # measured below 1.5e-4. Rounding the logits to bf16 instead misses by 4e-3 to 0.13 on these
    # tests (up to 2 with larger logits), and folding 1/temperature into bf16 hidden states by
    # 5e-3 to 3e-2; every wrong index, mask or temperature is O(1).
    atol = 1e-3
    rtol = 1e-5

    def reference_impl(
        self,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        tokens: torch.Tensor,
        log_probs: torch.Tensor,
        entropy: torch.Tensor,
        temperature: float,
        N: int,
        H: int,
        V: int,
    ):
        assert hidden.shape == (N, H) and weight.shape == (V, H)
        assert tokens.shape == log_probs.shape == entropy.shape == (N,)
        assert hidden.dtype == weight.dtype == torch.bfloat16
        assert tokens.dtype == torch.int32
        assert log_probs.dtype == entropy.dtype == torch.float32

        w = weight.float()
        rows = max(1, 2**24 // V)  # row chunks keep each float64 [rows, V] temporary <= 128 MB
        for i in range(0, N, rows):
            j = min(i + rows, N)
            # bf16 products are exact in float32 and the runner disables TF32, so this is a true
            # float32 GEMM; the softmax math then runs in float64.
            logits = hidden[i:j].float() @ w.T
            logp = torch.log_softmax(logits.double() / temperature, dim=1)
            log_probs[i:j] = logp.gather(1, tokens[i:j, None].long())[:, 0]
            entropy[i:j] = -(logp.exp() * logp).sum(1)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "hidden": ("bfloat16*", "in"),
            "weight": ("bfloat16*", "in"),
            "tokens": ("int32*", "in"),
            "log_probs": ("float32*", "out"),
            "entropy": ("float32*", "out"),
            "temperature": ("float", "in"),
            "N": ("int", "in"),
            "H": ("int", "in"),
            "V": ("int", "in"),
        }

    def _test(self, N, H, V, temperature=1.0, scale=3.0, hidden=None, weight=None, tokens=None):
        """hidden ~ N(0, 1) and weight ~ N(0, scale^2 / H), so logits have std ~ scale. Any of
        hidden, weight, tokens may instead be a nested list, a real tensor or a TensorSpec."""

        def given(x, dtype):
            if isinstance(x, (TensorSpec, torch.Tensor)):
                return x
            return torch.tensor(x, device=self.device, dtype=dtype)

        bf16 = torch.bfloat16
        if hidden is None:
            hidden = Normal((N, H), dtype="bfloat16")
        if weight is None:
            weight = Normal((V, H), std=scale / H**0.5, dtype="bfloat16")
        if tokens is None:
            tokens = Integers((N,), 0, V)
        return {
            "hidden": given(hidden, bf16),
            "weight": given(weight, bf16),
            "tokens": given(tokens, torch.int32),
            "log_probs": Empty((N,)),
            "entropy": Empty((N,)),
            "temperature": temperature,
            "N": N,
            "H": H,
            "V": V,
        }

    def _on_policy_test(self, N, H, V):
        """Tokens that are likely under the policy, as in RL rollouts: hidden[i] is pulled toward
        weight[tokens[i]] by a factor that grows with i, from log-probs around -8 to almost 0.
        Built on the CPU with a fixed seed (the inputs depend on each other)."""
        g = torch.Generator().manual_seed(30)
        weight = torch.randn(V, H, generator=g) * (3.0 / H**0.5)
        tokens = torch.randint(0, V, (N,), generator=g, dtype=torch.int32)
        pull = torch.linspace(0.0, 1.75, N)[:, None]  # target logit ~ pull * |w|^2 ~ 16 at most
        hidden = 0.5 * torch.randn(N, H, generator=g) + pull * weight[tokens.long()]
        dev = self.device
        return self._test(
            N,
            H,
            V,
            hidden=hidden.bfloat16().to(dev),
            weight=weight.bfloat16().to(dev),
            tokens=tokens.to(dev),
        )

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            2,
            8,
            4,
            temperature=0.5,
            hidden=[
                [1.0, 0.5, 0.0, -1.0, 0.5, 0.0, 0.0, 0.5],
                [0.0, 1.0, -0.5, 0.0, 0.0, -1.0, 1.5, 0.0],
            ],
            weight=[
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
            ],
            tokens=[0, 2],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example: logits [[1.5, 0.5, 0, -1.5], [0, 2, 1, 0]], z = logits / 0.5,
        # log_probs [-0.1719354, -2.1586832], entropy [0.5381394, 0.5146623] (float64 NumPy).
        tests.append(self.generate_example_test())
        # A one-token vocabulary: log_prob 0 and entropy 0 whatever the logit.
        tests.append(self._test(1, 8, 1))
        # Two-token vocabulary, three rows.
        tests.append(self._test(3, 16, 2, tokens=[0, 1, 1]))
        # One row against a large vocabulary: many vocabulary tiles (and splits) to merge.
        tests.append(self._test(1, 64, 20000, temperature=0.9))
        # hidden = 0: every logit is 0, so log_probs = -log(1000) = -6.9077553 and
        # entropy = log(1000) = 6.9077553 exactly, at any temperature.
        tests.append(
            self._test(
                5, 32, 1000, temperature=0.7, hidden=Constant((5, 32), 0.0, dtype="bfloat16")
            )
        )
        # Every logit is about -8 and V = 1000 leaves a partial last vocabulary tile: padding
        # columns must count as -inf. Treating them as logit 0 (loading zero weight rows and
        # forgetting the mask) adds 24 * e^0 = 24 (for any tile width from 32 to 1,024) to a
        # partition function of only about 1000 * e^-7.5 = 0.55: log Z moves by about 3.8.
        tests.append(
            self._test(
                37,
                72,
                1000,
                scale=1.0,
                hidden=_Column0(Normal((37, 72), dtype="bfloat16"), 1.0),
                weight=_Column0(Normal((1000, 72), std=1 / 72**0.5, dtype="bfloat16"), -8.0),
            )
        )
        # Logits rising steeply (-16 to 16) along a large vocabulary, with little noise: almost
        # every tile raises the running max, and V is large enough that each split of a
        # split-vocabulary kernel still holds several tiles. Catches an online softmax that
        # forgets to rescale its running sums (or to shift the entropy term) when the max moves.
        tests.append(
            self._test(
                16,
                64,
                65539,
                hidden=_Column0(Normal((16, 64), dtype="bfloat16"), 1.0),
                weight=_Column0(Normal((65539, 64), std=0.05 / 8, dtype="bfloat16"), -16.0, 16.0),
            )
        )
        # Targets at both ends of the vocabulary, the last one inside a partial tile.
        tests.append(self._test(6, 40, 777, temperature=1.3, tokens=[0, 776, 0, 776, 388, 1]))
        # H = 200 is not a multiple of any K tile (catches reading past the end of a row), and
        # H = 8 is smaller than any tile.
        tests.append(self._test(50, 200, 300, temperature=0.6))
        tests.append(self._test(20, 8, 500))
        # N not a multiple of the token tile.
        tests.append(self._test(1000, 128, 4096, temperature=1.1))
        # Temperature endpoints: 0.25 sharpens (z = 4 * logits), 4 flattens.
        tests.append(self._test(64, 512, 3000, temperature=0.25, scale=2.0))
        tests.append(self._test(64, 256, 3000, temperature=4.0, scale=8.0))
        # Integer inputs give exact logits up to |z| ~ 500 at temperature 0.25: most
        # probabilities underflow even in float64, so p * log(p) must be taken as 0 (computing
        # log(softmax) in float32 gives 0 * -inf = NaN), and exp must be taken after the max.
        tests.append(
            self._test(
                64,
                16,
                5000,
                temperature=0.25,
                hidden=Integers((64, 16), -3, 4, dtype="bfloat16"),
                weight=Integers((5000, 16), -3, 4, dtype="bfloat16"),
            )
        )
        # On-policy tokens: log-probs from about -8 to almost 0, as in an RL batch.
        tests.append(self._on_policy_test(256, 128, 4096))
        # A real large vocabulary (Qwen2.5: 151,936).
        tests.append(self._test(64, 256, 151936, temperature=0.8))
        # The largest hidden size, a long accumulation over H.
        tests.append(self._test(32, 8192, 2048, scale=2.0))
        # A realistic shape: GPT-2's odd vocabulary (50,257) with a 1,024-wide model.
        tests.append(self._test(512, 1024, 50257, temperature=0.8))
        # A full RL micro-batch: more tokens than the usual chunk sizes (1,024 to 4,096 rows, or
        # 2^25 / V = 2,236 rows of 128 MB), so a chunked solution runs several chunks and a
        # partial last one. Catches a chunk loop that forgets to offset tokens (or the outputs)
        # by the chunk start, which every smaller test hides inside a single chunk. It also
        # leaves tails on all three axes (N, H = 96 and V).
        tests.append(self._test(4500, 96, 15000, temperature=1.2))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(4096, 2048, 32768, temperature=1.0)
