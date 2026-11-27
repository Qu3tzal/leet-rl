from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, Integers, Normal, TensorSpec, Uniform


class Lazy(TensorSpec):
    """A tensor built by `make(device)` when the test runs, after the runner has seeded the RNG.
    Used for structured logits (peaked rows, ramps, maxima placed in the tail) that the core
    distributions cannot express, so that stress rounds still draw fresh values."""

    def __init__(self, shape, dtype, make):
        super().__init__(shape, dtype)
        self.make = make

    def materialize(self, device):
        t = self.make(device)
        assert t.shape == self.shape and t.dtype == self.dtype
        return t


class Challenge(ChallengeBase):
    name = "Token Log-Probs and Entropy"
    tags = ["LLM RL"]
    # The reference works in float64. A float32 solution differs from it by the rounding of
    # x = logits / temperature (|x| <= 512, so at most ~3e-5, and exactly 0 for the power-of-two
    # temperatures of the extreme-magnitude tests) and by its summation error. Tree reductions
    # (lanes, warps, blocks, torch) stay below 1e-5. One sequential float32 accumulator per row
    # (one thread per row) is the worst order: terms below half an ulp of the running sum are
    # dropped, which measured up to 3.6e-4 beyond rtol at V = 262,144 over 41 seeds, hence
    # atol = 1e-3. Every wrong index, temperature or missing term tried needed an atol of 0.06 or
    # more, bf16 arithmetic 0.2, and even half-precision exponentials 4e-3.
    atol = 1e-3
    rtol = 1e-4

    def reference_impl(
        self,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        log_probs: torch.Tensor,
        entropy: torch.Tensor,
        temperature: float,
        N: int,
        V: int,
    ):
        assert logits.shape == (N, V) and logits.dtype == torch.bfloat16
        assert tokens.shape == (N,) and tokens.dtype == torch.int32
        assert log_probs.shape == entropy.shape == (N,)
        assert log_probs.dtype == entropy.dtype == torch.float32
        assert temperature > 0
        assert 0 <= int(tokens.min()) and int(tokens.max()) < V

        # Rows are processed in chunks of about 4M elements only to bound the float64
        # temporaries (x, log-softmax, probabilities, products: 32 MB each) for large inputs.
        rows = max(1, 2**22 // V)
        for start in range(0, N, rows):
            end = min(N, start + rows)
            x = logits[start:end].double() / temperature
            logp = torch.log_softmax(x, dim=-1)
            log_probs[start:end] = logp.gather(1, tokens[start:end, None].long()).squeeze(1)
            # log_softmax stays finite where exp(logp) underflows, so 0 * log 0 never appears.
            entropy[start:end] = -(logp.exp() * logp).sum(dim=-1)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "logits": ("bfloat16*", "in"),
            "tokens": ("int32*", "in"),
            "log_probs": ("float32*", "out"),
            "entropy": ("float32*", "out"),
            "temperature": ("float", "in"),
            "N": ("int", "in"),
            "V": ("int", "in"),
        }

    def _test(self, N, V, temperature=1.0, logits=None, tokens=None):
        """logits/tokens: None (random), a nested list, a real tensor or a TensorSpec."""

        def given(x, dtype):
            if x is None or isinstance(x, TensorSpec) or torch.is_tensor(x):
                return x
            return torch.tensor(x, device=self.device, dtype=dtype)

        logits = given(logits, torch.bfloat16)
        tokens = given(tokens, torch.int32)
        return {
            "logits": Normal((N, V), 0.0, 4.0, dtype="bfloat16") if logits is None else logits,
            "tokens": Integers((N,), 0, V) if tokens is None else tokens,
            "log_probs": Empty((N,)),
            "entropy": Empty((N,)),
            "temperature": temperature,
            "N": N,
            "V": V,
        }

    def _rows(self, N):
        return torch.arange(N, device=self.device)

    def generate_example_test(self) -> Dict[str, Any]:
        return self._test(
            3,
            4,
            temperature=2.0,
            logits=[[1.0, 1.0, 1.0, 1.0], [2.0, 0.0, 0.0, -2.0], [6.0, 0.0, 2.0, 0.0]],
            tokens=[2, 0, 3],
        )

    def _peaked(self, N, V):
        """One logit of +64 per row, the others uniform in [-64, -48]: every probability but
        one is below e^-112, which underflows to 0 in float32. Even rows score the peak token
        (log-prob ~0), odd rows a background token (log-prob ~-120)."""
        peak = (self._rows(N) * 7919 + 13) % V
        tokens = torch.where(self._rows(N) % 2 == 0, peak, (peak + 1 + 97 * self._rows(N)) % V)

        def make(device):
            x = torch.empty(N, V, device=device).uniform_(-64.0, -48.0)
            x[torch.arange(N, device=device), peak.to(device)] = 64.0
            return x.bfloat16()

        return self._test(N, V, 1.0, Lazy((N, V), "bfloat16", make), tokens.int())

    def _ramps(self, N, V, temperature):
        """Even rows increase along the vocabulary and odd rows decrease, from -20 to +20 times a
        random slope: in the increasing rows the running maximum grows in every block."""

        def make(device):
            v = torch.linspace(-20.0, 20.0, V, device=device)
            slope = torch.empty(N, 1, device=device).uniform_(0.5, 1.0)
            sign = 1.0 - 2.0 * (torch.arange(N, device=device)[:, None] % 2)
            return (sign * slope * v).bfloat16()

        return self._test(N, V, temperature, Lazy((N, V), "bfloat16", make))

    def _tail_max(self, N, V):
        """All-negative logits (mean -8) with the row maximum (+5) at index V - 1 in every third
        row, and tokens at the first and last index."""
        r = self._rows(N)
        tokens = torch.where(r % 3 == 0, V - 1, torch.where(r % 3 == 1, 0, (r * 7717) % V))

        def make(device):
            x = torch.empty(N, V, device=device).normal_(-8.0, 2.0)
            x[0::3, V - 1] = 5.0
            return x.bfloat16()

        return self._test(N, V, 0.7, Lazy((N, V), "bfloat16", make), tokens.int())

    def _llm_like(self, N, V, temperature):
        """Closer to a real language model: a Normal(0, 2) background plus one boosted "likely"
        token per row (boost uniform in [0, 16], so entropies range from ~10 nats down to ~0).
        Three rows in four score the likely token, as sampling mostly picks it."""
        r = self._rows(N)
        top = (r * 40503 + 7) % V
        tokens = torch.where(r % 4 == 0, (r * 9973 + 1) % V, top)

        def make(device):
            x = torch.empty(N, V, device=device).normal_(0.0, 2.0)
            boost = torch.empty(N, device=device).uniform_(0.0, 16.0)
            x[torch.arange(N, device=device), top.to(device)] += boost
            return x.bfloat16()

        return self._test(N, V, temperature, Lazy((N, V), "bfloat16", make), tokens.int())

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Checked in float64 NumPy: log_probs [-1.386294, -0.626523, -3.210998],
        # entropy [1.386294, 1.164406, 0.672078].
        tests.append(self.generate_example_test())
        # A one-token vocabulary: probability 1, so log-prob 0 and entropy 0.
        tests.append(self._test(1, 1, 0.7, logits=[[3.5]], tokens=[0]))
        # Two-token vocabulary.
        tests.append(self._test(5, 2, 1.0))
        # Flat rows (all logits of a row equal, including all zeros and large offsets): the
        # distribution is uniform whatever the temperature, so log-prob = -ln V and entropy =
        # ln V = 10.824905 for GPT-2's V = 50,257, which is not a multiple of any block size.
        flat = [0.0, -3.5, 7.25, 100.0, -200.0, 256.0]
        tests.append(
            self._test(
                6,
                50257,
                0.7,
                logits=[[c] * 50257 for c in flat],
                tokens=[0, 50256, 12345, 1, 50000, 777],
            )
        )
        # Temperature at both ends of its range: catches a forgotten temperature, multiplying
        # instead of dividing, and entropy computed from the untempered logits.
        tests.append(self._test(64, 32001, 0.5))
        tests.append(self._test(64, 4096, 2.0))
        # Peaked rows: catches log(softmax(x)) (log 0 = -inf for the background tokens) and an
        # entropy of -sum p * log(p) with p = softmax(x) (0 * -inf = NaN).
        tests.append(self._peaked(64, 32768))
        # Very negative logits: exp(x) underflows to 0 for every x, so a softmax without the
        # max subtraction takes log 0.
        tests.append(
            self._test(32, 10000, 1.0, Uniform((32, 10000), -200.0, -150.0, dtype="bfloat16"))
        )
        # Large positive logits: exp(x) overflows to inf without the max subtraction.
        tests.append(
            self._test(32, 10000, 1.0, Uniform((32, 10000), 90.0, 120.0, dtype="bfloat16"))
        )
        # Increasing rows move the running maximum in every block: catches an online softmax
        # that forgets to rescale one of its running sums when the maximum changes.
        tests.append(self._ramps(16, 65536, 0.7))
        # The row maximum in the last, partial block of an all-negative row: catches tail lanes
        # padded with 0 instead of -inf, and a dropped last block. Tokens 0 and V - 1.
        tests.append(self._tail_max(37, 50257))
        # Long rows: Qwen2's vocabulary, and the largest allowed V.
        tests.append(self._test(4, 151936, 0.6))
        tests.append(self._test(1, 262144, 1.0))
        # Many rows of a tiny vocabulary.
        tests.append(self._test(10000, 3, 1.3, Normal((10000, 3), 0.0, 2.0, dtype="bfloat16")))
        # A realistic batch at a typical sampling temperature.
        tests.append(self._llm_like(512, 32768, 0.7))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._test(4096, 32768, 0.7)
