import math
from typing import Any, Dict, List, Optional

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec


def puct_scores(visit_counts, value_sums, priors, legal, fpu_values, c_puct):
    """The PUCT score of every child in float64, with -inf for illegal actions."""
    n = visit_counts.double()
    parent = n.sum(dim=1, keepdim=True)  # a float64 sum of integers below 2^53 is exact
    fpu = fpu_values.double()[:, None]
    q = torch.where(visit_counts > 0, value_sums.double() / n.clamp(min=1), fpu)
    u = c_puct * priors.double() * parent.sqrt() / (1 + n)
    return torch.where(legal != 0, q + u, -math.inf)


class _Drawn(TensorSpec):
    """One input of a test whose inputs are drawn jointly (visit counts, value sums and the legal
    mask must agree with each other). `draw(device)` creates all of them on its first call, which
    happens when the runner materializes the test, after it has seeded the RNG for that test."""

    def __init__(self, draw, name, shape, dtype):
        super().__init__(shape, dtype)
        self.draw, self.name = draw, name

    def materialize(self, device):
        return self.draw(device)[self.name]


INPUTS = {
    "visit_counts": "int32",
    "value_sums": "float32",
    "priors": "float32",
    "legal": "uint8",
    "fpu_values": "float32",
}


class Challenge(ChallengeBase):
    name = "Batched PUCT Selection"
    tags = ["MCTS"]
    # The output is an index, so `check` below does not compare it exactly: it accepts any legal
    # action whose float64 score is within SCORE_RTOL * (1 + |best|) of the best legal score.
    # A float32 score Q + U carries a few ulps of error in |Q| + |U| (a division for Q; sqrt, two
    # multiplies and a division for U; one add): at most ~5e-7 * (|Q| + |U|), even with
    # approximate sqrt and division. Both compared scores have |Q| <= 1 and |U| <= 1 + |best|, so
    # their combined error is below 2e-6 * (1 + |best|): 1e-5 leaves a 5x margin while staying far
    # below the score gaps a wrong formula produces.
    SCORE_RTOL = 1e-5

    def reference_impl(
        self,
        visit_counts: torch.Tensor,
        value_sums: torch.Tensor,
        priors: torch.Tensor,
        legal: torch.Tensor,
        fpu_values: torch.Tensor,
        actions: torch.Tensor,
        c_puct: float,
        B: int,
        A: int,
    ):
        for t in (visit_counts, value_sums, priors, legal):
            assert t.shape == (B, A)
        assert fpu_values.shape == actions.shape == (B,)
        assert visit_counts.dtype == actions.dtype == torch.int32
        assert value_sums.dtype == priors.dtype == fpu_values.dtype == torch.float32
        assert legal.dtype == torch.uint8

        scores = puct_scores(visit_counts, value_sums, priors, legal, fpu_values, c_puct)
        actions.copy_(scores.argmax(dim=1))  # torch.argmax returns the first maximal index

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "visit_counts": ("int32*", "in"),
            "value_sums": ("float32*", "in"),
            "priors": ("float32*", "in"),
            "legal": ("uint8*", "in"),
            "fpu_values": ("float32*", "in"),
            "actions": ("int32*", "out"),
            "c_puct": ("float", "in"),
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
        rows = torch.nonzero(a != e.long()).flatten()
        if rows.numel() == 0:
            return None

        # Some rows differ from the reference: recompute those rows' scores in float64.
        B, A = test["B"], test["A"]
        picked = a[rows]
        out_of_range = (picked < 0) | (picked >= A)
        picked = picked.clamp(0, A - 1)
        inputs = [test[name][rows] for name in INPUTS]
        scores = puct_scores(*inputs, test["c_puct"])
        best_action = e.long()[rows]
        best = scores.gather(1, best_action[:, None]).squeeze(1)
        score = scores.gather(1, picked[:, None]).squeeze(1)
        illegal = test["legal"][rows].gather(1, picked[:, None]).squeeze(1) == 0
        worse = score < best - self.SCORE_RTOL * (1 + best.abs())
        # The lowest index wins ties, but only ties that every float32 implementation reproduces
        # bit for bit are enforced: children with identical statistics, or unvisited children
        # when the exploration term is exactly 0 (parent count 0 or c_puct = 0). Equal scores
        # from different statistics (Q = 5/5 and 41/41 are both exactly 1) are not: approximate
        # or reciprocal division may split them by an ulp, and either answer is then accepted.
        n, w, p = inputs[:3]
        n_picked, w_picked, p_picked = (x.gather(1, picked[:, None]) for x in (n, w, p))
        no_explore = (test["c_puct"] * n.sum(dim=1, keepdim=True)) == 0
        identical = (
            (n == n_picked) & ((n_picked == 0) | (w == w_picked)) & ((p == p_picked) | no_explore)
        )
        lower = torch.arange(A, device=scores.device)[None, :] < picked[:, None]
        tied = (scores == score[:, None]) & identical & lower
        lower_tie = tied.any(dim=1)
        bad = out_of_range | illegal | worse | lower_tie
        if not bad.any():
            return None

        i = int(torch.nonzero(bad)[0])
        row, choice = int(rows[i]), int(a[rows[i]])
        where = f"{int(bad.sum()):,} of {B:,} rows are wrong. First at row {row}: got {choice}"
        if out_of_range[i]:
            return f"actions: {where}, which is not in [0, {A})"
        if illegal[i]:
            return f"actions: {where}, which is illegal"
        best_text = f"expected action {int(best_action[i])} (score {best[i].item():.7g})"
        if worse[i]:
            return f"actions: {where} (score {score[i].item():.7g}), {best_text}"
        tie = int(torch.nonzero(tied[i])[0])
        return (
            f"actions: {where} (score {score[i].item():.7g}), but action {tie} ties with it "
            "exactly and the lowest index wins ties"
        )

    # ------------------------------------------------------------ tests
    def _given(self, c_puct, visit_counts, value_sums, priors, legal, fpu_values):
        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        B, A = len(visit_counts), len(visit_counts[0])
        return {
            "visit_counts": given(visit_counts, torch.int32),
            "value_sums": given(value_sums),
            "priors": given(priors),
            "legal": given(legal, torch.uint8),
            "fpu_values": given(fpu_values),
            "actions": Empty((B,), "int32"),
            "c_puct": c_puct,
            "B": B,
            "A": A,
        }

    def _drawn(self, B, A, c_puct, make):
        """A test whose inputs `make(device)` draws together, lazily (see _Drawn)."""
        cache = {}

        def draw(device):
            if not cache:
                cache.update(make(device))
            return cache

        test = {name: _Drawn(draw, name, (B, A), dtype) for name, dtype in INPUTS.items()}
        test["fpu_values"].shape = (B,)
        test.update({"actions": Empty((B,), "int32"), "c_puct": c_puct, "B": B, "A": A})
        return test

    def _search(
        self,
        B,
        A,
        c_puct=1.25,
        p_legal=0.8,
        min_visits=1,
        max_visits=1600,
        p_fresh=0.1,
        value_range=(-1.0, 1.0),
        fpu_range=(-1.0, 1.0),
        p_draw=0.0,
    ):
        """Nodes as a real search leaves them: raw network priors, each node's visits spread
        over a few children the prior likes (most children unvisited, a few with many visits),
        a fraction of fresh nodes with no visits at all, and values in [-1, 1]. With p_draw > 0,
        that fraction of children has a mean value of exactly 0 (every playout through them was
        a draw), so visited children can have W = 0."""

        def make(device):
            logits = 2.5 * torch.randn(B, A, device=device)
            legal = torch.rand(B, A, device=device) < p_legal
            # At least one legal action per row.
            legal[torch.arange(B, device=device), torch.randint(0, A, (B,), device=device)] = True
            # Total visits per node: log-uniform in [min_visits, max_visits], or 0 for fresh nodes.
            u = torch.rand(B, 1, device=device)
            total = torch.exp(math.log(min_visits) + u * math.log(max_visits / min_visits)).floor()
            total[torch.rand(B, 1, device=device) < p_fresh] = 0
            # Search concentrates visits on the moves the prior likes, more sharply than the prior.
            share = torch.softmax(2 * logits + torch.randn_like(logits), dim=1) * legal
            share /= share.sum(dim=1, keepdim=True).clamp(min=1e-30)
            visits = (total * share).floor().int()
            level = torch.empty(B, 1, device=device).uniform_(*value_range)
            mean_value = (level + 0.25 * torch.randn(B, A, device=device)).clamp(-1, 1)
            if p_draw:  # drawn only when asked, so the other tests' inputs are unchanged
                mean_value[torch.rand(B, A, device=device) < p_draw] = 0.0
            return {
                "visit_counts": visits,
                "value_sums": visits * mean_value,  # 0 wherever there are no visits
                "priors": torch.softmax(logits, dim=1),  # raw: illegal actions keep their mass
                "legal": legal.to(torch.uint8),
                "fpu_values": torch.empty(B, device=device).uniform_(*fpu_range),
            }

        return self._drawn(B, A, c_puct, make)

    def _illegal_best(self, B, A):
        """Legal children are all visited and losing (Q about -0.9, every legal score below
        -0.7); illegal children are unvisited and hold most of the prior, so their unmasked score
        (FPU -0.5 plus a large exploration bonus) is far higher, and positive."""

        def make(device):
            legal = torch.rand(B, A, device=device) < 0.5
            legal[torch.arange(B, device=device), torch.randint(0, A, (B,), device=device)] = True
            priors = torch.where(
                legal,
                torch.empty(B, A, device=device).uniform_(0.0, 0.05),
                torch.empty(B, A, device=device).uniform_(0.5, 1.0),
            )
            visits = torch.randint(1, 20, (B, A), device=device, dtype=torch.int32) * legal
            mean_value = torch.empty(B, A, device=device).uniform_(-1.0, -0.8)
            return {
                "visit_counts": visits,
                "value_sums": visits * mean_value,
                "priors": priors,
                "legal": legal.to(torch.uint8),
                "fpu_values": torch.full((B,), -0.5, device=device),
            }

        return self._drawn(B, A, 0.1, make)

    def _duplicated_best(self, B, A):
        """Each row's best child appears twice, at two random positions i < j, with identical
        statistics (20 visits, Q = 0.95, prior 0.3), so their scores tie exactly and i must win.
        The other children have Q <= 0.3 and small priors, so the pair is always the best."""

        def make(device):
            visits = torch.randint(0, 6, (B, A), device=device, dtype=torch.int32)
            mean_value = torch.empty(B, A, device=device).uniform_(-1.0, 0.3)
            priors = torch.full((B, A), 0.4 / (A - 2), device=device)
            pair = torch.rand(B, A, device=device).topk(2, dim=1).indices
            visits.scatter_(1, pair, 20)
            mean_value.scatter_(1, pair, 0.95)
            priors.scatter_(1, pair, 0.3)
            return {
                "visit_counts": visits,
                "value_sums": visits * mean_value,
                "priors": priors,
                "legal": torch.ones(B, A, device=device, dtype=torch.uint8),
                "fpu_values": torch.empty(B, device=device).uniform_(-1.0, 0.0),
            }

        return self._drawn(B, A, 1.25, make)

    def generate_example_test(self) -> Dict[str, Any]:
        return self._given(
            1.0,
            visit_counts=[[4, 0, 3, 2], [1, 2, 0, 1], [0, 0, 0, 0]],
            value_sums=[[2.0, 0.0, 2.4, -1.0], [0.5, -1.0, 0.0, 0.2], [0.0, 0.0, 0.0, 0.0]],
            priors=[[0.4, 0.3, 0.2, 0.1], [0.1, 0.1, 0.7, 0.1], [0.1, 0.2, 0.6, 0.1]],
            legal=[[1, 1, 1, 1], [1, 1, 0, 1], [0, 1, 1, 1]],
            fpu_values=[0.0, -0.2, 0.3],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example (scores [0.74, 0.9, 0.95, -0.4], [0.6, -0.4333, illegal 1.2, 0.3]
        # and [-, 0.3, 0.3, 0.3]: actions [2, 0, 1]).
        tests.append(self.generate_example_test())
        # A single node with a single action.
        tests.append(self._given(1.25, [[5]], [[-2.5]], [[1.0]], [[1]], [0.0]))
        # All-zero inputs: every score is 0, so each row picks its lowest legal index (expected
        # [0, 5, 1, 2]). Catches "last maximum wins" tie-breaking and masks read at wrong offsets.
        tests.append(
            self._given(
                1.25,
                visit_counts=[[0] * 6] * 4,
                value_sums=[[0.0] * 6] * 4,
                priors=[[0.0] * 6] * 4,
                legal=[[1] * 6, [0, 0, 0, 0, 0, 1], [0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 1, 1]],
                fpu_values=[0.0] * 4,
            )
        )
        # Fresh nodes (no visits anywhere): the parent count is 0, so the exploration term
        # vanishes, every legal score equals the FPU value and the lowest legal index wins. Catches
        # counting the node itself (1 + sum, as mctx does), sqrt(max(N, 1)), "last maximum wins",
        # and sqrt computed as N * rsqrt(N) (NaN at 0).
        tests.append(self._search(257, 362, p_legal=0.3, p_fresh=1.0))
        # One legal action per row, which is rarely the best-scoring child: masks must be applied.
        tests.append(self._search(300, 50, p_legal=0.0))
        # Illegal children hold the best score: catches a missing mask, masking only the priors
        # (an unvisited illegal child still scores the FPU value), and masking by multiplying the
        # score by `legal` or filling 0 (every legal score is negative).
        tests.append(self._illegal_best(512, 64))
        # c_puct = 0 is pure exploitation (argmax of Q). Whenever the FPU value beats every
        # visited child, all unvisited legal children tie and the lowest one must win.
        tests.append(self._search(1000, 100, c_puct=0.0))
        # Exact ties between visited children (parent count > 0): the lower index must win.
        tests.append(self._duplicated_best(1024, 32))
        # Very small visit counts, where the parent-count convention (sum vs 1 + sum), a missing
        # sqrt or a 1 / N instead of 1 / (1 + N) changes the argmax in many rows.
        tests.append(self._search(2048, 8, c_puct=2.0, max_visits=6, p_fresh=0.2))
        # Losing positions: values and FPU all negative (FPU = -1 is "unvisited counts as a loss").
        tests.append(self._search(512, 81, value_range=(-1.0, -0.5), fpu_range=(-1.0, -1.0)))
        # Drawish positions (chess): half of the visited children drew every playout, so W = 0
        # with N > 0 and Q = W / N = 0, which here beats the FPU value. Catches detecting
        # unvisited children by W == 0 instead of N == 0.
        tests.append(self._search(1024, 40, p_draw=0.5, fpu_range=(-1.0, -0.5)))
        # Block tails: just over one warp, a large non-power-of-two width, and chess (4,672
        # actions). The large c_puct makes exploration dominate.
        tests.append(self._search(999, 33, c_puct=8.0))
        tests.append(self._search(77, 1000, c_puct=2.5, p_legal=0.6))
        tests.append(self._search(16, 4672, p_legal=0.01, max_visits=800))
        # Long searches: parent counts up to 10^6.
        tests.append(self._search(64, 362, min_visits=100_000, max_visits=1_000_000, p_fresh=0.0))
        # Realistic batches: Atari (18 actions, as in MuZero/mctx) and Go (362 actions).
        tests.append(self._search(8192, 18, max_visits=200))
        tests.append(self._search(4096, 362))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._search(65536, 362)
