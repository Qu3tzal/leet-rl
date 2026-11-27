import math
from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, TensorSpec

# Leaf values and value sums are multiples of 1/256, and every partial sum of a node's value
# stays below 2^16 in magnitude, so every partial sum is k / 256 with |k| < 2^24: exactly
# representable in float32. Float addition is then exact whatever the order, and the outputs
# can be compared exactly (see the constraints in challenge.html).
SCALE = 256
EXACT_LIMIT = 2**16


def quantize(x: torch.Tensor) -> torch.Tensor:
    """Rounds to the nearest multiple of 1/256, as float32."""
    return (torch.round(x.double() * SCALE) / SCALE).float()


def random_paths(
    B, D, M, device, branching=16, decay=1.5, sims=None, lengths=None, shared=0, spare_last=False
):
    """B root-to-leaf paths [B, D] (int32, -1 padded) through one implicit search tree.

    Every node has `branching` children and a descent takes child a with probability proportional
    to exp(-decay * a): as in a real search, a few moves get most of the traffic, so the top of
    the tree is shared by many paths and its lower levels are not. The first `shared` moves of
    every path are child 0 (a long common prefix).

    Path lengths (nodes per path, 1..D): `lengths` = (lo, hi) draws them uniformly, "cycle" gives
    path b the length 1 + b % D; by default a node has children (the path continues below it) if
    its expected visit count sims * P(node) is at least 1, so a path stops at the first node that
    has none yet, or at depth D - 1.

    The nodes reached get distinct random indices in [1, M), or [1, M - 1) with `spare_last`;
    the root is node 0."""
    logp = torch.log_softmax(-decay * torch.arange(branching, device=device).double(), 0)
    moves = torch.multinomial(logp.exp(), B * D, replacement=True).view(B, D)  # column 0 unused
    moves[:, :shared] = 0
    if lengths is None and D == 1:
        lengths = torch.ones(B, dtype=torch.int64, device=device)
    elif lengths is None:
        # log_p[:, j] = log P(node at depth j + 1), the sum of the log-probabilities of its moves.
        log_p = logp[moves[:, 1:]].cumsum(1)
        has_children = log_p >= -math.log(M if sims is None else sims)
        # The root has children; the path goes on below depth k (1 <= k <= D - 2) while every
        # node at depths 1..k has children.
        lengths = 2 + has_children[:, : D - 2].int().cumprod(1).sum(1)
    elif lengths == "cycle":
        lengths = 1 + torch.arange(B, device=device) % D
    else:
        lengths = torch.randint(lengths[0], lengths[1] + 1, (B,), device=device)

    # Name the nodes level by level: the node reached from parent p by move a is the pair
    # (p, a), and torch.unique numbers the distinct pairs of each level.
    ids = torch.full((B, D), -1, dtype=torch.int64, device=device)
    ids[:, 0] = 0
    current = torch.zeros(B, dtype=torch.int64, device=device)
    count = 1
    for k in range(1, D):
        rows = torch.nonzero(lengths > k).squeeze(1)
        if rows.numel() == 0:
            break
        pairs, new = torch.unique(current[rows] * branching + moves[rows, k], return_inverse=True)
        current[rows] = count + new
        ids[rows, k] = count + new
        count += pairs.numel()
    top = M - 1 if spare_last else M
    assert count <= top, f"test bug: the paths reach {count} nodes, M = {M}"
    root = torch.zeros(1, dtype=torch.int64, device=device)
    names = torch.cat([root, 1 + torch.randperm(top - 1, device=device)])
    return torch.where(ids >= 0, names[ids.clamp(min=0)], -1).to(torch.int32)


def random_values(B, device, kind="net"):
    """Leaf values [B], multiples of 1/256 in [-1, 1]."""
    if kind == "uniform":
        return torch.randint(-SCALE, SCALE + 1, (B,), device=device).float() / SCALE
    if kind == "net":
        # A value network's tanh output, or for 10% of the leaves a game result in {-1, 0, 1}.
        v = quantize(torch.tanh(0.5 * torch.randn(B, device=device)))
        result = torch.randint(-1, 2, (B,), device=device).float()
        return torch.where(torch.rand(B, device=device) < 0.1, result, v)
    if kind == "negative":
        return -torch.randint(1, SCALE + 1, (B,), device=device).float() / SCALE
    assert kind == "zeros"
    return torch.zeros(B, device=device)


def random_stats(M, device, max_visits=1000):
    """Statistics left by earlier simulations: N visits and a value sum W with |W| <= N."""
    visits = torch.randint(0, max_visits + 1, (M,), device=device, dtype=torch.int32)
    mean = torch.empty(M, device=device).uniform_(-1.0, 1.0)
    return {"visit_counts": visits, "value_sums": quantize(visits * mean)}


class _Part(TensorSpec):
    """One input of a test whose inputs are drawn jointly. `draw(device)` creates all of them on
    its first call, which happens when the runner materializes the test, after it has seeded the
    RNG for that test."""

    def __init__(self, draw, name, shape, dtype):
        super().__init__(shape, dtype)
        self.draw, self.name = draw, name

    def materialize(self, device):
        return self.draw(device)[self.name]


INPUTS = {
    "visit_counts": "int32",
    "value_sums": "float32",
    "paths": "int32",
    "leaf_values": "float32",
}


def check_exact(t):
    """Asserts the constraints that make every float32 partial sum exact."""
    v, w = t["leaf_values"].double(), t["value_sums"].double()
    for x in (v, w):
        assert torch.equal(x * SCALE, torch.round(x * SCALE)), "test bug: not a multiple of 1/256"
    assert float(v.abs().max()) <= 1.0, "test bug: leaf value outside [-1, 1]"
    # A node's partial sums are bounded by its |W| plus the |v| of every path, a fortiori of the
    # paths through it.
    assert float(v.abs().sum() + w.abs().max()) < EXACT_LIMIT, "test bug: sums may be inexact"


class Challenge(ChallengeBase):
    name = "MCTS Value Backup"
    tags = ["MCTS"]
    # Both outputs are compared exactly. Visit counts are integers; value sums are exact in
    # float32 by construction (see SCALE above), so every summation order, with or without
    # pre-aggregation, gives the same bits as the float64 reference.
    atol = 0
    rtol = 0

    def reference_impl(
        self,
        visit_counts: torch.Tensor,
        value_sums: torch.Tensor,
        paths: torch.Tensor,
        leaf_values: torch.Tensor,
        M: int,
        B: int,
        D: int,
    ):
        assert visit_counts.shape == value_sums.shape == (M,)
        assert paths.shape == (B, D) and leaf_values.shape == (B,)
        assert visit_counts.dtype == paths.dtype == torch.int32
        assert value_sums.dtype == leaf_values.dtype == torch.float32

        leaf = (paths >= 0).sum(dim=1)  # number of nodes on each path...
        leaf -= 1  # ...so the column of its leaf, L_b
        v = leaf_values.double()
        w = value_sums.double()
        # Walk down the tree one level at a time: column k holds the depth-k node of every
        # simulation that reached depth k. index_add_ accumulates repeated indices.
        for k in range(D):
            rows = torch.nonzero(paths[:, k] >= 0).squeeze(1)
            nodes = paths[rows, k].long()
            # The leaf value is from the point of view of the player who moved into the leaf; a
            # node k levels above it was moved into by the same player iff L_b - k is even.
            sign = 1.0 - 2.0 * ((leaf[rows] - k) % 2).double()
            w.index_add_(0, nodes, sign * v[rows])
            visit_counts.index_add_(0, nodes, torch.ones_like(rows, dtype=torch.int32))
        value_sums.copy_(w)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "visit_counts": ("int32*", "inout"),
            "value_sums": ("float32*", "inout"),
            "paths": ("int32*", "in"),
            "leaf_values": ("float32*", "in"),
            "M": ("int", "in"),
            "B": ("int", "in"),
            "D": ("int", "in"),
        }

    # ------------------------------------------------------------ tests
    def _given(self, paths, leaf_values, visit_counts, value_sums):
        def given(x, dtype=torch.float32):
            return torch.tensor(x, device=self.device, dtype=dtype)

        test = {
            "visit_counts": given(visit_counts, torch.int32),
            "value_sums": given(value_sums),
            "paths": given(paths, torch.int32),
            "leaf_values": given(leaf_values),
            "M": len(visit_counts),
            "B": len(paths),
            "D": len(paths[0]),
        }
        check_exact(test)
        return test

    def _drawn(self, B, D, M, make):
        """A test whose inputs `make(device)` draws together, lazily (see _Part)."""
        cache = {}

        def draw(device):
            if not cache:
                cache.update(make(device))
                check_exact(cache)
            return cache

        shapes = {"visit_counts": (M,), "value_sums": (M,), "paths": (B, D), "leaf_values": (B,)}
        test = {name: _Part(draw, name, shapes[name], dtype) for name, dtype in INPUTS.items()}
        test.update({"M": M, "B": B, "D": D})
        return test

    def _search(self, B, D, M, values="net", max_visits=1000, **tree):
        """B simulations through one random search tree (see random_paths), with leaf values of
        the given kind and random statistics from earlier simulations."""

        def make(device):
            return {
                "paths": random_paths(B, D, M, device, **tree),
                "leaf_values": random_values(B, device, values),
                **random_stats(M, device, max_visits),
            }

        return self._drawn(B, D, M, make)

    def _duplicates(self, B, D, M, length):
        """B copies of one path of `length` nodes (as when virtual loss fails to spread a batch),
        with different leaf values."""

        def make(device):
            path = random_paths(1, D, M, device, lengths=(length, length))
            return {
                "paths": path.expand(B, D).contiguous(),
                "leaf_values": random_values(B, device, "uniform"),
                **random_stats(M, device),
            }

        return self._drawn(B, D, M, make)

    def _aligned_root(self, B, M, start):
        """Short paths whose leaf values all add +1 to the root: v = (-1)^L_b. The root ends at
        start + B, close to the 2^16 exactness limit."""

        def make(device):
            paths = random_paths(B, 2, M, device, branching=M - 1, decay=0.0, lengths=(1, 2))
            leaf = (paths >= 0).sum(1) - 1
            stats = random_stats(M, device)
            stats["value_sums"][0] = start
            return {"paths": paths, "leaf_values": 1.0 - 2.0 * (leaf % 2).float(), **stats}

        return self._drawn(B, 2, M, make)

    def generate_example_test(self) -> Dict[str, Any]:
        # The tree: 0 -> {1, 2}, 1 -> {3, 4}, 3 -> {5, 6}. Node 2 is terminal, 4 and 5 are new.
        return self._given(
            paths=[[0, 1, 3, 5], [0, 1, 4, -1], [0, 2, -1, -1], [0, 1, 3, 5]],
            leaf_values=[0.5, -0.25, 1.0, 0.5],
            visit_counts=[7, 3, 3, 2, 0, 0, 1],
            value_sums=[-1.5, -0.75, 3.0, 0.25, 0.0, 0.0, -0.5],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example (and an independent float64 NumPy script): visit_counts
        # [11, 6, 4, 4, 1, 2, 1], value_sums [-3.75, 0.5, 4.0, -0.75, -0.25, 1.0, -0.5].
        tests.append(self.generate_example_test())
        # One node, one simulation that stops at the root: the root is the leaf, sign +1.
        tests.append(self._given([[0]], [-0.75], [3], [1.5]))
        # One full-length path (no -1 at all, leaf in the last column D - 1): catches finding
        # the leaf as "the column before the first -1", and wrong alternation along 48 levels.
        tests.append(self._search(1, 48, 64, lengths=(48, 48), values="uniform"))
        # Thousands of simulations that all stop at the root (D = 1): one node takes every
        # update, the extreme case of atomic contention.
        tests.append(self._search(3000, 1, 1, values="uniform"))
        # 1,024 identical paths: every node of the path is updated 1,024 times. Catches
        # non-accumulating scatters (`value_sums[nodes] += v` keeps one update per index) and
        # counting a node once per batch instead of once per path.
        tests.append(self._duplicates(1024, 16, 50, length=13))
        # Every padding length: path b has 1 + b % 64 nodes, including full-length paths.
        # Catches signs measured from the padded end (D - 1 - k) or from the root ((-1)^k),
        # and an off-by-one leaf column.
        tests.append(self._search(4 * 64, 64, 20_000, lengths="cycle", values="uniform"))
        # All paths share their first 40 nodes, then split with lengths 41..48: deep nodes
        # under heavy contention, reached by paths of both leaf parities (so pre-aggregating
        # the leaf values of a node before applying one common sign is wrong).
        tests.append(self._search(2000, 48, 20_000, shared=40, lengths=(41, 48), branching=4))
        # Node M - 1 is on no path but most paths are padded: -1 must not wrap around to the
        # last node, as Python, PyTorch and JAX indexing does. (At most 1 + 16 + 256 + 3 * 500
        # nodes are reached.)
        tests.append(self._search(500, 12, 2000, lengths=(1, 6), spare_last=True))
        # Zero leaf values: the value sums must not change, but every visit counts.
        tests.append(self._search(1000, 24, 30_000, values="zeros"))
        # A tiny tree (3 children per node, at most 1,093 nodes in 7 levels), so every node of
        # every path collides with many others, with all-negative leaf values.
        tests.append(
            self._search(8192, 10, 2000, branching=3, decay=0.3, lengths=(1, 7), values="negative")
        )
        # Leaf values that all add +1 to the root: its value sum ends at 65,000, close to the
        # exactness limit (and its count passes 2^15).
        tests.append(self._aligned_root(60_000, 64, start=5000.0))
        # Block tails: just over one warp, and odd shapes everywhere. A fresh tree (all
        # statistics 0) in the second one.
        tests.append(self._search(33, 5, 131, lengths=(1, 5), values="uniform"))
        tests.append(self._search(1000, 37, 40_009, sims=4000, max_visits=0))
        # A realistic batch: 16,384 simulations in a tree of 262,144 nodes.
        tests.append(self._search(16_384, 48, 262_144))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._search(131_072, 48, 2_097_152)
