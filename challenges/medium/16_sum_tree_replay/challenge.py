from typing import Any, Dict, List

import torch

from core.challenge_base import ChallengeBase, Empty, TensorSpec

MAX_PRIORITY = 1000


def _build_tree(leaves: torch.Tensor) -> torch.Tensor:
    """The heap-layout sum-tree [2C] over `leaves` [C] (int32): leaves at [C, 2C), node i the sum of
    nodes 2i and 2i + 1, tree[0] unused and 0. Used to build consistent input trees."""
    C = leaves.numel()
    tree = torch.zeros(2 * C, dtype=torch.int32, device=leaves.device)
    tree[C:] = leaves
    width = C // 2
    while width >= 1:
        tree[width : 2 * width] = tree[2 * width : 4 * width].view(width, 2).sum(1)
        width //= 2
    return tree


class _RandomInstance:
    """A random but consistent instance. The tree, the updates and the targets must be drawn
    together (targets lie below the root *after* the updates), so all four tensors are built on the
    first materialization, with the RNG that the runner seeds before each test."""

    def __init__(self, C, U, B, **options):
        self.C, self.U, self.B, self.options = C, U, B, options
        self.tensors = None

    def get(self, key, device):
        if self.tensors is None:
            self.tensors = self._build(device, **self.options)
        return self.tensors[key]

    def _build(
        self,
        device,
        fill=None,
        p_zero=0.0,
        low=0,
        high=MAX_PRIORITY,
        insert=0,
        head=None,
        insert_priority=MAX_PRIORITY,
        new_low=0,
        new_high=MAX_PRIORITY,
        targets="uniform",
    ):
        C, U, B = self.C, self.U, self.B

        def randint(lo, hi, n):  # integers in [lo, hi]
            return torch.randint(lo, hi + 1, (n,), device=device, dtype=torch.int32)

        # Slots [fill, C) have never been written (priority 0); written ones may also be 0.
        fill = C if fill is None else fill
        leaves = randint(low, high, C)
        leaves[torch.rand(C, device=device) < p_zero] = 0
        leaves[fill:] = 0
        tree = _build_tree(leaves)

        # The first `insert` updates are new transitions, written at consecutive slots from the
        # write head (wrapping around) with `insert_priority` (PER uses the maximal priority). The
        # others re-prioritize distinct random slots outside that block.
        if head is None:
            head = fill % C if fill < C else int(torch.randint(0, C, ()))
        others = torch.randperm(C - insert, device=device)[: U - insert] + insert
        slots = (head + torch.cat([torch.arange(insert, device=device), others])) % C
        update_indices = slots.to(torch.int32)
        new_priorities = torch.cat(
            [
                torch.full((insert,), insert_priority, device=device, dtype=torch.int32),
                randint(new_low, new_high, U - insert),
            ]
        )

        after = leaves.long()
        after[update_indices.long()] = new_priorities.long()
        total = int(after.sum())
        assert total >= 1, "test bug: the updated tree must hold some priority"
        if targets == "uniform":
            t = torch.randint(0, total, (B,), device=device)
        elif targets == "stratified":
            # PER's sampler: split [0, total) into B equal segments and draw one target in each.
            j = torch.arange(B, device=device)
            lo, hi = j * total // B, (j + 1) * total // B
            t = lo + (torch.rand(B, device=device, dtype=torch.float64) * (hi - lo)).long()
            t = torch.minimum(t, torch.maximum(hi - 1, lo))
        else:  # "boundary": exactly on inclusive prefix sums S_j, or one below.
            prefix = after.cumsum(0)
            j = torch.randint(0, C, (B,), device=device)
            t = prefix[j] - torch.randint(0, 2, (B,), device=device)
            t = t.clamp(0, total - 1)
        return {
            "tree": tree,
            "update_indices": update_indices,
            "new_priorities": new_priorities,
            "targets": t.to(torch.int32),
        }


class _Part(TensorSpec):
    """One tensor of a _RandomInstance."""

    def __init__(self, instance, key, shape):
        super().__init__(shape, "int32")
        self.instance, self.key = instance, key

    def materialize(self, device):
        return self.instance.get(self.key, device)


class Challenge(ChallengeBase):
    name = "Sum-Tree Prioritized Replay"
    tags = ["DQN", "Replay"]
    # Priorities are integers and every sum stays below 2^31, so the tree and the sampled slots are
    # exact: both outputs are compared exactly.
    atol = 0
    rtol = 0

    def reference_impl(
        self,
        tree: torch.Tensor,
        update_indices: torch.Tensor,
        new_priorities: torch.Tensor,
        targets: torch.Tensor,
        indices: torch.Tensor,
        C: int,
        U: int,
        B: int,
    ):
        assert C >= 1 and C & (C - 1) == 0, "C must be a power of two"
        assert tree.shape == (2 * C,)
        assert update_indices.shape == new_priorities.shape == (U,)
        assert targets.shape == indices.shape == (B,)
        for t in (tree, update_indices, new_priorities, targets, indices):
            assert t.dtype == torch.int32

        # 1. Write the new priorities into the leaves.
        tree[C + update_indices.long()] = new_priorities
        # 2. Rebuild every internal node from its two children, bottom level first:
        #    O(C) work and log2(C) levels, whatever the number of updates.
        width = C // 2
        while width >= 1:
            children = tree[2 * width : 4 * width].view(width, 2)
            tree[width : 2 * width] = children[:, 0] + children[:, 1]
            width //= 2
        # 3. Descend from the root, all targets at once, one level per iteration: go left if the
        #    remaining target is below the left child's sum, else subtract it and go right.
        assert int(targets.min()) >= 0 and int(targets.max()) < int(tree[1]), "test bug"
        node = torch.ones(B, dtype=torch.int64, device=tree.device)
        t = targets.long()
        for _ in range(C.bit_length() - 1):
            left = tree[2 * node].long()
            go_right = t >= left
            t = t - left * go_right
            node = 2 * node + go_right
        indices.copy_(node - C)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "tree": ("int32*", "inout"),
            "update_indices": ("int32*", "in"),
            "new_priorities": ("int32*", "in"),
            "targets": ("int32*", "in"),
            "indices": ("int32*", "out"),
            "C": ("int", "in"),
            "U": ("int", "in"),
            "B": ("int", "in"),
        }

    def _given(self, leaves, update_indices, new_priorities, targets):
        """A test from explicit values (the tree is built from `leaves`)."""

        def given(x):
            return torch.tensor(x, device=self.device, dtype=torch.int32).reshape(-1)

        C, U, B = len(leaves), len(update_indices), len(targets)
        return {
            "tree": _build_tree(given(leaves)),
            "update_indices": given(update_indices),
            "new_priorities": given(new_priorities),
            "targets": given(targets),
            "indices": Empty((B,), "int32"),
            "C": C,
            "U": U,
            "B": B,
        }

    def _random(self, C, U, B, **options):
        """A random test; see _RandomInstance._build for the options."""
        instance = _RandomInstance(C, U, B, **options)
        return {
            "tree": _Part(instance, "tree", (2 * C,)),
            "update_indices": _Part(instance, "update_indices", (U,)),
            "new_priorities": _Part(instance, "new_priorities", (U,)),
            "targets": _Part(instance, "targets", (B,)),
            "indices": Empty((B,), "int32"),
            "C": C,
            "U": U,
            "B": B,
        }

    def generate_example_test(self) -> Dict[str, Any]:
        # Capacity 8 holding 6 transitions (slots 6 and 7 never written). Slots 0 and 1 (siblings)
        # are re-prioritized, slot 1 down to 0, and a new transition is written at slot 6.
        return self._given(
            leaves=[3, 1, 4, 1, 5, 9, 0, 0],
            update_indices=[1, 6, 0],
            new_priorities=[0, 7, 2],
            targets=[0, 2, 6, 11, 21, 27],
        )

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []
        # Hand-checked example, confirmed by a separate float64 NumPy script: tree becomes
        # [0, 28, 7, 21, 2, 5, 14, 7, 2, 0, 4, 1, 5, 9, 7, 0] and indices [0, 2, 3, 4, 6, 6].
        # Targets 2, 6 and 21 sit exactly on prefix-sum boundaries, and 2 must skip the zero slot 1.
        tests.append(self.generate_example_test())
        # C = 1: the root is the only leaf, there is nothing to descend, and tree[0] must stay 0
        # (catches an ancestor loop that runs once too often and adds into tree[0]).
        tests.append(self._given([4], [0], [5], [0, 2, 4]))
        # C = 1 and U = 0: no update at all (catches launching a kernel over an empty grid).
        tests.append(self._given([7], [], [], [0, 6, 3]))
        # C = 2, both siblings updated so the root changes; every target of the new total, which
        # crosses the boundary between the two leaves (answers [0, 1, 1, 1]).
        tests.append(self._given([4, 0], [1, 0], [3, 1], [0, 1, 2, 3]))
        # An empty buffer receives its first transition: one positive leaf among 1,024 zeros, and
        # zero-priority updates (delta 0). Every target must land on slot 777.
        tests.append(self._given([0] * 1024, [3, 777, 1000], [0, 5, 0], [0, 1, 2, 3, 4, 4, 0, 2]))
        # U = 0 on a bigger tree: sampling only, and the tree must come back unchanged.
        tests.append(self._random(1024, 0, 300))
        # Targets exactly on inclusive prefix sums S_j (or S_j - 1), with 30% zero leaves: catches
        # `t <= left` instead of `t < left`, searchsorted with the wrong side, and sampling a
        # zero-priority slot.
        tests.append(self._random(4096, 500, 4096, p_zero=0.3, targets="boundary"))
        # A partially filled buffer: slots [3000, 8192) never written, new transitions written at
        # the write head 3000, more updates elsewhere; targets near the boundaries again.
        tests.append(self._random(8192, 1200, 2048, fill=3000, insert=200, targets="boundary"))
        # Every leaf rewritten (U = C), in random order: all ancestors are shared, so a non-atomic
        # read-modify-write propagation loses updates. Initial priorities are 0 or 1,000 only.
        tests.append(self._random(2048, 2048, 1500, p_zero=0.5, low=MAX_PRIORITY))
        # 8,192 consecutive slots written from a write head that wraps around the end of the buffer:
        # siblings and cousins at every level of the tree share ancestors.
        tests.append(self._random(1 << 16, 8192, 4096, insert=8192, head=(1 << 16) - 3000))
        # Updates that halve the root: the whole left half of the leaves drops to priority 0. The
        # targets, drawn from the new total, catch sampling the stale (pre-update) tree.
        tests.append(self._random(4096, 2048, 2048, insert=2048, head=0, insert_priority=0))
        # Non-power-of-two U and B leave partial blocks (tails) in both phases.
        tests.append(self._random(4096, 777, 1000))
        # The largest tree, every priority 1,000: the root is 1,048,576,000, close to the int32
        # limit. Catches converting targets or prefix sums to float32 (exact only up to 2^24).
        tests.append(self._random(1 << 20, 1024, 4096, low=MAX_PRIORITY, new_low=MAX_PRIORITY))
        # A realistic PER step: 2^17 slots, a batch of new transitions plus re-prioritized
        # samples, stratified targets as in the paper. Its total (~6.5e7) also exceeds 2^24.
        tests.append(self._random(1 << 17, 8192, 32768, insert=1024, targets="stratified"))
        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # 2^20 slots (full), 65,536 updates of which 8,192 are new transitions at the write head,
        # and 262,144 stratified targets.
        return self._random(1 << 20, 65536, 262144, insert=8192, targets="stratified")
