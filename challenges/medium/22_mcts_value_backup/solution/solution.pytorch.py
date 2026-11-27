import torch


# One compiled graph serves every shape (dynamic=True). Inductor fuses the sign and mask
# computation into the scatter and emits a single kernel with relaxed atomics.
@torch.compile(dynamic=True)
def backup(visit_counts, value_sums, paths, leaf_values):
    D = paths.shape[1]
    valid = paths >= 0
    leaf = valid.sum(dim=1, keepdim=True) - 1  # L_b
    depth = torch.arange(D, device=paths.device)
    # +v at the leaf and every even number of levels above it, -v elsewhere.
    update = torch.where((leaf - depth) % 2 == 0, leaf_values[:, None], -leaf_values[:, None])
    # The backup is one scatter-add of all B x D (node, update) pairs, not D level-by-level
    # passes. Padding entries must not change any node, but dropping them (boolean indexing,
    # nonzero) costs a host sync and a compaction pass, slower than what it saves. Instead they
    # add 0 to their path's own leaf: spread over many addresses, unlike node 0, which
    # `paths.clamp(min=0)` would turn into a far worse hot spot than it already is.
    nodes = torch.where(valid, paths, paths.gather(1, leaf)).long()
    value_sums.index_put_((nodes,), torch.where(valid, update, 0.0), accumulate=True)
    visit_counts.index_put_((nodes,), valid.int(), accumulate=True)


# visit_counts, value_sums, paths, leaf_values are tensors on the GPU
def solve(
    visit_counts: torch.Tensor,
    value_sums: torch.Tensor,
    paths: torch.Tensor,
    leaf_values: torch.Tensor,
    M: int,
    B: int,
    D: int,
):
    backup(visit_counts, value_sums, paths, leaf_values)
