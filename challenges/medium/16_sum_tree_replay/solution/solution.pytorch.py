import torch


# tree, update_indices, new_priorities, targets, indices are tensors on the GPU
def solve(
    tree: torch.Tensor,
    update_indices: torch.Tensor,
    new_priorities: torch.Tensor,
    targets: torch.Tensor,
    indices: torch.Tensor,
    C: int,
    U: int,
    B: int,
):
    depth = C.bit_length() - 1  # log2(C)
    tree[C + update_indices.long()] = new_priorities
    # One inclusive prefix sum over the leaves serves both halves of the problem. Integer sums are
    # exact (the total is below 2^31); in float32 they would round once the total passes 2^24.
    # excl[k] = sum of leaves [0, k), so any range of leaves [lo, hi) sums to excl[hi] - excl[lo].
    excl = torch.zeros(C + 1, dtype=torch.int32, device=tree.device)
    torch.cumsum(tree[C:], 0, out=excl[1:])
    if depth > 0:
        # Every internal node covers a contiguous range of leaves: node i at depth d (2^d <= i <
        # 2^(d+1)) covers span = C >> d leaves starting at lo = i * span - C. So all C - 1 internal
        # nodes come from two gathers, in a handful of launches instead of one per level.
        i = torch.arange(1, C, device=tree.device, dtype=torch.int32)
        # d = floor(log2 i) without a loop: i < 2^24 is exact in float32, and the exponent field
        # of a float (bits 23-30, biased by 127) is exactly floor(log2) of the value.
        d = (i.float().view(torch.int32) >> 23) - 127
        span = C >> d
        lo = i * span - C
        torch.sub(excl[lo + span], excl[lo], out=tree[1:C])
    # Descending the tree finds the smallest slot whose inclusive prefix sum exceeds the target:
    # exactly searchsorted(..., right=True), one binary search per target in a single kernel.
    torch.searchsorted(excl[1:], targets, right=True, out_int32=True, out=indices)
