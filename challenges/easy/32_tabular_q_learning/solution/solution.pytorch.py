import torch


# Q, states, actions, rewards, next_states, dones are tensors on the GPU
def solve(
    Q: torch.Tensor,
    states: torch.Tensor,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    next_states: torch.Tensor,
    dones: torch.Tensor,
    alpha: float,
    gamma: float,
    T: int,
    N: int,
    S: int,
    A: int,
):
    flat = Q.view(-1)  # entry (n, s, a) of the tables is flat[(n * S + s) * A + a]

    # The parallel part, done once for the whole rollout: the flat index of every entry that each
    # step reads or writes, and the discount with the done mask folded in. For step t and agent n,
    # columns 0..A-1 of reads[t] address the row Q[n, s', :] and column A the entry Q[n, s, a].
    base = torch.arange(N, device=Q.device) * S
    sa = (states + base) * A + actions  # [T, N], int64
    row = ((next_states + base) * A)[..., None] + torch.arange(A, device=Q.device)  # [T, N, A]
    reads = torch.cat([row, sa[..., None]], dim=2).unbind(0)  # T views of [N, A + 1]
    writes = sa.unbind(0)  # unbinding once saves creating a view on every step
    discount = (1.0 - dones.float()).mul_(gamma).unbind(0)
    r = rewards.unbind(0)

    # The sequential part: five small kernels per step instead of the reference's dozen. Each step
    # reads the tables as the previous step left them, and within a step the N agents touch
    # disjoint entries, so a plain gather and scatter are exact.
    for t in range(T):
        g = flat.take(reads[t])  # [N, A + 1]: Q[n, s', :] and Q[n, s, a] in one gather
        target = torch.addcmul(r[t], discount[t], g[:, :A].amax(dim=1))
        # Q + alpha (target - Q) is a linear interpolation from Q towards the target.
        flat.index_copy_(0, writes[t], g[:, A].lerp(target, alpha))
