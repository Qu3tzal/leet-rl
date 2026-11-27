import torch


# P, R, V are tensors on the GPU
def solve(
    P: torch.Tensor,
    R: torch.Tensor,
    V: torch.Tensor,
    gamma: float,
    K: int,
    M: int,
    S: int,
    A: int,
):
    # Rows (s, a) of every MDP form an [S * A, S] matrix, so one backup of all MDPs is a batched
    # matrix-vector product: Q = R + gamma * P V, then a max over each state's A rows.
    p = P.view(M, S * A, S)
    r = R.view(M, S * A, 1)
    # Each backup reads all of P. Solving the MDPs in chunks small enough to stay in the L2 cache
    # (half of the RTX 4090's 72 MB: 576 MDPs) makes the K - 1 re-reads of a chunk hit L2
    # instead of DRAM.
    l2_bytes = torch.cuda.get_device_properties(P.device).L2_cache_size
    chunk = max(1, l2_bytes // 2 // (S * A * S * 4))
    for c in range(0, M, chunk):
        pc, rc = p[c : c + chunk], r[c : c + chunk]
        # Measured: when L2 is full of other recently written data (here, the freshly copied
        # inputs), cuBLAS's matrix-vector kernel never makes the chunk resident and reads it at
        # DRAM speed on every backup. One ordinary read of the chunk first pulls it into L2.
        pc.amax()
        v = torch.zeros(pc.shape[0], S, 1, device=P.device)  # V_0 = 0
        for _ in range(K):
            # baddbmm fuses R + gamma * (P @ v) into one cuBLAS call; amax takes the max over a.
            q = torch.baddbmm(rc, pc, v, alpha=gamma)
            v = q.view(-1, S, A).amax(dim=2, keepdim=True)
        V[c : c + chunk] = v.squeeze(2)
