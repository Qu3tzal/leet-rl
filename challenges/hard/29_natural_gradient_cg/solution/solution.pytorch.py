import torch


# jac, probs, g, x are tensors on the GPU
def solve(
    jac: torch.Tensor,
    probs: torch.Tensor,
    g: torch.Tensor,
    x: torch.Tensor,
    damping: float,
    iters: int,
    B: int,
    A: int,
    P: int,
):
    # A Fisher-vector product reads J twice: u = J v, then J^T w. As two GEMVs over the whole
    # [B * A, P] matrix, both stream all of J from DRAM. Instead, process the states in slabs of
    # about half the L2 cache: the second product of a slab then re-reads it from L2, so J
    # leaves DRAM only once per product, as in a fused kernel, using nothing but cuBLAS.
    l2_bytes = torch.cuda.get_device_properties(jac.device).L2_cache_size
    per_slab = max(1, (l2_bytes // 2) // (4 * A * P))
    # M_b = diag(p_b) - p_b p_b^T for every state is tiny ([B, A, A]); with it, w_b = M_b u_b is
    # one batched matmul per slab instead of three elementwise kernels. The loop below issues a
    # few dozen kernels per iteration, so the CPU must stay ahead of the GPU.
    M = torch.diag_embed(probs) - probs.unsqueeze(2) * probs.unsqueeze(1)
    slabs = []
    for b0 in range(0, B, per_slab):
        rows = (min(B, b0 + per_slab) - b0) * A
        u = torch.empty(rows, device=jac.device)
        slabs.append((jac[b0 : b0 + per_slab].view(rows, P), M[b0 : b0 + per_slab], u, u.clone()))

    def fisher_vector_product(v, out, slab_order):
        for k, (J, Mb, u, w) in enumerate(slab_order):
            torch.mv(J, v, out=u)  # streams this slab of J from DRAM into L2
            torch.bmm(Mb, u.view(-1, A, 1), out=w.view(-1, A, 1))
            if k == 0:  # out = damping * v + J^T w / B
                torch.addmv(v, J.t(), w, beta=damping, alpha=1.0 / B, out=out)
            else:  # out += J^T w / B, reading the slab back from L2
                out.addmv_(J.t(), w, alpha=1.0 / B)

    x.zero_()
    r = g.clone()
    d = g.clone()
    z = torch.empty_like(g)
    rho = torch.dot(r, r)
    threshold = 1e-20 * rho
    for it in range(iters):
        # Alternate the slab order: each product starts with the slab the previous one ended
        # with, which is still in L2.
        fisher_vector_product(d, z, slabs if it % 2 == 0 else slabs[::-1])
        # alpha, rho and beta stay 0-d tensors on the GPU. Nothing here waits for the GPU, so the
        # CPU queues the kernels ahead of time and the GPU never idles. Stopping without a
        # branch: once rho <= threshold, alpha = 0 leaves x and r unchanged and rho is pinned to
        # 0, so the remaining iterations are no-ops (torch.where discards the untaken 0 / 0).
        active = rho > threshold
        alpha = torch.where(active, rho / torch.dot(d, z), 0.0)
        x.addcmul_(alpha, d)
        r.addcmul_(alpha, z, value=-1.0)
        rho_new = torch.where(active, torch.dot(r, r), 0.0)
        beta = torch.where(active, rho_new / rho, 0.0)
        d = torch.addcmul(r, beta, d)
        rho = rho_new
