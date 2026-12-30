import torch, torch.distributed as dist, deep_gemm, tile_kernels
from deep_gemm.utils import align, per_token_cast_to_fp4
from deep_gemm.utils.dist import init_dist, uneven_all_gather
from deep_gemm.testing import calc_diff

def exact_fp32_to_e2m1_ref(val_f32: torch.Tensor):
    m, n = val_f32.shape
    v = val_f32.view(m, n // 32, 32)
    amax = v.abs().amax(dim=-1)
    amax_bits = amax.view(torch.int32).to(torch.int64) & 0xffffffff
    rounded_exp = (amax_bits + 0x7fffff - 0x400000) >> 23
    sf_exp = torch.clamp(rounded_exp, min=3) - 2
    sf_inv_bits = ((254 - sf_exp) << 23).to(torch.int32)
    sf_inv = sf_inv_bits.view(torch.float32)
    scaled = v * sf_inv.unsqueeze(-1)
    sign = (scaled < 0).to(torch.int8)
    a = scaled.abs()
    code = torch.zeros_like(sign)
    code = torch.where(a > 0.25, torch.tensor(1, device=a.device, dtype=torch.int8), code)
    code = torch.where(a >= 0.75, torch.tensor(2, device=a.device, dtype=torch.int8), code)
    code = torch.where(a > 1.25, torch.tensor(3, device=a.device, dtype=torch.int8), code)
    code = torch.where(a >= 1.75, torch.tensor(4, device=a.device, dtype=torch.int8), code)
    code = torch.where(a > 2.50, torch.tensor(5, device=a.device, dtype=torch.int8), code)
    code = torch.where(a >= 3.50, torch.tensor(6, device=a.device, dtype=torch.int8), code)
    code = torch.where(a > 5.00, torch.tensor(7, device=a.device, dtype=torch.int8), code)
    code = code | (sign << 3)
    c2 = code.view(m, n // 2, 2)
    packed = ((c2[..., 0] & 0x0f) | ((c2[..., 1] & 0x0f) << 4)).to(torch.int8).contiguous()
    sf_u8 = sf_exp.to(torch.uint8).contiguous()
    sf_i32 = sf_u8.view(torch.int32).reshape(m, n // 128)
    sf_tma = torch.empty_strided((m, n // 128), (1, align(m, 4)), dtype=torch.int32, device=val_f32.device)
    sf_tma.copy_(sf_i32)
    return packed, sf_tma

def worker(local_rank, world_size):
    rank, n_ranks, group = init_dist(local_rank, world_size)
    deep_gemm.use_deterministic_algorithms(True)
    torch.manual_seed(123 + rank)
    H, I, E, K = 5120, 2304, 416, 6
    E_loc = E // n_ranks
    M = 256
    buf = deep_gemm.get_symm_buffer_for_mega_moe_inference(group, E, M, K, H, I, 0, mma_type="fp4xfp4")

    l1_b = torch.randn((E_loc, I * 2, H), dtype=torch.bfloat16, device="cuda") * 0.1
    l2_b = torch.randn((E_loc, H, I), dtype=torch.bfloat16, device="cuda") * 0.1
    def cast_w(w):
        g, n, k = w.shape
        out = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
        sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float)
        for i in range(g):
            out[i], sf[i] = per_token_cast_to_fp4(w[i], use_ue8m0=True, gran_k=32)
        return out, deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), g)
    l1_w, l2_w = cast_w(l1_b), cast_w(l2_b)
    tl1, tl2 = deep_gemm.transform_weights_for_mega_moe_inference(l1_w, l2_w)

    x_b = torch.randn((M, H), dtype=torch.bfloat16, device="cuda")
    x_fp4, x_sf_row = tile_kernels.quant.per_token_cast(x_b, "e2m1", 32, round_sf=True, use_tma_aligned_col_major_sf=False, use_packed_ue8m0=True)
    scores = torch.randn((M, E), dtype=torch.float, device="cuda")
    topk_w, topk_idx = torch.topk(scores, K, dim=-1)
    topk_w = torch.softmax(topk_w, dim=-1)

    buf.x[:M].copy_(x_fp4)
    buf.x_sf[:M].copy_(x_sf_row)
    buf.topk_idx[:M].copy_(topk_idx)
    buf.topk_weights[:M].copy_(topk_w)

    y_fused = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")
    deep_gemm.fp4_fp4_mega_moe_inference(
        y=y_fused, l1_weights=tl1, l2_weights=tl2, sym_buffer=buf,
        activation_clamp=10.0, fast_math=False)
    torch.cuda.synchronize()

    all_x = uneven_all_gather(x_fp4, group=group)
    all_sf = uneven_all_gather(x_sf_row, group=group)
    all_idx = uneven_all_gather(topk_idx, group=group)
    all_w = uneven_all_gather(topk_w, group=group)
    al = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    deep_gemm.set_mk_alignment_for_contiguous_layout(al)
    rows, psum = [], [0]
    for le in range(E_loc):
        ge = rank * E_loc + le
        t_id, k_id = torch.nonzero(all_idx == ge, as_tuple=True)
        n_e = t_id.numel()
        pad = align(n_e, al) if n_e > 0 else 0
        psum.append(psum[-1] + pad)
        rows.append((t_id, k_id, n_e, pad))
    tot = psum[-1]
    a_fp4 = torch.zeros((tot, H // 2), device="cuda", dtype=torch.int8)
    a_sf = torch.zeros((tot, H // 128), device="cuda", dtype=torch.int32)
    w_tok = torch.zeros((tot,), device="cuda", dtype=torch.float32)
    off = 0
    for t_id, k_id, n_e, pad in rows:
        if n_e > 0:
            a_fp4[off:off+n_e] = all_x[t_id]
            a_sf[off:off+n_e] = all_sf[t_id]
            w_tok[off:off+n_e] = all_w[t_id, k_id]
        off += pad
    a_sf_tma = torch.empty_strided((tot, H // 128), (1, align(tot, 4)), dtype=torch.int32, device="cuda")
    a_sf_tma.copy_(a_sf)
    psum_t = torch.tensor(psum[1:], device="cuda", dtype=torch.int32)
    l1_y = torch.empty((tot, I * 2), device="cuda", dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous((a_fp4, a_sf_tma), l1_w, l1_y, psum_t, recipe=(1, 1, 32), use_psum_layout=True)

    gate = l1_y[:, :I].clamp(max=10.0).float()
    up = l1_y[:, I:].clamp(min=-10.0, max=10.0).float()
    val = (gate / (1.0 + torch.exp(-gate))) * up * w_tok.unsqueeze(-1)
    l2_in = exact_fp32_to_e2m1_ref(val)

    l2_y = torch.empty((tot, H), device="cuda", dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(l2_in, l2_w, l2_y, psum_t, recipe=(1, 1, 32), use_psum_layout=True)

    out_g = torch.zeros((M * n_ranks, H), device="cuda", dtype=torch.float32)
    off = 0
    for t_id, k_id, n_e, pad in rows:
        if n_e > 0:
            out_g.index_add_(0, t_id, l2_y[off:off+n_e].float())
        off += pad
    dist.all_reduce(out_g, group=group)
    y_ref = out_g[rank*M:(rank+1)*M].to(torch.bfloat16)

    diff = calc_diff(y_fused, y_ref)
    exact_pct = (y_fused == y_ref).float().mean().item() * 100
    max_err = (y_fused.float() - y_ref.float()).abs().max().item()
    ref_std = y_ref.float().std().item()
    if rank == 0:
        print(f"BIT-EXACT CHECK (fast_math=0, FP32->E2M1 ref): exact_match={exact_pct:.4f}% calc_diff={diff:.3e} max_err={max_err:.6f} ref_std={ref_std:.3f}")
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()

if __name__ == "__main__":
    torch.multiprocessing.spawn(worker, args=(4,), nprocs=4)
