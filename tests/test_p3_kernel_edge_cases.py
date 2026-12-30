"""P3 Kernel Edge-Case, Skew/Wrap-Around, Zero-Token, and EPLB-Stats Verification.

Covers:
1. Asymmetric `num_tokens == 0` ranks (some ranks 0 tokens, other ranks non-aligned; and all ranks 0).
2. Extreme hot-expert skew (100% of tokens from all ranks routed to 1 single expert -> forces NVLink
   ring-buffer backpressure & wrap-around) with 100.0000% bit-exactness verification.
3. Unaligned / boundary token counts (`M in {1, 7, 15, 16, 17, 31, 32, 127, 255, 256, 257, 513}`)
   with exact `cumulative_local_expert_recv_stats` (EPLB counter) verification.
4. Single-GPU sanitizer mode (`--sanitizer-mode`) suitable for `compute-sanitizer --tool memcheck/racecheck`.
"""

from __future__ import annotations

import argparse
import os
import sys
import torch
import torch.distributed as dist
import deep_gemm
import tile_kernels
from deep_gemm.utils import align, per_token_cast_to_fp4
from deep_gemm.utils.dist import init_dist, uneven_all_gather
from deep_gemm.testing import calc_diff


def exact_fp32_to_e2m1_ref(val_f32: torch.Tensor):
    m, n = val_f32.shape
    v = val_f32.view(m, n // 32, 32)
    amax = v.abs().amax(dim=-1)
    amax_bits = amax.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    rounded_exp = (amax_bits + 0x7FFFFF - 0x400000) >> 23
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
    packed = ((c2[..., 0] & 0x0F) | ((c2[..., 1] & 0x0F) << 4)).to(torch.int8).contiguous()
    sf_u8 = sf_exp.to(torch.uint8).contiguous()
    sf_i32 = sf_u8.view(torch.int32).reshape(m, n // 128)
    sf_tma = torch.empty_strided((m, n // 128), (1, align(m, 4)), dtype=torch.int32, device=val_f32.device)
    sf_tma.copy_(sf_i32)
    return packed, sf_tma


def cast_weights(w_bf16: torch.Tensor):
    g, n, k = w_bf16.shape
    out = torch.empty((g, n, k // 2), device="cuda", dtype=torch.int8)
    sf = torch.empty((g, n, k // 32), device="cuda", dtype=torch.float)
    for i in range(g):
        out[i], sf[i] = per_token_cast_to_fp4(w_bf16[i], use_ue8m0=True, gran_k=32)
    return out, deep_gemm.transform_sf_into_required_layout(sf, n, k, (1, 32), g)


def compute_exact_ref(
    rank: int,
    n_ranks: int,
    group,
    x_fp4: torch.Tensor,
    x_sf_row: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    l1_w,
    l2_w,
    H: int,
    I: int,
    E_loc: int,
    clamp_val: float = 10.0,
):
    M = x_fp4.shape[0]
    if n_ranks > 1:
        cat_x = uneven_all_gather(x_fp4, 0, group)
        cat_sf = uneven_all_gather(x_sf_row, 0, group)
        cat_idx = uneven_all_gather(topk_idx, 0, group)
        cat_w = uneven_all_gather(topk_w, 0, group)
        rank_lens = [0] * n_ranks
        dist.all_gather_object(rank_lens, M, group=group)
    else:
        cat_x, cat_sf, cat_idx, cat_w = x_fp4, x_sf_row, topk_idx, topk_w
        rank_lens = [M]
    rank_off = sum(rank_lens[:rank])

    al = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    deep_gemm.set_mk_alignment_for_contiguous_layout(al)
    rows, psum = [], [0]
    expected_local_recv = torch.zeros((E_loc,), dtype=torch.int32, device="cuda")
    for e_local in range(E_loc):
        e_global = rank * E_loc + e_local
        tok_pos, k_pos = torch.nonzero(cat_idx == e_global, as_tuple=True)
        n_e = tok_pos.numel()
        expected_local_recv[e_local] = n_e
        pad = align(n_e, al) if n_e > 0 else 0
        psum.append(psum[-1] + pad)
        rows.append((tok_pos, k_pos, n_e, pad))

    tot = psum[-1]
    ref_total = torch.zeros((cat_x.shape[0], H), dtype=torch.float32, device="cuda")
    if tot > 0:
        a_fp4 = torch.zeros((tot, H // 2), device="cuda", dtype=torch.int8)
        a_sf = torch.zeros((tot, H // 128), device="cuda", dtype=torch.int32)
        w_tok = torch.zeros((tot,), device="cuda", dtype=torch.float32)
        off = 0
        for tok_pos, k_pos, n_e, pad in rows:
            if n_e > 0:
                a_fp4[off : off + n_e] = cat_x[tok_pos]
                a_sf[off : off + n_e] = cat_sf[tok_pos]
                w_tok[off : off + n_e] = cat_w[tok_pos, k_pos]
            off += pad
        a_sf_tma = torch.empty_strided((tot, H // 128), (1, align(tot, 4)), dtype=torch.int32, device="cuda")
        a_sf_tma.copy_(a_sf)
        psum_t = torch.tensor(psum[1:], device="cuda", dtype=torch.int32)

        l1_y = torch.empty((tot, I * 2), device="cuda", dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a_fp4, a_sf_tma), l1_w, l1_y, psum_t, recipe=(1, 1, 32), use_psum_layout=True
        )
        gate = l1_y[:, :I].clamp(max=clamp_val).float()
        up = l1_y[:, I:].clamp(min=-clamp_val, max=clamp_val).float()
        val = (gate / (1.0 + torch.exp(-gate))) * up * w_tok.unsqueeze(-1)
        l2_in = exact_fp32_to_e2m1_ref(val)

        l2_y = torch.empty((tot, H), device="cuda", dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            l2_in, l2_w, l2_y, psum_t, recipe=(1, 1, 32), use_psum_layout=True
        )
        off = 0
        for tok_pos, _, n_e, pad in rows:
            if n_e > 0:
                ref_total.index_add_(0, tok_pos, l2_y[off : off + n_e].float())
            off += pad

    if n_ranks > 1 and ref_total.shape[0] > 0:
        dist.all_reduce(ref_total, group=group)
    ref_y = ref_total[rank_off : rank_off + M].to(torch.bfloat16)
    return ref_y, expected_local_recv


def run_case(
    name: str,
    rank: int,
    n_ranks: int,
    group,
    buf,
    tl1,
    tl2,
    l1_w,
    l2_w,
    M: int,
    H: int,
    I: int,
    E: int,
    E_loc: int,
    K: int,
    mode: str = "random",
    check_ref: bool = True,
):
    if M > 0:
        x_b = torch.randn((M, H), dtype=torch.bfloat16, device="cuda")
        x_fp4, x_sf_row = tile_kernels.quant.per_token_cast(
            x_b, "e2m1", 32, round_sf=True, use_tma_aligned_col_major_sf=False, use_packed_ue8m0=True
        )
        if mode == "hot_single_expert":
            # Force 100% of tokens from every rank to route to expert 0 on rank 0 (+ experts 1..K-1 on rank 0)
            topk_idx = torch.arange(K, dtype=torch.int32, device="cuda").unsqueeze(0).expand(M, K).contiguous()
            topk_w = torch.full((M, K), 1.0 / K, dtype=torch.float32, device="cuda")
        elif mode == "hot_rank0_only":
            # All tokens routed randomly ONLY inside rank 0's local experts [0, E_loc)
            scores = torch.randn((M, E_loc), dtype=torch.float, device="cuda")
            topk_w, topk_idx = torch.topk(scores, K, dim=-1)
            topk_w = torch.softmax(topk_w, dim=-1)
            topk_idx = topk_idx.to(torch.int32)
        elif mode == "masked_mix":
            scores = torch.randn((M, E), dtype=torch.float, device="cuda")
            topk_w, topk_idx = torch.topk(scores, K, dim=-1)
            topk_w = torch.softmax(topk_w, dim=-1)
            topk_idx = topk_idx.to(torch.int32)
            # Mask 25% of routing entries with -1 (placeholder / dropped tokens)
            mask = torch.rand((M, K), device="cuda") < 0.25
            topk_idx = torch.where(mask, torch.tensor(-1, dtype=torch.int32, device="cuda"), topk_idx)
        else:
            scores = torch.randn((M, E), dtype=torch.float, device="cuda")
            topk_w, topk_idx = torch.topk(scores, K, dim=-1)
            topk_w = torch.softmax(topk_w, dim=-1)
            topk_idx = topk_idx.to(torch.int32)
        buf.x[:M].copy_(x_fp4)
        buf.x_sf[:M].copy_(x_sf_row)
        buf.topk_idx[:M].copy_(topk_idx)
        buf.topk_weights[:M].copy_(topk_w)
    else:
        x_fp4 = torch.empty((0, H // 2), dtype=torch.int8, device="cuda")
        x_sf_row = torch.empty((0, H // 128), dtype=torch.int32, device="cuda")
        topk_idx = torch.empty((0, K), dtype=torch.int32, device="cuda")
        topk_w = torch.empty((0, K), dtype=torch.float32, device="cuda")

    recv_stats = torch.zeros((E_loc,), dtype=torch.int32, device="cuda")
    y = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")
    deep_gemm.fp4_fp4_mega_moe(
        y,
        tl1,
        tl2,
        buf,
        cumulative_local_expert_recv_stats=recv_stats,
        activation="swiglu",
        activation_clamp=10.0,
        fast_math=False,
    )
    torch.cuda.synchronize()
    if n_ranks > 1:
        dist.barrier(group=group)

    if check_ref:
        ref_y, expected_recv = compute_exact_ref(
            rank, n_ranks, group, x_fp4, x_sf_row, topk_idx, topk_w, l1_w, l2_w, H, I, E_loc
        )
        stats_ok = bool(torch.equal(recv_stats, expected_recv))
        if M > 0:
            diff = calc_diff(y, ref_y)
            max_err = (y.float() - ref_y.float()).abs().max().item()
            exact_bool = bool(torch.equal(y, ref_y))
            exact = 100.0 if exact_bool else (y == ref_y).double().mean().item() * 100.0
            assert not torch.isnan(y).any(), f"[{name}] NaN on rank {rank}"
            assert exact_bool and max_err == 0.0, (
                f"[{name}] rank={rank} M={M} exact={exact:.4f}% max_err={max_err} diff={diff}"
            )
        else:
            diff, max_err, exact = 0.0, 0.0, 100.0
        assert stats_ok, (
            f"[{name}] EPLB recv_stats mismatch on rank {rank}: "
            f"got_sum={recv_stats.sum().item()} exp_sum={expected_recv.sum().item()}"
        )
        if rank == 0:
            print(
                f"  PASS [{name:26s}] M_r0={M:4d} exact={exact:7.3f}% max_err={max_err:.6f} "
                f"eplb_stats_exact={stats_ok} recv_sum_r0={recv_stats.sum().item()}",
                flush=True,
            )
    else:
        if M > 0:
            assert not torch.isnan(y).any(), f"[{name}] NaN on rank {rank}"
        if rank == 0:
            print(f"  PASS [{name:26s}] M_r0={M:4d} (sanitizer/no-ref pass) recv_sum_r0={recv_stats.sum().item()}", flush=True)


def worker(local_rank: int, world_size: int, sanitizer_mode: bool):
    if world_size > 1:
        rank, n_ranks, group = init_dist(local_rank, world_size)
    else:
        torch.cuda.set_device(0)
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29699")
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
        rank, n_ranks, group = 0, 1, dist.group.WORLD

    deep_gemm.use_deterministic_algorithms(True)
    torch.manual_seed(2026 + rank)

    H, I, K = 5120, 2304, 6
    E = 416 if not sanitizer_mode else 32
    E_loc = E // n_ranks
    max_M = 4096 if not sanitizer_mode else 512

    if rank == 0:
        loc_avail = getattr(deep_gemm, "is_localization_available", lambda: False)()
        print(
            f"=== P3 Kernel Edge-Case Suite (world_size={n_ranks}, E={E}, H={H}, I={I}, "
            f"sanitizer_mode={sanitizer_mode}, mlopart_available={loc_avail}) ===",
            flush=True,
        )

    buf = deep_gemm.get_symm_buffer_for_mega_moe_inference(group, E, max_M, K, H, I, 0, mma_type="fp4xfp4")

    l1_b = torch.randn((E_loc, I * 2, H), dtype=torch.bfloat16, device="cuda") * 0.08
    l2_b = torch.randn((E_loc, H, I), dtype=torch.bfloat16, device="cuda") * 0.08
    l1_w, l2_w = cast_weights(l1_b), cast_weights(l2_b)
    tl1, tl2 = deep_gemm.transform_weights_for_mega_moe_inference(l1_w, l2_w)

    if sanitizer_mode:
        # Fast, exhaustive coverage across block_m buckets + 0-token + hot skew + masked tokens for memcheck/racecheck
        for M, mode in [
            (0, "random"),
            (1, "random"),
            (17, "masked_mix"),
            (64, "hot_single_expert"),
            (256, "random"),
            (512, "hot_single_expert"),
        ]:
            run_case(f"san_M{M}_{mode}", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, M, H, I, E, E_loc, K, mode=mode, check_ref=True)
    else:
        # 1. Asymmetric 0-token ranks (rank 0 and rank 2 have 0 tokens!)
        asym_m = [0, 137, 0, 513][rank % 4]
        run_case("asym_zero_ranks_0_2", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, asym_m, H, I, E, E_loc, K, mode="random")

        # 2. Rank 0 has 1 token (placeholder), Rank 1 has 2048, Rank 2 has 0, Rank 3 has 17
        asym_m2 = [1, 2048, 0, 17][rank % 4]
        run_case("asym_placeholder_mix", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, asym_m2, H, I, E, E_loc, K, mode="masked_mix")

        # 3. All ranks 0 tokens
        run_case("all_ranks_zero", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, 0, H, I, E, E_loc, K, mode="random")

        # 4. Extreme hot-expert skew forcing full NVLink ring-buffer wrap-around (4 * 4096 = 16384 tokens -> rank 0 experts 0..5!)
        run_case("hot_skew_wrap_M2048", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, 2048, H, I, E, E_loc, K, mode="hot_single_expert")
        run_case("hot_skew_wrap_M4096", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, 4096, H, I, E, E_loc, K, mode="hot_rank0_only")

        # 5. Unaligned & boundary token sweep + masked tokens + EPLB stats
        for M in (1, 7, 15, 16, 17, 31, 32, 127, 255, 256, 257, 513):
            run_case(f"boundary_M{M}", rank, n_ranks, group, buf, tl1, tl2, l1_w, l2_w, M, H, I, E, E_loc, K, mode="masked_mix")

        # 6. MLOPart localized weight verification (if available on host)
        if getattr(deep_gemm, "is_localization_available", lambda: False)():
            from deep_gemm.locality_domain import is_localized, destroy_localizer
            tl1_loc = (deep_gemm.localize(tl1[0]), tl1[1])
            tl2_loc = (deep_gemm.localize(tl2[0]), tl2[1])
            assert is_localized(tl1_loc[0]) and is_localized(tl2_loc[0])
            for M, mode in [(64, "masked_mix"), (1024, "hot_rank0_only")]:
                run_case(f"mlopart_M{M}_{mode}", rank, n_ranks, group, buf, tl1_loc, tl2_loc, l1_w, l2_w, M, H, I, E, E_loc, K, mode=mode)
            destroy_localizer()

    if rank == 0:
        print("=== ALL P3 KERNEL EDGE-CASE TESTS PASSED (100.0000% BIT-EXACT) ===", flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--sanitizer-mode", action="store_true")
    args = parser.parse_args()
    if args.world_size == 1:
        worker(0, 1, args.sanitizer_mode)
    else:
        torch.multiprocessing.spawn(worker, args=(args.world_size, args.sanitizer_mode), nprocs=args.world_size)


if __name__ == "__main__":
    main()
