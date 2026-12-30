import argparse
import os
import random
import torch
import torch.distributed as dist
from typing import Optional, Tuple

import deep_gemm
import tile_kernels
from deep_gemm.utils import align, per_token_cast_to_fp4
from deep_gemm.utils.dist import dist_print, init_dist, uneven_all_gather
from deep_gemm.testing import bench_kineto, calc_diff


def _to_shared_mega_moe_inference_sf_layout(sf: torch.Tensor, block_m: int, num_max_sf_tokens: int) -> torch.Tensor:
    num_tokens, packed_sf_k = sf.shape
    aligned_block_m = align(block_m, 128)
    num_m_blocks = (num_tokens + block_m - 1) // block_m
    result = torch.empty_strided(
        (num_max_sf_tokens, packed_sf_k),
        (1, num_max_sf_tokens),
        dtype=sf.dtype, device=sf.device)
    result.zero_()
    for block_idx in range(num_m_blocks):
        num_block_tokens = min(block_m, num_tokens - block_idx * block_m)
        for m_idx in range(num_block_tokens):
            transposed_m_idx = (m_idx // 128) * 128 + (m_idx % 32) * 4 + (m_idx % 128) // 32
            result[block_idx * aligned_block_m + transposed_m_idx].copy_(sf[block_idx * block_m + m_idx])
    return result


def _cast_fp4_for_mega_moe(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_fp4, x_sf_row = tile_kernels.quant.per_token_cast(
        x, "e2m1", 32, round_sf=True, use_tma_aligned_col_major_sf=False, use_packed_ue8m0=True
    )
    mn, packed_sf_k = x_sf_row.shape
    x_sf_tma = torch.empty_strided(
        (mn, packed_sf_k), (1, align(mn, 4)), dtype=x_sf_row.dtype, device=x_sf_row.device)
    x_sf_tma.copy_(x_sf_row)
    return x_fp4, x_sf_row, x_sf_tma


def _cast_weights_to_fp4(bf16_weights: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if bf16_weights.ndim == 2:
        w, w_sf_row, w_sf_tma = _cast_fp4_for_mega_moe(bf16_weights)
        return w, w_sf_tma
    num_groups, n, k = bf16_weights.shape
    w = torch.empty((num_groups, n, k // 2), device='cuda', dtype=torch.int8)
    w_sf = torch.empty((num_groups, n, k // 32), device='cuda', dtype=torch.float)
    for i in range(num_groups):
        w[i], w_sf[i] = per_token_cast_to_fp4(bf16_weights[i], use_ue8m0=True, gran_k=32)
    w_sf = deep_gemm.transform_sf_into_required_layout(w_sf, n, k, (1, 32), num_groups)
    return w, w_sf


def _reference_swiglu_e2m1(
    l1_out: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    activation_clamp: Optional[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Exact match to Mega-MoE L1 epilogue: gate/up cast to bf16, clamped, silu(gate)*up*w in fp32 -> e2m1
    m, two_inter = l1_out.shape
    inter = two_inter // 2
    gate = l1_out[:, :inter].to(torch.bfloat16)
    up = l1_out[:, inter:].to(torch.bfloat16)
    if activation_clamp is not None:
        gate = gate.clamp(max=activation_clamp)
        up = up.clamp(min=-activation_clamp, max=activation_clamp)
    gate_f = gate.float()
    up_f = up.float()
    val = (gate_f / (1.0 + torch.exp(-gate_f))) * up_f
    if topk_weights is not None:
        val = val * topk_weights.float().unsqueeze(-1)
    # Cast FP32 -> E2M1 per 32 elements using exact UE8M0 ceiling & round-to-nearest-even
    return tile_kernels.quant.per_token_cast(
        val.to(torch.bfloat16), "e2m1", 32, round_sf=True,
        use_tma_aligned_col_major_sf=True, use_packed_ue8m0=True
    )


def _run_reference_w4a4(
    x_fp4: torch.Tensor,
    x_sf_row: torch.Tensor,
    x_sf_tma: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    shared_l1_weights: Optional[Tuple[torch.Tensor, torch.Tensor]],
    shared_l2_weights: Optional[Tuple[torch.Tensor, torch.Tensor]],
    num_experts: int,
    activation_clamp: Optional[float],
    group: dist.ProcessGroup,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rank = group.rank()
    world = group.size()
    num_tokens = x_fp4.size(0)
    hidden = x_fp4.size(1) * 2
    inter = l1_weights[0].size(1) // 2
    num_experts_per_rank = num_experts // world

    all_x_fp4 = uneven_all_gather(x_fp4, group=group)
    all_x_sf = uneven_all_gather(x_sf_row, group=group)
    all_topk_idx = uneven_all_gather(topk_idx, group=group)
    all_topk_w = uneven_all_gather(topk_weights, group=group)

    # Gather per-rank token offsets
    counts_t = torch.tensor([num_tokens], device='cuda', dtype=torch.int64)
    all_counts = [torch.zeros_like(counts_t) for _ in range(world)]
    dist.all_gather(all_counts, counts_t, group=group)
    rank_offsets = [0]
    for c in all_counts:
        rank_offsets.append(rank_offsets[-1] + int(c.item()))
    total_global_tokens = rank_offsets[-1]

    # Build grouped contiguous inputs for local experts [rank*E_loc .. (rank+1)*E_loc)
    alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

    expert_token_rows = []
    expert_weights = []
    expert_global_tok = []
    recv_stats = torch.zeros(num_experts_per_rank, device='cuda', dtype=torch.int32)
    psum = [0]
    for le in range(num_experts_per_rank):
        ge = rank * num_experts_per_rank + le
        mask = (all_topk_idx == ge)
        tok_ids, k_ids = torch.nonzero(mask, as_tuple=True)
        n_e = tok_ids.numel()
        recv_stats[le] = n_e
        padded = align(n_e, alignment) if n_e > 0 else 0
        psum.append(psum[-1] + padded)
        expert_token_rows.append((tok_ids, k_ids, n_e, padded))

    total_padded = psum[-1]
    psum_t = torch.tensor(psum[1:], device='cuda', dtype=torch.int32)

    out_global = torch.zeros((total_global_tokens, hidden), device='cuda', dtype=torch.float32)

    if total_padded > 0:
        a_fp4 = torch.zeros((total_padded, hidden // 2), device='cuda', dtype=torch.int8)
        a_sf_row = torch.zeros((total_padded, hidden // 128), device='cuda', dtype=torch.int32)
        w_tok = torch.zeros((total_padded,), device='cuda', dtype=torch.float32)

        off = 0
        for tok_ids, k_ids, n_e, padded in expert_token_rows:
            if n_e > 0:
                a_fp4[off:off + n_e] = all_x_fp4[tok_ids]
                a_sf_row[off:off + n_e] = all_x_sf[tok_ids]
                w_tok[off:off + n_e] = all_topk_w[tok_ids, k_ids]
            off += padded

        a_sf_tma = torch.empty_strided(
            (total_padded, hidden // 128), (1, align(total_padded, 4)),
            dtype=torch.int32, device='cuda')
        a_sf_tma.copy_(a_sf_row)

        l1_y = torch.empty((total_padded, inter * 2), device='cuda', dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a_fp4, a_sf_tma), l1_weights, l1_y, psum_t,
            recipe=(1, 1, 32), use_psum_layout=True)

        l2_in = _reference_swiglu_e2m1(l1_y, w_tok, activation_clamp)

        l2_y = torch.empty((total_padded, hidden), device='cuda', dtype=torch.bfloat16)
        deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            l2_in, l2_weights, l2_y, psum_t,
            recipe=(1, 1, 32), use_psum_layout=True)

        off = 0
        for tok_ids, k_ids, n_e, padded in expert_token_rows:
            if n_e > 0:
                out_global.index_add_(0, tok_ids, l2_y[off:off + n_e].float())
            off += padded

    dist.all_reduce(out_global, group=group)
    y_ref = out_global[rank_offsets[rank]:rank_offsets[rank + 1]]

    if shared_l1_weights is not None:
        shared_inter = shared_l1_weights[0].size(0) // 2
        s_l1 = torch.empty((num_tokens, shared_inter * 2), device='cuda', dtype=torch.bfloat16)
        deep_gemm.fp8_fp4_gemm_nt(
            (x_fp4, x_sf_tma), shared_l1_weights, s_l1, recipe=(1, 1, 32))
        s_l2_in = _reference_swiglu_e2m1(s_l1, None, activation_clamp)
        s_l2 = torch.empty((num_tokens, hidden), device='cuda', dtype=torch.bfloat16)
        deep_gemm.fp8_fp4_gemm_nt(
            s_l2_in, shared_l2_weights, s_l2, recipe=(1, 1, 32))
        y_ref = y_ref + s_l2.float()

    return y_ref.to(torch.bfloat16), recv_stats


def run_worker(local_rank: int, num_local_ranks: int, args: argparse.Namespace):
    rank_idx, num_ranks, group = init_dist(local_rank, num_local_ranks)
    deep_gemm.use_deterministic_algorithms(True)
    torch.manual_seed(42 + rank_idx)
    random.seed(42 + rank_idx)

    hidden = args.hidden
    inter = args.intermediate_hidden
    num_experts = args.num_experts
    num_experts_per_rank = num_experts // num_ranks
    num_topk = args.num_topk
    num_shared = args.num_shared_experts
    shared_inter = inter * num_shared

    test_ms = [int(x) for x in args.test_ms.split(',')]
    max_m = max(test_ms)

    buf = deep_gemm.get_symm_buffer_for_mega_moe_inference(
        group, num_experts, max_m, num_topk, hidden, inter,
        num_shared_experts=num_shared, mma_type='fp4xfp4')

    dist_print(f'=== W4A4 Mega-MoE Test (EP={num_ranks}, H={hidden}, inter={inter}, E={num_experts}, topk={num_topk}, shared={num_shared}, buf={buf.buffer.nbytes/2**30:.3f} GiB) ===', once_in_node=True)

    # Create weights once
    l1_bf16 = torch.randn((num_experts_per_rank, inter * 2, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
    l2_bf16 = torch.randn((num_experts_per_rank, hidden, inter), dtype=torch.bfloat16, device='cuda') * 0.1
    l1_w = _cast_weights_to_fp4(l1_bf16)
    l2_w = _cast_weights_to_fp4(l2_bf16)
    tl1_w, tl2_w = deep_gemm.transform_weights_for_mega_moe_inference(l1_w, l2_w)

    if num_shared > 0:
        sl1_bf16 = torch.randn((shared_inter * 2, hidden), dtype=torch.bfloat16, device='cuda') * 0.1
        sl2_bf16 = torch.randn((hidden, shared_inter), dtype=torch.bfloat16, device='cuda') * 0.1
        sl1_w = _cast_weights_to_fp4(sl1_bf16)
        sl2_w = _cast_weights_to_fp4(sl2_bf16)
        tsl1_w, tsl2_w = deep_gemm.transform_weights_for_mega_moe_inference(sl1_w, sl2_w)
    else:
        sl1_w = sl2_w = tsl1_w = tsl2_w = None

    if args.use_localization:
        tl1_w = (deep_gemm.localize(tl1_w[0]), tl1_w[1])
        tl2_w = (deep_gemm.localize(tl2_w[0]), tl2_w[1])
        if num_shared > 0:
            tsl1_w = (deep_gemm.localize(tsl1_w[0]), tsl1_w[1])
            tsl2_w = (deep_gemm.localize(tsl2_w[0]), tsl2_w[1])

    for num_tokens in test_ms:
        x_bf16 = torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        x_fp4, x_sf_row, x_sf_tma = _cast_fp4_for_mega_moe(x_bf16)
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device='cuda')
        topk_w, topk_idx = torch.topk(scores, num_topk, dim=-1, largest=True, sorted=False)
        topk_w = torch.softmax(topk_w, dim=-1)

        if args.masked_ratio > 0:
            m = torch.rand_like(topk_idx, dtype=torch.float) < args.masked_ratio
            topk_idx.masked_fill_(m, -1)
            topk_w.masked_fill_(m, 0.0)

        block_m = deep_gemm.get_block_m_for_mega_moe_inference(
            num_ranks, num_experts, buf.num_max_tokens_per_rank, num_tokens, num_topk, 'fp4xfp4')

        if num_shared > 0:
            s_l1_sf = _to_shared_mega_moe_inference_sf_layout(x_sf_row, block_m, buf.shared_l1_acts_sf.shape[0])
            buf.shared_l1_acts_sf.copy_(s_l1_sf)

        buf.x[:num_tokens].copy_(x_fp4)
        buf.x_sf[:num_tokens].copy_(x_sf_row)
        buf.topk_idx[:num_tokens].copy_(topk_idx)
        buf.topk_weights[:num_tokens].copy_(topk_w)

        y_fused = torch.empty((num_tokens, hidden), dtype=torch.bfloat16, device='cuda')
        recv_stats_fused = torch.zeros(num_experts_per_rank, dtype=torch.int32, device='cuda')

        def run_fused():
            deep_gemm.fp4_fp4_mega_moe_inference(
                y=y_fused,
                l1_weights=tl1_w,
                l2_weights=tl2_w,
                sym_buffer=buf,
                shared_l1_weights=tsl1_w,
                shared_l2_weights=tsl2_w,
                cumulative_local_expert_recv_stats=recv_stats_fused,
                activation_clamp=args.activation_clamp,
                fast_math=bool(args.fast_math),
            )

        run_fused()
        torch.cuda.synchronize()

        # Correctness check (for M <= 8192 to avoid huge all_gather memory at 32K)
        diff_str = 'skipped'
        if not args.skip_correctness and num_tokens <= 8192:
            y_ref, recv_stats_ref = _run_reference_w4a4(
                x_fp4, x_sf_row, x_sf_tma, topk_idx, topk_w,
                l1_w, l2_w, sl1_w, sl2_w,
                num_experts, args.activation_clamp, group)
            assert torch.equal(recv_stats_fused, recv_stats_ref), f'Stats mismatch on rank {rank_idx}'
            diff = calc_diff(y_fused, y_ref)
            cos = torch.nn.functional.cosine_similarity(
                y_fused.float().flatten(), y_ref.float().flatten(), dim=0).item()
            max_err = (y_fused.float() - y_ref.float()).abs().max().item()
            assert diff < 1e-3, f'FAIL M={num_tokens} rank={rank_idx}: calc_diff={diff:.6f}, cos={cos:.6f}, max_err={max_err:.4f}'
            diff_str = f'PASS diff={diff:.2e} cos={cos:.6f} max={max_err:.4f}'

        # Benchmark with kineto
        if args.bench:
            gathered_topk_idx = uneven_all_gather(topk_idx, group=group)
            gathered_topk_idx[(gathered_topk_idx < rank_idx * num_experts_per_rank) |
                              (gathered_topk_idx >= (rank_idx + 1) * num_experts_per_rank)] = -1
            num_recv = (gathered_topk_idx != -1).sum().item()
            num_touched = torch.unique(gathered_topk_idx[gathered_topk_idx >= 0]).numel()

            barrier_fn = lambda: dist.all_reduce(torch.empty(1, device='cuda'), group=group)
            t_fused = bench_kineto(run_fused, 'mega_moe_inference', barrier=barrier_fn)

            num_flops = 2 * (num_recv * hidden * inter * 3 + num_tokens * hidden * shared_inter * 3)
            # HBM bytes for W4A4: 0.5B/elem for weights & FP4 acts, 2B for L2 BF16 out
            hbm_bytes = (
                num_touched * inter * 3 * hidden * 0.5
                + num_recv * (hidden * 0.5 + inter * 0.5 * 2 + hidden * 2)
                + (0 if num_shared == 0 else (shared_inter * 3 * hidden * 0.5 + num_tokens * (hidden * 0.5 + shared_inter * 0.5 * 2 + hidden * 2)))
            )
            tflops = num_flops / 1e12 / t_fused
            hbm_gbs = hbm_bytes / 1e9 / t_fused
            # Gather median across ranks
            t_t = torch.tensor([t_fused * 1e6], device='cuda')
            all_t = [torch.zeros_like(t_t) for _ in range(num_ranks)]
            dist.all_gather(all_t, t_t, group=group)
            us_list = [round(x.item(), 1) for x in all_t]
            dist_print(
                f' > M={num_tokens:5d} (block_m={block_m:3d}, recv={num_recv:6d}, exp={num_touched:3d}) | '
                f'{diff_str:38s} | {t_fused*1e6:6.1f} us (ranks={us_list}) | '
                f'{tflops:5.0f} TFLOPS | {hbm_gbs:5.0f} GB/s',
                once_in_node=True
            )
        else:
            dist_print(f' > M={num_tokens:5d} (block_m={block_m:3d}) | {diff_str}', once_in_node=True)

    dist.barrier()
    buf.destroy()
    deep_gemm.destroy_localizer()
    dist.destroy_process_group()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--num-processes', type=int, default=4)
    p.add_argument('--hidden', type=int, default=5120)
    p.add_argument('--intermediate-hidden', type=int, default=2304)
    p.add_argument('--num-experts', type=int, default=416)
    p.add_argument('--num-topk', type=int, default=6)
    p.add_argument('--num-shared-experts', type=int, default=0)
    p.add_argument('--activation-clamp', type=float, default=10.0)
    p.add_argument('--fast-math', type=int, default=1)
    p.add_argument('--masked-ratio', type=float, default=0.0)
    p.add_argument('--use-localization', action='store_true')
    p.add_argument('--test-ms', type=str, default='137,256,1024,8192,32768')
    p.add_argument('--skip-correctness', action='store_true')
    p.add_argument('--bench', action='store_true')
    args = p.parse_args()
    torch.multiprocessing.spawn(run_worker, args=(args.num_processes, args), nprocs=args.num_processes)
