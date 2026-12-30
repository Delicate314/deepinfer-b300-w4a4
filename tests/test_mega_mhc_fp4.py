"""Unit test & microbenchmark for fused Mega-mHC -> MXFP4 (e2m1 + packed ue8m0) output.

Verifies 100.0000% bit-exactness of `deep_gemm.mega_mhc(..., y_fp4=..., y_fp4_sf=...)`
against `tile_kernels.quant.per_token_cast(y_bf16, "e2m1", 32, round_sf=True,
use_tma_aligned_col_major_sf=False, use_packed_ue8m0=True)`, and benchmarks fused
vs unfused latency on NVIDIA B300 (sm_103a) / B200 (sm_100a).
"""

from __future__ import annotations

import argparse
import torch
import deep_gemm
import tile_kernels


def make_inputs(num_tokens: int, hidden: int = 5120, hc_mult: int = 4, device: str = "cuda"):
    torch.manual_seed(2026)
    x = torch.randn(num_tokens, hidden, dtype=torch.bfloat16, device=device)
    residual = torch.randn(num_tokens, hc_mult, hidden, dtype=torch.bfloat16, device=device)
    post_mix = torch.randn(num_tokens, hc_mult, 1, dtype=torch.float32, device=device) * 0.1
    comb_res_mix = torch.eye(hc_mult, dtype=torch.float32, device=device).unsqueeze(0).repeat(num_tokens, 1, 1)
    shifted_prev_mix = torch.randn(num_tokens, hc_mult, 1, dtype=torch.float32, device=device) * 0.1
    fn = torch.randn(hc_mult * (hc_mult + 2), hc_mult * hidden, dtype=torch.float32, device=device) * 0.02
    mix_scales = torch.ones(3, dtype=torch.float32, device=device) * 0.1
    mix_bases = torch.zeros(hc_mult * (hc_mult + 2), dtype=torch.float32, device=device)
    rmsnorm_weight = torch.ones(hidden, dtype=torch.bfloat16, device=device)
    return x, residual, post_mix, comb_res_mix, shifted_prev_mix, fn, mix_scales, mix_bases, rmsnorm_weight


def run_once(num_tokens: int, hidden: int = 5120, hc_mult: int = 4, emit_fp4: bool = True, emit_fp8: bool = True):
    x, residual, post_mix, comb_res_mix, shifted_prev_mix, fn, mix_scales, mix_bases, rmsnorm_weight = make_inputs(
        num_tokens, hidden, hc_mult
    )
    device = x.device
    new_residual = torch.empty_like(residual)
    new_prev_mix = torch.empty(num_tokens, hc_mult, 1, dtype=torch.float32, device=device)
    new_post_mix = torch.empty(num_tokens, hc_mult, 1, dtype=torch.float32, device=device)
    new_comb_res_mix = torch.empty(num_tokens, hc_mult, hc_mult, dtype=torch.float32, device=device)
    y_bf16 = torch.empty(num_tokens, hidden, dtype=torch.bfloat16, device=device)

    y_fp8 = y_gemm_sf = None
    if emit_fp8:
        y_fp8 = torch.empty(num_tokens, hidden, dtype=torch.float8_e4m3fn, device=device)
        m_pad = (num_tokens + 3) // 4 * 4
        y_gemm_sf = torch.empty(hidden // 128, m_pad, dtype=torch.int32, device=device).mT[:num_tokens]

    y_fp4 = y_fp4_sf = None
    if emit_fp4:
        y_fp4 = torch.empty(num_tokens, hidden // 2, dtype=torch.int8, device=device)
        y_fp4_sf = torch.empty(num_tokens, hidden // 128, dtype=torch.int32, device=device)

    def launch():
        deep_gemm.mega_mhc(
            x=x,
            residual=residual,
            shifted_prev_mix=shifted_prev_mix,
            post_mix=post_mix,
            comb_res_mix=comb_res_mix,
            fn=fn,
            mix_scales=mix_scales,
            mix_bases=mix_bases,
            hc_mult=hc_mult,
            hc_norm_eps=1e-20,
            hc_pre_eps=1e-20,
            hc_post_scale=1.0,
            sinkhorn_eps=1e-20,
            num_sinkhorn_iters=20,
            rmsnorm_weight=rmsnorm_weight,
            rmsnorm_eps=1e-6,
            rmsnorm_scale=1.0,
            new_residual=new_residual,
            new_prev_mix=new_prev_mix,
            new_post_mix=new_post_mix,
            new_comb_res_mix=new_comb_res_mix,
            y_bf16=y_bf16,
            y_fp8=y_fp8,
            y_gemm_sf=y_gemm_sf,
            y_fp4=y_fp4,
            y_fp4_sf=y_fp4_sf,
        )

    launch()
    torch.cuda.synchronize()
    return y_bf16, y_fp4, y_fp4_sf, launch


def bench_us(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e3 / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-bench", action="store_true", help="Skip timing loop (for compute-sanitizer)")
    args = parser.parse_args()
    print("=== Fused Mega-mHC -> MXFP4 Bit-Exactness & Latency Check ===", flush=True)
    token_list = (0, 1, 137, 256, 4096) if args.no_bench else (0, 1, 137, 256, 4096, 32768)
    for num_tokens in token_list:
        y_bf16, y_fp4, y_fp4_sf, launch_fused = run_once(num_tokens, emit_fp4=True, emit_fp8=True)
        if num_tokens == 0:
            print(f"  T={num_tokens:5d}: zero-token launch OK (no crash/OOB)", flush=True)
            continue
        ref_fp4 = torch.empty_like(y_fp4)
        ref_fp4_sf = torch.empty_like(y_fp4_sf)
        tile_kernels.quant.per_token_cast(
            y_bf16,
            "e2m1",
            32,
            round_sf=True,
            use_tma_aligned_col_major_sf=False,
            use_packed_ue8m0=True,
            out=(ref_fp4, ref_fp4_sf),
        )
        torch.cuda.synchronize()

        fp4_exact = bool(torch.equal(y_fp4, ref_fp4))
        sf_exact = bool(torch.equal(y_fp4_sf, ref_fp4_sf))
        assert fp4_exact and sf_exact, (
            f"Mismatch at T={num_tokens}: fp4_exact={fp4_exact} "
            f"(diff={(y_fp4 != ref_fp4).sum().item()}), "
            f"sf_exact={sf_exact} (diff={(y_fp4_sf != ref_fp4_sf).sum().item()})"
        )

        if args.no_bench:
            print(f"  T={num_tokens:5d}: y_fp4 exact={fp4_exact}, y_fp4_sf exact={sf_exact}", flush=True)
            continue

        # Compare latency against unfused Mega-mHC + per_token_cast
        y_bf16_u, _, _, launch_unfused_mhc = run_once(num_tokens, emit_fp4=False, emit_fp8=True)
        out_fp4_u = torch.empty_like(y_fp4)
        out_sf_u = torch.empty_like(y_fp4_sf)

        def launch_unfused():
            launch_unfused_mhc()
            tile_kernels.quant.per_token_cast(
                y_bf16_u,
                "e2m1",
                32,
                round_sf=True,
                use_tma_aligned_col_major_sf=False,
                use_packed_ue8m0=True,
                out=(out_fp4_u, out_sf_u),
            )

        t_unfused = bench_us(launch_unfused)
        t_fused = bench_us(launch_fused)
        print(
            f"  T={num_tokens:5d}: y_fp4 exact={fp4_exact}, y_fp4_sf exact={sf_exact} | "
            f"unfused={t_unfused:7.2f} us -> fused={t_fused:7.2f} us ({t_unfused / t_fused:.2f}x)",
            flush=True,
        )
    print("ALL TESTS PASSED (100.0000% bit-exact)", flush=True)


if __name__ == "__main__":
    main()
