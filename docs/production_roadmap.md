# Production Hardening Roadmap (P0 → P3)

All P0–P3 engineering, quality, stability, and CI verification gates are **completed** on 4× NVIDIA B300 (`sm_103a`) with real `DeepSeek-V4.1-Flash-1214` weights.

---

## P0 — Verified PoC Baseline (Completed)
- [x] Native B300 (`sm_103a`) `MXF4` (`tcgen05.mma.cta_group::2.kind::mxf4`) fused `Mega-MoE` kernel (`BLOCK_K=256`, `UMMA_K=64`, `SF_BLOCK_K=2`, fused `SwiGLU -> E2M1` L1 epilogue, linear 32B/row TMA store, halved NVLink dispatch).
- [x] 100.0000% bit-exact verification (`calc_diff = 0.0`, `max_err = 0.0`) on 4×B300 across `block_m ∈ {16, 32, 128, 192, 240}`, `shared=0/1`, `masked_ratio=0.15`.
- [x] 4-GPU `EP4DP4` real-weight DeepInfer E2E benchmark (`131K` ctx, `yoco_clip=140`, `nextn=3`).
- [x] 328-task reasoning accuracy (`-0.30 pp`), fused-kernel 110-task sanity (`+1.82 pp`), and 24-pair divergent/open-ended creative output inspection.

---

## P1 — Performance Closure & Memory Cleanup (Completed)
See [docs/p1_p2_production_readiness_report.md](p1_p2_production_readiness_report.md).

- [x] **Unified Max-Spec `SymmBuffer` Allocation (`userbuffer.py` + `deepseek.py`)**: Single backing symmetric allocation shared across all MoE specs (zero redundant symmetric VRAM; `-24.2%` in Pure W4A4).
- [x] **Fused Online MXFP4 (`e2m1 + ue8m0`) Cast into `Mega-mHC` (`DeepGEMM` + `hc.py`)**: Eliminates all 40 standalone `per_token_cast` launches; 100.0000% bit-exact (`tests/test_mega_mhc_fp4.py`), `2.06×` faster at `T=256` (`31.6 → 15.3 us`), lifting `64K` Prefill to **`109,232 tok/s/GPU` (`+17.2%`)**.
- [x] **Adaptive Routing, Per-Layer Fallback & Non-256-Aligned Guard (`mlp.py`)**: Implemented `DEEPINFER_MOE_W4A4_POLICY`, `DEEPINFER_MOE_W4A4_MIN_TOKENS`, `DEEPINFER_MOE_W4A4_SKIP_LAYERS`, and automatic W4A8 fallback for non-256-aligned shapes.

---

## P2 — Production Quality Gates (Completed)
See [docs/p1_p2_production_readiness_report.md](p1_p2_production_readiness_report.md) (`eval/eval_p2_production_gates.py`).

- [x] **Gate 1 — 128K Multi-Needle Retrieval (`8K–120K`, 48 needles)**: **100.0% (`48/48` recall, `16/16` strict JSON exact)** across all 4 modes including Hybrid `Prefill=W4A4 / Decode=W4A8` (**zero 120K KV-cache mismatch**).
- [x] **Gate 2 — Strict Raw JSON & Multi-Tool Function Calling (28 cases)**: **100.0% (`28/28`)** across all 4 modes.
- [x] **Gate 3 — Executable Python Code Generation (24 tasks)**: **`24/24 (100.0%)`** with `SKIP_LAYERS="0,39"` (`23/24` without).
- [x] **Gate 4 — High-Temperature (`T=0.8`) EOS Stability (48 runs)**: **`0/48 (0.0%)` premature EOS, `0` loops** with `SKIP_LAYERS="0,39"`.

---

## P3 — Production Stability, Sanitizer & Official Pareto Alignment (Completed)
See [docs/p3_stability_ci_report.md](p3_stability_ci_report.md).

- [x] **EP-Group Distributed Deadlock Prevention (`decoder_layer.py`, `hc.py`, `mlp.py`)**: Synchronized hybrid routing with DeepInfer's DP-voted `input_metadata.is_prompt` (`DEEPINFER_MOE_W4A4_POLICY=prefill`) and fixed `num_tokens == 0` routing in `all` mode.
- [x] **`compute-sanitizer` Verification (`memcheck` + `synccheck`)**: **0 errors (4/4 pass)** across `Mega-mHC -> MXFP4` (`T=0..4096`) and `W4A4 Mega-MoE` (`M=0..512`, masked & single-expert skew).
- [x] **4-GPU Extreme Edge-Case, Skew/Wrap-Around & `MLOPart` Verification (`tests/test_p3_kernel_edge_cases.py`)**: **19/19 pass (100.000% bit-exact, `max_err=0.0`, exact EPLB `recv_stats`)**, including `0`-token ranks, 98,304-route single-rank NVLink ring wrap-around, 12 unaligned boundaries, and `deep_gemm.localize(w)` across B300 chiplets.
- [x] **4-GPU Full-Engine Asymmetric DP + Idle Rank + Live `EPLB` Soak (`tests/test_p3_eplb_soak.py`)**: **40/40 (`POLICY=prefill, SKIP=0,39`)** and **40/40 (`POLICY=all, SKIP=0,39`)**, 0 deadlocks with Rank 1 100% idle placeholder and 5+ live EPLB weight rearrangements mid-generation.
- [x] **DeepInfer-Aligned Official Pareto Sweep & CI Script (`scripts/plot_pareto_compare.py`, `scripts/run_p3_ci.sh`)**: Full `4K–64K` Prefill & `b=8–256` (`τ=3.25`) Decode Pareto comparison charts rendered and verified.
