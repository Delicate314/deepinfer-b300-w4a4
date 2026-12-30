# DeepInfer B300 (`sm_103a`) Native W4A4 (`MXFP4×MXFP4`) Mega-MoE

Zero-weight-modification, online dynamic `MXFP4` activation quantization (`per-token, block=32, e2m1 + ue8m0`) with native NVIDIA Blackwell Ultra **B300 (`sm_103a`)** fused **`W4A4 Mega-MoE`** (`tcgen05.mma.cta_group::2.kind::mxf4`) and **fused `Mega-mHC -> MXFP4`** kernels for **DeepSeek-V4.1-Flash-1214**, built on top of [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) (`cdd32f0`) and [deepseek-ai/DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) (`09e7d8e`).

Supported models:
- DeepSeek-V4.1-Flash (`DeepSeek-V4.1-Flash-1214`, untouched native `MXFP4` routed experts + untouched native `MXFP8` shared expert)

Supported features:
- Native `sm100_fp4_fp4_mega_moe_inference` (`BLOCK_K=256`, `UMMA_K=64`, `SF_BLOCK_K=2`, fused `SwiGLU -> E2M1` L1 epilogue, halved NVLink dispatch)
- Fused `Mega-mHC -> MXFP4` epilogue (`y_fp4, y_fp4_sf` emitted directly alongside `y_bf16` / `y_fp8` in one kernel launch)
- EP-group-safe dynamic routing policy (`DEEPINFER_MOE_W4A4_POLICY=auto|all|prefill|threshold`) synchronized with DeepInfer's DP scheduler vote (CUDA-Graph safe, zero deadlock under idle placeholder DP ranks)
- Per-layer W4A8 fallback (`DEEPINFER_MOE_W4A4_SKIP_LAYERS="0,39"`) and automatic non-256-aligned shape guard
- Unified max-spec `SymmetricBuffer` allocation (`-24.2%` symmetric VRAM in Pure W4A4; `0%` redundant symmetric VRAM in Hybrid/Skip-Edge)
- Full compatibility with `EPLB` live expert rearrangement, `MLOPart` localized weights, `DSpark` (`nextn=3`), and Decoder SWA bounded replay (`yoco_clip=140`)

Supported hardware:
- NVIDIA B300 (`sm_103a`) / SM100 GPUs (CUDA >= 13.2)

---

## Performance benchmarks

Aligned with upstream [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer#performance-benchmarks) sweep parameters (`EP4DP4`, `384+32` experts, `context_length=131,072`, `non_cached_tokens=4,096`, `yoco_clip=140`, `nextn=3` fixed, `per-token draft acceptance 75% → τ=3.25`). All points are measured on 4× NVIDIA B300 (`sm_103a`) with real 510 GB weights + 203 GB host RAM Engram.

| Hardware & Topology | Prefill | Decode |
| :---: | :---: | :---: |
| 4× NVIDIA B300 (`EP4DP4`, `131K` ctx) | [![Prefill: non-cached input throughput vs. latency](docs/images/prefill_pareto_b300_w4a4.png)](docs/images/prefill_pareto_b300_w4a4.png) | [![Decode: output throughput vs. interactivity](docs/images/decode_pareto_b300_w4a4.png)](docs/images/decode_pareto_b300_w4a4.png) |

### Prefill Comparison (`EP4DP4`, `384+32` experts, `context 131,072`, `Decoder Bounded Replay 140`)

> **Apples-to-apples 4-GPU topology**: Official SM100/B200 figures are sub-pixel digitized from upstream `deepseek-ai/DeepInfer@cdd32f0` [`doc/images/prefill_pareto.png`](results/official_deepinfer_sm100_reference.json).

| `prefill_batch_size` | Official DeepInfer<br>SM100/B200 `EP4` (`W4A8`) | B300 `EP4` `W4A8`<br>(Baseline) | B300 `EP4` `W4A4`<br>(Pure + Fused mHC) | B300 `EP4` `W4A4`<br>(Prod Default: `prefill`, `skip=0,39`) | Pure W4A4 vs.<br>Official B200 |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4,096** | ~68,610 tok/s (~59.7 ms) | 71,266 (57.5 ms) | **73,725 (55.6 ms)** | **72,859 (56.2 ms)** | **+7.5%** |
| **8,192** | ~78,929 tok/s (~103.8 ms) | 82,544 (99.2 ms) | **93,851 (87.3 ms)** | **93,659 (87.5 ms)** | **+18.9%** |
| **16,384** | ~85,852 tok/s (~190.8 ms) | 89,172 (183.7 ms) | **102,028 (160.6 ms)** | **102,358 (160.1 ms)** | **+18.8%** |
| **32,768** | ~87,963 tok/s (~372.5 ms) | 91,688 (357.4 ms) | **107,204 (305.7 ms)** | **106,936 (306.4 ms)** | **+21.9%** |
| **65,536** | **~88,035 tok/s** (~744.4 ms) | 93,211 (703.1 ms) | **109,232 (600.0 ms)** | **108,621 (603.4 ms)** | **+24.1%** |

### Decode Comparison (`context 131,072`, `nextn=3` fixed, `draft_acceptance=75% → τ=3.25`)

> **Topology note**: Decode is HBM-weight-bandwidth bound at small/medium batches (`EP4` holds **104 routed experts/GPU**, `EP8` holds **52 experts/GPU**, and `EP64 NVL72` holds **7 experts/GPU**). Official SM100 `EP8` and `EP64` figures are digitized from upstream `doc/images/wide_ep_decode_pareto.png` and `doc/images/decode_pareto.png` ([reference JSON](results/official_deepinfer_sm100_reference.json)).

| `decode_num_requests` | B300 `EP4` `W4A8`<br>(104e/GPU) | B300 `EP4` `W4A4` Pure<br>(104e/GPU) | B300 `EP4` `W4A4` Prod Default<br>(104e/GPU, `prefill`, `skip=0,39`) | Official SM100 `EP8`<br>(52e/GPU, ref) | Official SM100 `EP64`<br>(7e/GPU NVL72, ref) |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **8** | 187.3 u / 1,498 /GPU | 183.0 u / 1,464 /GPU (-2.3%) | **188.7 u / 1,510 /GPU (+0.8%)** | ~238.5 u / ~1,908 /GPU | ~352.5 u / ~2,820 /GPU |
| **16** | 171.2 u / 2,739 /GPU | 169.7 u / 2,715 /GPU (-0.9%) | **171.2 u / 2,739 /GPU (0.0%)** | ~230.1 u / ~3,681 /GPU | ~339.2 u / ~5,427 /GPU |
| **32** | 166.3 u / 5,321 /GPU | 163.5 u / 5,231 /GPU (-1.7%) | **165.0 u / 5,281 /GPU (-0.7%)** | ~220.1 u / ~7,044 /GPU | ~327.5 u / ~10,479 /GPU |
| **64** | 152.5 u / 9,760 /GPU | 152.0 u / 9,726 /GPU (-0.3%) | **152.1 u / 9,737 /GPU (-0.2%)** | ~197.8 u / ~12,657 /GPU | ~282.1 u / ~18,055 /GPU |
| **128** | 123.2 u / 15,770 /GPU | **127.9 u / 16,371 /GPU (+3.8%)** | 123.6 u / 15,820 /GPU (+0.3%) | ~150.1 u / ~19,218 /GPU | ~186.7 u / ~23,901 /GPU |
| **256** | 86.1 u / 22,044 /GPU | **93.8 u / 24,019 /GPU (+9.0%)** | 86.2 u / 22,064 /GPU (+0.1%) | ~97.7 u / ~25,016 /GPU | ~108.4 u / ~27,761 /GPU |

*(Units: `u` = Per-User Speed in `tokens/s/user`; `/GPU` = Output Throughput in `tokens/s/GPU`. Notice that at `b=256`, 4×B300 `EP4` W4A4 achieves **`24,019 tok/s/GPU`**, nearly matching 8-GPU SM100 `EP8` `~25,016 tok/s/GPU` with half the GPUs and twice the experts per GPU.)*

- **Standalone 4-GPU Mega-MoE kernel**: `4,019 TFLOPS` (`1.47×` vs W4A8) at `M=8192`, **`4,317 TFLOPS` (`1.49×` vs W4A8)** at `M=32768`; NVLink `SymmetricBuffer` reduced by **24.2%** (`3.55 → 2.69 GiB` at 32K) in Pure W4A4.
- **Fused `Mega-mHC -> MXFP4` kernel**: `31.6 → 15.3 us` (**`2.06×`**) at `T=256`, 100.0000% bit-exact (`tests/test_mega_mhc_fp4.py`).

---

## Evaluation benchmarks

Aligned with [DeepInfer `eval/README.md`](https://github.com/deepseek-ai/DeepInfer/blob/main/eval/README.md) deterministic rule-based evaluation plus production quality & stability gates:

### Reasoning benchmarks (Rule judge, `T=0.0`, single-sample `Pass@1`)

| Benchmark | Tasks | Eval Path | B300 W4A8 Pass@1 | B300 W4A4 Pass@1 | Delta |
| :--- | ---: | :--- | ---: | ---: | ---: |
| AIME 2026 | 30 | Fused `Mega-MoE` | 83.3% (25/30) | **90.0% (27/30)** | +6.7 pp |
| GPQA Diamond (subset) | 40 | Fused `Mega-MoE` | 77.5% (31/40) | **77.5% (31/40)** | 0.0 pp |
| GSM8K (subset) | 40 | Fused `Mega-MoE` | 97.5% (39/40) | **97.5% (39/40)** | 0.0 pp |
| **Fused-Kernel Sanity Total** | **110** | Fused `Mega-MoE` | **86.4% (95/110)** | **88.2% (97/110)** | **+1.8 pp** |
| Full Suite (`GSM8K-100` + `GPQA-198` + `AIME-30`) | 328 | Grouped MXFP4 | 86.9% (285/328) | 86.6% (284/328) | -0.3 pp |

### Production quality gates (4×B300 `EP4DP4`, fused kernels — `eval/eval_p2_production_gates.py`)

| Gate | B300 W4A8 | W4A4 Pure (`policy=all`) | W4A4 Hybrid (`policy=prefill`) | **W4A4 `skip=0,39` (Recommended)** |
| :--- | :---: | :---: | :---: | :---: |
| **128K Multi-Needle NIAH** (`8K–120K`, 48 needles) | 100.0% (48/48) | 100.0% (48/48) | **100.0% (48/48)** *(0 KV mismatch)* | **100.0% (48/48)** |
| **Strict Raw JSON & Multi-Tool Calling** (28 cases) | 100.0% (28/28) | 100.0% (28/28) | 100.0% (28/28) | **100.0% (28/28)** |
| **Executable Python Code Gen** (24 unit-tested tasks) | 100.0% (24/24) | 95.8% (23/24) | 95.8% (23/24) | **100.0% (24/24)** |
| **High-Temp (`T=0.8`) EOS Stability** (48 runs) | 1/48 early, 3 loops | 1/48 early, 1 loop | 1/48 early, 0 loops | **0/48 early (0.0%), 0 loops** |

- **Divergent / Open-Ended Creative Side-by-Side (12 prompts × `T=0.0` & `T=0.8`, 24 pairs)**: verbatim outputs and lexical metrics in [results/side_by_side_24_outputs.md](results/side_by_side_24_outputs.md).

### Stability & sanitizer verification (P3 — `scripts/run_p3_ci.sh`)

| Verification Suite | Coverage | Result |
| :--- | :--- | :---: |
| **`compute-sanitizer` (`memcheck` + `synccheck`)** | `Mega-mHC -> MXFP4` (`T=0..4096`) & `W4A4 Mega-MoE` (`M=0..512`, masked & hot skew) | **0 errors (4/4 pass)** |
| **4-GPU Kernel Edge Cases & `MLOPart`** | 0-token asymmetric ranks, all-0 ranks, 98,304-route single-rank ring wrap-around, 12 unaligned boundaries, exact EPLB `recv_stats`, `deep_gemm.localize(w)` | **19/19 pass (100.000% bit-exact)** |
| **4-GPU Full-Engine Asymmetric DP + Live `EPLB` Soak** | Real 510 GB weights, Rank 1 = 100% idle placeholder (`0` reqs), Rank 0 = 12K chunked prefill, live EPLB rearrangement every 8 steps | **40/40 (`prefill`) & 40/40 (`all`), 0 deadlocks** |

---

## Getting started

### 1. Apply patches & build DeepGEMM

```bash
./scripts/apply_patches.sh /path/to/DeepInfer
```

### 2. Recommended production configurations (zero weight modification)

```bash
# Profile A — Unified Colocated Serving (Recommended Default)
# Zero small-batch Decode regression, +16.5% Prefill, 100% pass across all P2/P3 gates, EP deadlock-free
export DEEPINFER_MOE_W4A4=1
export DEEPINFER_MOE_W4A4_POLICY=prefill
export DEEPINFER_MOE_W4A4_SKIP_LAYERS="0,39"

# Profile B — Disaggregated Prefill Pool or High-Concurrency Decode Pool (b >= 128)
# Peak +17.2% Prefill (109.2K tok/s/GPU), +9.0% Decode @ b=256 (24.0K tok/s/GPU), -24.2% SymmBuffer VRAM
export DEEPINFER_MOE_W4A4=1
export DEEPINFER_MOE_W4A4_POLICY=all
export DEEPINFER_MOE_W4A4_SKIP_LAYERS="0,39"   # or "" for max speed & minimal SymmBuffer

# Instant Zero-Risk Rollback to upstream W4A8
export DEEPINFER_MOE_W4A4=0
```

### 3. Reproduce benchmarks, Pareto plots & P3 CI

```bash
# Run DeepInfer EP4DP4 E2E benchmark
DEEPINFER_MOE_W4A4=1 DEEPINFER_MOE_W4A4_POLICY=prefill DEEPINFER_MOE_W4A4_SKIP_LAYERS="0,39" \
  DEEPINFER_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 \
  ./scripts/run_e2e_benchmark.sh /path/to/DeepInfer

# Plot DeepInfer-style Prefill & Decode Pareto comparison PNGs (τ=3.25)
python3 scripts/plot_pareto_compare.py --mode prefill \
  --official_ref_json results/official_deepinfer_sm100_reference.json \
  --series "B300 W4A8 (DeepInfer baseline)=results/deepinfer_ep4_b300_w4a8_results.jsonl,results/deepinfer_ep4_b300_w4a8_fill.jsonl" \
  --series "B300 W4A4 (Pure + Fused Mega-mHC)=results/deepinfer_ep4_b300_p1_pure_results.jsonl,results/deepinfer_ep4_b300_p1_pure_fill.jsonl" \
  --series "B300 W4A4 (Prod Default: policy=prefill, skip=0,39)=results/deepinfer_ep4_b300_p3_prod_default_results.jsonl" \
  --out docs/images/prefill_pareto_b300_w4a4.png

# Run full P3 CI gate (bit-exactness, compute-sanitizer, 4-GPU edge cases, live EPLB soak)
DEEPINFER_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214 ./scripts/run_p3_ci.sh /path/to/DeepInfer
```

---

## Repository layout

```text
.
├── patches/
│   ├── deepgemm-09e7d8e-w4a4-mega-moe.patch     # Native sm100_fp4_fp4_mega_moe + fused Mega-mHC->MXFP4
│   └── deepinfer-cdd32f0-w4a4-mega-moe.patch    # DeepInfer integration (EP-safe policy, unified SymmBuffer, hc fusion)
├── kernels/
│   ├── sm100_fp4_fp4_mega_moe_inference.cuh     # B300 MXF4 fused Mega-MoE CUDA kernel
│   ├── sm100_fp4_fp4_mega_moe_inference.hpp     # Host TMA descriptors & JIT launch wrapper
│   ├── sm100_mega_mhc_forward.cuh               # Fused Mega-mHC epilogue with direct MXFP4 output
│   └── sm100_mega_mhc_inference.cuh             # Mega-mHC inference kernel with optional FP4 outputs
├── scripts/
│   ├── apply_patches.sh                         # Apply patches & rebuild DeepGEMM
│   ├── run_microbench.sh                        # 4-GPU bit-exactness check + standalone TFLOPS microbench
│   ├── run_e2e_benchmark.sh                     # 4-GPU EP4DP4 E2E benchmark launcher
│   ├── plot_pareto_compare.py                   # DeepInfer-aligned multi-curve Pareto plotter (τ=3.25)
│   └── run_p3_ci.sh                             # Full P3 CI gate (sanitizer + 4-GPU edge cases + live EPLB soak)
├── tests/
│   ├── check_w4a4_bitexact.py                   # 100.0000% bit-exact Mega-MoE check vs FP32->E2M1 ref
│   ├── test_w4a4_mega_moe.py                    # Multi-block_m correctness & TFLOPS microbenchmark
│   ├── test_mega_mhc_fp4.py                     # 100.0000% bit-exactness & latency check for Mega-mHC->MXFP4
│   ├── test_p3_kernel_edge_cases.py             # 19-case 4-GPU edge/skew/wrap-around/EPLB-stats/MLOPart suite
│   └── test_p3_eplb_soak.py                     # 4-GPU asymmetric DP + idle rank + live EPLB rearrangement soak
├── eval/
│   ├── eval_v41_w4a4_accuracy.py                # 328-task GSM8K/GPQA/AIME + WikiText-2 PPL evaluator
│   ├── eval_w4a8_vs_w4a4_side_by_side.py        # Fused W4A8 vs W4A4 scores + 12 divergent prompts evaluator
│   └── eval_p2_production_gates.py              # P2 4-gate suite (128K NIAH, Tool-Calling, Code, T=0.8 EOS)
├── results/                                     # Raw JSONL/JSON logs (P0/P1/P2/P3) & 24-pair verbatim outputs
└── docs/
    ├── images/                                  # DeepInfer-style Prefill & Decode Pareto comparison PNGs
    ├── b300_w4a4_mega_moe_report.md             # P0 kernel architecture, trace breakdown & divergent analysis
    ├── p1_p2_production_readiness_report.md     # P1 fusion/hybrid closure & P2 4-mode quality gate report
    ├── p3_stability_ci_report.md                # P3 EP-safety fix, compute-sanitizer, EPLB/MLOPart & Pareto report
    └── production_roadmap.md                    # P0–P3 completed production hardening checklist
```
