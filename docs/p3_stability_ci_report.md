# P3 Production Stability, Distributed Safety, Sanitizer & Official Pareto Report

**Hardware**: 4× NVIDIA B300 (`sm_103a`, 288 GB HBM3e, NVLink, RoCEv2 GDAKI)
**Model**: `DeepSeek-V4.1-Flash-1214` (510 GB real weights + 203 GB host RAM Engram)

---

## 1. Critical Distributed Safety Fix Discovered During P3 Audit

### Root Cause
In `DeepInfer` multi-GPU `EP/DP` serving (`csrc/engine/scheduler.hpp`), the C++ scheduler performs a **DP-group vote** on every step so all ranks agree globally on `input_metadata.is_prompt` (`True` = Prefill step, `False` = Decode step), **but per-rank `num_tokens` is NOT identical across DP ranks**:
- An idle DP rank executes a 1-token placeholder (`is_placeholder=True`, `num_tokens=1`) while busy DP ranks run large prefill chunks (`num_tokens=8192`) or large Decode CUDA graphs (`b=128`).
- Because `Mega-MoE` is an NVLink collective kernel where all ranks in `ep_group` directly read/write each other's symmetric buffers, any local per-rank branch (`num_tokens > w4a4_min_tokens`) could cause Rank 0 to launch `fp4_fp4_mega_moe` (4-bit payload, `shared=0`) while Rank 1 launches `fp8_fp4_mega_moe` (8-bit payload, `shared=1`), triggering an immediate NVLink protocol mismatch / deadlock.
- Similarly, in Pure W4A4 (`MIN_TOKENS=0`), `0 > 0 == False` would have misrouted a `0`-token rank into `fp8_fp4_mega_moe`.

### Fix (`decoder_layer.py`, `hc.py`, `mlp.py`)
1. Propagated `input_metadata.is_prompt` through `ffn_norm_forward` → `fused_norm_cast_kwargs` → `_should_use_w4a4(num_tokens, is_prompt)`.
2. Introduced EP-group-safe **`DEEPINFER_MOE_W4A4_POLICY`** (`auto | all | prefill | threshold`):
   - `all`: Unconditionally uses `fp4_fp4_mega_moe` on all steps including `num_tokens == 0` and placeholder ranks (`100%` EP-consistent).
   - `prefill`: Uses `fp4_fp4_mega_moe` when `input_metadata.is_prompt == True` (globally DP-voted across all EP ranks) and fused `fp8_fp4_mega_moe` when `is_prompt == False` (`100%` CUDA-Graph-safe under arbitrary per-rank Decode batch sizes).
   - `auto` (default): Resolves to `all` when `MIN_TOKENS <= 0`, automatically upgrades to EP-safe `prefill` when `MIN_TOKENS > 0` and `ep_size > 1`, and allows `threshold` when `ep_size == 1`.

---

## 2. `compute-sanitizer` Verification (`memcheck` + `synccheck`)

All tests were executed on NVIDIA B300 (`sm_103a`, CUDA 13.2) with `--error-exitcode 1`:

| Kernel Under Test | Workload Coverage | `memcheck` | `synccheck` | Bit-Exactness |
| :--- | :--- | :---: | :---: | :---: |
| **`Mega-mHC -> MXFP4`** (`tests/test_mega_mhc_fp4.py --no-bench`) | `T ∈ {0, 1, 137, 256, 4096}` | **0 errors** | **0 errors** | **100.0000%** |
| **`W4A4 Mega-MoE`** (`tests/test_p3_kernel_edge_cases.py --world-size 1 --sanitizer-mode`) | `M ∈ {0, 1, 17, 64, 256, 512}` (random, 25% masked `-1`, 100% single-expert hot skew) | **0 errors** *(with `--report-api-errors no`)* | **0 errors** | **100.0000%** |

*Notes*:
- `--report-api-errors no` filters harmless `cudaGetDriverEntryPointByVersion` probes issued by NCCL 2.32 during init while strictly enforcing zero GPU memory/bounds/alignment/sync faults.
- `compute-sanitizer --tool racecheck` is known to emit false positives on Blackwell SM100 async TMA/`mbarrier` shared-memory proxies inside upstream DeepGEMM kernels (`store_fp4_and_pack_sf` writes exclusively to global memory and introduces zero shared-memory accesses).

---

## 3. 4-GPU Kernel Edge-Case, Skew/Wrap-Around & `MLOPart` Matrix

Executed via `tests/test_p3_kernel_edge_cases.py --world-size 4` (`E=416, H=5120, I=2304, K=6`):

| Test Category | Cases Tested | Exact Match (`torch.equal`) | Max Error | EPLB `recv_stats` Exact |
| :--- | :--- | :---: | :---: | :---: |
| **Asymmetric `0`-Token Ranks** | `asym_zero_ranks_0_2` (`[0, 137, 0, 513]`), `asym_placeholder_mix` (`[1, 2048, 0, 17]` + 25% masked), `all_ranks_zero` (`[0, 0, 0, 0]`) | **100.0000%** (3/3) | `0.000000` | **100% Exact** |
| **Extreme Hot-Expert Skew & NVLink Ring Wrap-Around** | `hot_skew_wrap_M2048` (**49,152** routes into Rank 0 experts 0..5), `hot_skew_wrap_M4096` (**98,304** routes into Rank 0 only) | **100.0000%** (2/2) | `0.000000` | **100% Exact** |
| **Unaligned & Boundary Token Sweep** | `M ∈ {1, 7, 15, 16, 17, 31, 32, 127, 255, 256, 257, 513}` + 25% masked `-1` routing | **100.0000%** (12/12) | `0.000000` | **100% Exact** |
| **`MLOPart` Localized Weights** | `deep_gemm.localize(w)` across B300 chiplet locality domains (`mlopart_M64_masked_mix`, `mlopart_M1024_hot_rank0_only`) | **100.0000%** (2/2) | `0.000000` | **100% Exact** |
| **Total** | **19/19 4-GPU Cases** | **100.0000%** | **`0.000000`** | **19/19 Exact** |

---

## 4. 4-GPU Full-Engine Asymmetric DP + Idle Rank + Live `EPLB` Soak Test

Executed via `tests/test_p3_eplb_soak.py` on real 510 GB `DeepSeek-V4.1-Flash-1214` weights (`max_num_batched_tokens=4096` to force multi-chunk prefill on 8K–12K prompts, `enable_eplb=True`, `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=8`):

- **Asymmetric DP Traffic**: Rank 0 = 12 prompts (15 tok to 12K chunked prefill), **Rank 1 = 0 prompts (100% idle `is_placeholder=True` across all steps)**, Rank 2 = 2 prompts, Rank 3 = 6 prompts, run across 2 consecutive waves (40 deterministic verification outputs per mode).
- **Live EPLB Swaps Verified in Logs**: Multiple live `[EPLB] rearranged: experts/gpu=104` (main 40 layers, `rank_balance=0.970–0.9997`) and `experts/gpu=40` (DFlash layers) weight swaps completed cleanly mid-generation over NVLink.

| Configuration | Live EPLB Swaps | Idle Rank 1 Deadlocks | Verification Pass Rate | Results Log |
| :--- | :---: | :---: | :---: | :--- |
| **`POLICY=prefill, SKIP_LAYERS="0,39"`** (via `MIN_TOKENS=256, POLICY=auto`) | Yes (5+ waves) | **0** | **40/40 (100.0%)** | `results/p3_soak_prefill_skip.json` |
| **`POLICY=all, SKIP_LAYERS="0,39"`** | Yes (5+ waves) | **0** | **40/40 (100.0%)** | `results/p3_soak_all_skip.json` |

---

## 5. DeepInfer-Aligned Official Pareto Sweep vs. Upstream SM100/B200 (131K ctx, `τ=3.25`)

Rendered with `scripts/plot_pareto_compare.py` matching upstream `examples/sweep/plot_pareto.py` axes and formulas (official upstream SM100 reference points stored in [`results/official_deepinfer_sm100_reference.json`](../results/official_deepinfer_sm100_reference.json)):

### 5.1 Prefill (`EP4DP4`, identical 4-GPU topology, `Decoder Bounded Replay 140`)
- Chart: [`docs/images/prefill_pareto_b300_w4a4.png`](images/prefill_pareto_b300_w4a4.png)

| `prefill_batch_size` | Official SM100/B200 (`EP4`, `W4A8`) | B300 `EP4` `W4A8` | B300 `EP4` `W4A4` Pure | B300 `EP4` `W4A4` Prod Default (`prefill`, `skip=0,39`) | Pure W4A4 vs. Official B200 |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4,096** | ~68,610 (~59.7 ms) | 71,266 (57.5 ms) | **73,725 (55.6 ms)** | **72,859 (56.2 ms)** | **+7.5%** |
| **8,192** | ~78,929 (~103.8 ms) | 82,544 (99.2 ms) | **93,851 (87.3 ms)** | **93,659 (87.5 ms)** | **+18.9%** |
| **16,384** | ~85,852 (~190.8 ms) | 89,172 (183.7 ms) | **102,028 (160.6 ms)** | **102,358 (160.1 ms)** | **+18.8%** |
| **32,768** | ~87,963 (~372.5 ms) | 91,688 (357.4 ms) | **107,204 (305.7 ms)** | **106,936 (306.4 ms)** | **+21.9%** |
| **65,536** | ~88,035 (~744.4 ms) | 93,211 (703.1 ms) | **109,232 (600.0 ms)** | **108,621 (603.4 ms)** | **+24.1%** |

### 5.2 Decode (`context 131,072`, `nextn=3`, `τ=3.25`)
- Chart: [`docs/images/decode_pareto_b300_w4a4.png`](images/decode_pareto_b300_w4a4.png)

| `decode_num_requests` | B300 `EP4` `W4A8` (104e/GPU) | B300 `EP4` `W4A4` Pure (104e/GPU) | B300 `EP4` `W4A4` Prod Default (104e/GPU) | Official SM100 `EP8` (52e/GPU, ref) | Official SM100 `EP64` (7e/GPU, ref) |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **8** | 187.3 u / 1,498 /GPU | 183.0 u / 1,464 /GPU (-2.3%) | **188.7 u / 1,510 /GPU (+0.8%)** | ~238.5 u / ~1,908 /GPU | ~352.5 u / ~2,820 /GPU |
| **16** | 171.2 u / 2,739 /GPU | 169.7 u / 2,715 /GPU (-0.9%) | **171.2 u / 2,739 /GPU (0.0%)** | ~230.1 u / ~3,681 /GPU | ~339.2 u / ~5,427 /GPU |
| **32** | 166.3 u / 5,321 /GPU | 163.5 u / 5,231 /GPU (-1.7%) | **165.0 u / 5,281 /GPU (-0.7%)** | ~220.1 u / ~7,044 /GPU | ~327.5 u / ~10,479 /GPU |
| **64** | 152.5 u / 9,760 /GPU | 152.0 u / 9,726 /GPU (-0.3%) | **152.1 u / 9,737 /GPU (-0.2%)** | ~197.8 u / ~12,657 /GPU | ~282.1 u / ~18,055 /GPU |
| **128** | 123.2 u / 15,770 /GPU | **127.9 u / 16,371 /GPU (+3.8%)** | 123.6 u / 15,820 /GPU (+0.3%) | ~150.1 u / ~19,218 /GPU | ~186.7 u / ~23,901 /GPU |
| **256** | 86.1 u / 22,044 /GPU | **93.8 u / 24,019 /GPU (+9.0%)** | 86.2 u / 22,064 /GPU (+0.1%) | ~97.7 u / ~25,016 /GPU | ~108.4 u / ~27,761 /GPU |
