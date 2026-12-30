#!/usr/bin/env bash
# End-to-end P3 CI verification suite for DeepInfer B300 W4A4 Mega-MoE + Fused Mega-mHC -> MXFP4
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEEPINFER_DIR="${1:-}"
SAN="${COMPUTE_SANITIZER:-compute-sanitizer}"

echo "=== [1/4] 1-GPU Fused Mega-mHC -> MXFP4 Bit-Exactness ==="
python3 -u "$REPO_ROOT/tests/test_mega_mhc_fp4.py" --no-bench

echo "=== [2/4] 1-GPU compute-sanitizer (memcheck + synccheck) ==="
"$SAN" --tool memcheck  --report-api-errors no --error-exitcode 1 python3 -u "$REPO_ROOT/tests/test_mega_mhc_fp4.py" --no-bench
"$SAN" --tool synccheck --report-api-errors no --error-exitcode 1 python3 -u "$REPO_ROOT/tests/test_mega_mhc_fp4.py" --no-bench
"$SAN" --tool memcheck  --report-api-errors no --error-exitcode 1 python3 -u "$REPO_ROOT/tests/test_p3_kernel_edge_cases.py" --world-size 1 --sanitizer-mode
"$SAN" --tool synccheck --report-api-errors no --error-exitcode 1 python3 -u "$REPO_ROOT/tests/test_p3_kernel_edge_cases.py" --world-size 1 --sanitizer-mode

echo "=== [3/4] 4-GPU Kernel Edge-Cases (0-token, hot-skew wrap-around, boundaries, EPLB stats, MLOPart) ==="
python3 -u "$REPO_ROOT/tests/test_p3_kernel_edge_cases.py" --world-size 4

if [ -n "$DEEPINFER_DIR" ] && [ -n "${DEEPINFER_MODEL_DIR:-}" ]; then
  echo "=== [4/4] 4-GPU Full DeepInfer Asymmetric DP + Idle Rank + Live EPLB Rearrangement Soak ==="
  cd "$DEEPINFER_DIR"
  DEEPINFER_MOE_W4A4=1 DEEPINFER_MOE_W4A4_MIN_TOKENS=256 DEEPINFER_MOE_W4A4_POLICY=auto \
    DEEPINFER_MOE_W4A4_SKIP_LAYERS="0,39" DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=8 \
    SOAK_TAG=ci_prefill_skip python3 -u "$REPO_ROOT/tests/test_p3_eplb_soak.py"
  DEEPINFER_MOE_W4A4=1 DEEPINFER_MOE_W4A4_MIN_TOKENS=0 DEEPINFER_MOE_W4A4_POLICY=all \
    DEEPINFER_MOE_W4A4_SKIP_LAYERS="0,39" DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=8 \
    SOAK_TAG=ci_all_skip python3 -u "$REPO_ROOT/tests/test_p3_eplb_soak.py"
else
  echo "=== [4/4] Skipping full-model EPLB soak (pass /path/to/DeepInfer and DEEPINFER_MODEL_DIR to enable) ==="
fi

echo "=== ALL P3 CI GATES PASSED ==="
