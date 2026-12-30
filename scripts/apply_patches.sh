#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 /path/to/DeepInfer"
    exit 1
fi

DEEPINFER_DIR="$(cd "$1" && pwd)"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "[1/3] Checking and applying DeepGEMM W4A4 Mega-MoE patch..."
cd "$DEEPINFER_DIR/vendor/DeepGEMM"
git apply --check "$REPO_DIR/patches/deepgemm-09e7d8e-w4a4-mega-moe.patch"
git apply "$REPO_DIR/patches/deepgemm-09e7d8e-w4a4-mega-moe.patch"

echo "[2/3] Rebuilding and installing DeepGEMM..."
rm -rf build
touch csrc/python_api.cpp
MAX_JOBS="${MAX_JOBS:-32}" pip install --no-build-isolation --no-deps --force-reinstall .

echo "[3/3] Checking and applying DeepInfer W4A4 integration patch..."
cd "$DEEPINFER_DIR"
git apply --check "$REPO_DIR/patches/deepinfer-cdd32f0-w4a4-mega-moe.patch"
git apply "$REPO_DIR/patches/deepinfer-cdd32f0-w4a4-mega-moe.patch"

python3 -c '
import deep_gemm
assert hasattr(deep_gemm, "fp4_fp4_mega_moe"), "fp4_fp4_mega_moe missing!"
assert hasattr(deep_gemm._C, "fp4_fp4_mega_moe_inference"), "_C.fp4_fp4_mega_moe_inference missing!"
print("SUCCESS: DeepGEMM W4A4 Mega-MoE & DeepInfer patches applied cleanly.")
'
