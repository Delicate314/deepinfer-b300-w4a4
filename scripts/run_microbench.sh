#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=== [1/2] 4-GPU 100% Bit-Exact Verification (FP32->E2M1 ref) ==="
python3 "$REPO_DIR/tests/check_w4a4_bitexact.py"

echo "=== [2/2] 4-GPU Multi-block_m Correctness + Speedup Benchmark ==="
python3 "$REPO_DIR/tests/test_w4a4_mega_moe.py" --num-processes 4 --num-shared-experts 0 --test-ms 137,256,1024,8192,32768 --bench
python3 "$REPO_DIR/tests/test_w4a4_mega_moe.py" --num-processes 4 --num-shared-experts 1 --test-ms 256,1024,8192,32768 --bench
