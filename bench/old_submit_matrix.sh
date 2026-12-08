#!/bin/bash
#
# Submit full benchmark matrix.
#
#   A) MHD vs Hydro overhead — fixed resources (4 GPUs), varying N
#   B) Strong scaling        — fixed N, varying GPU count
#   C) Weak scaling          — fixed N/GPU, varying GPU count
#
# Usage: bash bench/submit_matrix.sh [RUN_NAME]
#   RUN_NAME defaults to "default". Logs go to bench/runs/<RUN_NAME>/logs/.
#
# Grid init (no --glass): particle count is exactly n^3, no glass-block quantization.
# Duplicates across groups: several configs overlap between A, B, and C.
# The plotting scripts key on (n, ntasks), so shared configs are only submitted once.

set -euo pipefail

RUN_NAME="${1:-default}"
WORKSPACE="/cluster/home/nicolmueller/workspace"
SCRIPT="bench/run_bench.sh"
RUN_DIR="$WORKSPACE/bench/runs/$RUN_NAME"
LOG_DIR="$RUN_DIR/logs"

mkdir -p "$LOG_DIR"
echo "Benchmark run: $RUN_NAME"
echo "Logs:          $LOG_DIR"
echo ""

submit() {
    local init=$1 prop=$2 n=$3 ntasks=$4 ngpus=$5 nodes=${6:-1}
    echo "Submitting: init=$init prop=$prop n=$n ntasks=$ntasks ngpus=$ngpus nodes=$nodes"
    sbatch --nodes="$nodes" --ntasks="$ntasks" --gpus-per-node="rtx_4090:$ngpus" \
        --output="$LOG_DIR/bench-%j.out" \
        --error="$LOG_DIR/bench-%j.err" \
        "$SCRIPT" "$init" "$prop" "$n" "none" "$ntasks" "$ngpus" "$nodes" "$RUN_NAME"
}

echo "========================================="
echo " Group A: MHD vs Hydro overhead (4 GPUs)"
echo "========================================="
# 4 GPUs on 1 node, varying N. Both hydro and MHD. No glass file (grid init).
#      init           prop         n    ntasks ngpus nodes
submit sedov          ve           100  4      4     1
submit sedov-magneto  magneto-ve   100  4      4     1

submit sedov          ve           150  4      4     1
submit sedov-magneto  magneto-ve   150  4      4     1

submit sedov          ve           250  4      4     1
submit sedov-magneto  magneto-ve   250  4      4     1

submit sedov          ve           350  4      4     1
submit sedov-magneto  magneto-ve   350  4      4     1

echo ""
echo "========================================="
echo " Group B: Strong scaling (MHD, n=400)"
echo "========================================="
# n=400 → 64M particles. At ~1200 bytes/particle, 2 GPUs would need ~38 GB/GPU
# which exceeds the 4090's 24 GB. Strong scaling starts at 4 GPUs.
#
#  GPUs  particles/GPU  ~mem/GPU
#  4     16.0M          19.2 GB
#  8     8.0M           9.6 GB
#  16    4.0M           4.8 GB
#  32    2.0M           2.4 GB
#
#      init           prop         n    ntasks ngpus nodes
submit sedov-magneto  magneto-ve   400  4      4     1
submit sedov-magneto  magneto-ve   400  8      8     1
submit sedov-magneto  magneto-ve   400  16     8     2
submit sedov-magneto  magneto-ve   400  32     8     4

echo ""
echo "========================================="
echo " Group C: Weak scaling (MHD, 150^3 = 3.375M particles/GPU)"
echo "========================================="
# Grid init: n = round(150 * nGPU^(1/3)), giving exactly n^3 total particles.
# particles/GPU = n^3 / nGPU ≈ 3.375M for all configs.
#
#  GPUs  n    n^3           particles/GPU  ratio
#  1     150  3,375,000     3,375,000      1.000
#  2     189  6,751,269     3,375,635      1.000
#  4     238  13,481,272    3,370,318      0.999
#  8     300  27,000,000    3,375,000      1.000
#  16    378  54,010,152    3,375,635      1.000
#  32    476  107,850,176   3,370,318      0.999
#
#      init           prop         n    ntasks ngpus nodes
submit sedov-magneto  magneto-ve   150  1      1     1
submit sedov-magneto  magneto-ve   189  2      2     1
submit sedov-magneto  magneto-ve   238  4      4     1
submit sedov-magneto  magneto-ve   300  8      8     1
submit sedov-magneto  magneto-ve   378  16     8     2
submit sedov-magneto  magneto-ve   476  32     8     4

echo ""
echo "All jobs submitted to run '$RUN_NAME'."
echo "Once complete, run:"
echo "  python3 scripts/parse_bench.py --run $RUN_NAME"
echo "  python3 scripts/plot_scaling.py --run $RUN_NAME"
