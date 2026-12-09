#!/bin/bash
#
# Submit full benchmark matrix as 3 consolidated SLURM jobs.
#
#   Job 1 (4 GPUs, 1 node):  Group A overhead + small strong/weak scaling runs
#   Job 2 (8 GPUs, 1 node):  8-GPU strong + weak scaling runs
#   Job 3 (4 nodes, 32 GPUs): 16- and 32-GPU scaling runs
#
# Every MHD point has a hydro twin at the same (N, ntasks, ngpus) immediately before it, in the same
# allocation. That gives a hydro comparison in the scaling figures, and makes the MHD/hydro ratio
# immune to node-to-node drift (measured at ~4-5% between jobs).
#
# Usage: bash bench/submit_matrix.sh [RUN_NAME] [RESISTIVITY]
#   RESISTIVITY: "SLR" or a numeric constant alpha_B (default SLR). Submit two matrices under
#   different RUN_NAMEs to compare; the duplicated hydro points are the run-to-run noise floor.

set -euo pipefail

RUN_NAME="${1:-default}"
RESISTIVITY="${2:-SLR}"
WORKSPACE="/cluster/home/nicolmueller/workspace"
SCRIPT="bench/run_bench.sh"
RUN_DIR="$WORKSPACE/bench/runs/$RUN_NAME"
LOG_DIR="$RUN_DIR/logs"
CFG_DIR="$RUN_DIR/configs"

mkdir -p "$LOG_DIR" "$CFG_DIR"
echo "Benchmark run: $RUN_NAME"
echo "Resistivity:   $RESISTIVITY"
echo "Logs:          $LOG_DIR"
echo ""

# --- Job 1: 4 GPUs, 1 node ---
# Group A (overhead): hydro + MHD at n=100,150,250,350 with 4 GPUs
# Group B partial: n=400 with 4 GPUs
# Group C partial: 1,2,4 GPU weak scaling
# 16 runs × ~2 min ≈ 32 min
cat > "$CFG_DIR/job1.cfg" << 'EOF'
# Group A: MHD vs Hydro overhead (4 GPUs)
# INIT           PROP         N    NTASKS NGPUS NODES
sedov            ve           100  4      4     1
sedov-magneto    magneto-ve   100  4      4     1
sedov            ve           150  4      4     1
sedov-magneto    magneto-ve   150  4      4     1
sedov            ve           250  4      4     1
sedov-magneto    magneto-ve   250  4      4     1
sedov            ve           350  4      4     1
sedov-magneto    magneto-ve   350  4      4     1
# Group B: strong scaling n=400, 4 GPUs
sedov            ve           400  4      4     1
sedov-magneto    magneto-ve   400  4      4     1
# Group C: weak scaling, 1-4 GPUs
sedov            ve           150  1      1     1
sedov-magneto    magneto-ve   150  1      1     1
sedov            ve           189  2      2     1
sedov-magneto    magneto-ve   189  2      2     1
sedov            ve           238  4      4     1
sedov-magneto    magneto-ve   238  4      4     1
EOF

echo "Job 1: 4 GPUs, 1 node (16 runs)"
sbatch --nodes=1 --ntasks=4 --gpus-per-node="rtx_4090:4" \
    --time=01:00:00 \
    --output="$LOG_DIR/job1-%j.log" --error="$LOG_DIR/job1-%j.log" \
    "$SCRIPT" "$RUN_NAME" "$CFG_DIR/job1.cfg" "$RESISTIVITY"

# --- Job 2: 8 GPUs, 1 node ---
# Group B: n=400 with 8 GPUs
# Group C: n=300 with 8 GPUs
# 4 runs × ~2 min ≈ 8 min
cat > "$CFG_DIR/job2.cfg" << 'EOF'
# INIT           PROP         N    NTASKS NGPUS NODES
sedov            ve           400  8      8     1
sedov-magneto    magneto-ve   400  8      8     1
sedov            ve           300  8      8     1
sedov-magneto    magneto-ve   300  8      8     1
EOF

echo "Job 2: 8 GPUs, 1 node (4 runs)"
sbatch --nodes=1 --ntasks=8 --gpus-per-node="rtx_4090:8" \
    --time=00:25:00 \
    --output="$LOG_DIR/job2-%j.log" --error="$LOG_DIR/job2-%j.log" \
    "$SCRIPT" "$RUN_NAME" "$CFG_DIR/job2.cfg" "$RESISTIVITY"

# --- Job 3: 4 nodes, 32 GPUs ---
# Group B: n=400 with 16 and 32 GPUs
# Group C: n=378 with 16, n=476 with 32 GPUs
# 8 runs × ~3 min ≈ 24 min
cat > "$CFG_DIR/job3.cfg" << 'EOF'
# INIT           PROP         N    NTASKS NGPUS NODES
sedov            ve           400  16     8     2
sedov-magneto    magneto-ve   400  16     8     2
sedov            ve           378  16     8     2
sedov-magneto    magneto-ve   378  16     8     2
sedov            ve           400  32     8     4
sedov-magneto    magneto-ve   400  32     8     4
sedov            ve           476  32     8     4
sedov-magneto    magneto-ve   476  32     8     4
EOF

echo "Job 3: 4 nodes, 32 GPUs (8 runs)"
sbatch --nodes=4 --ntasks=32 --gpus-per-node="rtx_4090:8" \
    --time=00:50:00 \
    --output="$LOG_DIR/job3-%j.log" --error="$LOG_DIR/job3-%j.log" \
    "$SCRIPT" "$RUN_NAME" "$CFG_DIR/job3.cfg" "$RESISTIVITY"

echo ""
echo "3 jobs submitted to run '$RUN_NAME' (resistivity: $RESISTIVITY)."
echo "Once complete, run:"
echo "  python3 scripts/parse_bench.py --run $RUN_NAME"
echo "  python3 scripts/plot_scaling.py --run $RUN_NAME"
