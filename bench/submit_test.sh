#!/bin/bash
#
# Quick kernel comparison: hydro vs MHD at n=250 on 4 GPUs.
# Single job, ~4 min. Produces the per-kernel overhead bar chart.
#
# Usage: bash bench/submit_test.sh [RUN_NAME]

set -euo pipefail

RUN_NAME="${1:-test}"
WORKSPACE="/cluster/home/nicolmueller/workspace"
SCRIPT="bench/run_bench.sh"
RUN_DIR="$WORKSPACE/bench/runs/$RUN_NAME"
LOG_DIR="$RUN_DIR/logs"
CFG_DIR="$RUN_DIR/configs"

mkdir -p "$LOG_DIR" "$CFG_DIR"
echo "Quick test run: $RUN_NAME"
echo "Logs:           $LOG_DIR"
echo ""

cat > "$CFG_DIR/job1.cfg" << 'EOF'
# INIT           PROP         N    NTASKS NGPUS NODES
sedov            ve           250  4      4     1
sedov-magneto    magneto-ve   250  4      4     1
EOF

echo "1 job: 4 GPUs, 1 node (2 runs, ~4 min)"
sbatch --nodes=1 --ntasks=4 --gpus-per-node="rtx_4090:4" \
    --time=00:10:00 \
    --output="$LOG_DIR/job1-%j.log" --error="$LOG_DIR/job1-%j.log" \
    "$SCRIPT" "$RUN_NAME" "$CFG_DIR/job1.cfg"

echo ""
echo "Once complete:"
echo "  python3 scripts/parse_bench.py --run $RUN_NAME"
echo "  python3 scripts/plot_scaling.py --run $RUN_NAME"
