#!/bin/bash
#
# Consolidated benchmark runner. Runs multiple configs sequentially within
# one SLURM allocation, each writing to its own log file.
#
# Usage: sbatch [slurm opts] bench/run_bench.sh <RUN_NAME> <CONFIG_FILE> [RESISTIVITY]
#   CONFIG_FILE: one line per run, format: INIT PROP N NTASKS NGPUS NODES
#   RESISTIVITY: "SLR" or a numeric constant alpha_B (default SLR, matching sphexa's own default).
#                A number maps to --ar-recon none --ar-alpha <number>. Ignored by the hydro rows.
#
# The job's SLURM allocation must be large enough for the biggest run in the
# config file. Smaller runs use a subset via srun --ntasks/--nodes/--gpus-per-node.

#SBATCH --job-name=bench
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2048

RUN_NAME="${1:?Usage: sbatch run_bench.sh <RUN_NAME> <CONFIG_FILE> [RESISTIVITY]}"
CONFIG_FILE="${2:?}"
RESISTIVITY="${3:-SLR}"
AR_ARGS=()
if [[ "$RESISTIVITY" != SLR ]]; then AR_ARGS=(--ar-recon none --ar-alpha "$RESISTIVITY"); fi

WORKSPACE="/cluster/home/nicolmueller/workspace"
EXECUTABLE="$WORKSPACE/build/gpu/main/src/sphexa/sphexa-cuda"
LOG_DIR="$WORKSPACE/bench/runs/$RUN_NAME/logs"

mkdir -p "$LOG_DIR"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 cuda/12.6.2 openmpi/4.1.7 hdf5/1.14.5

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

STEPS=12
RUN_IDX=0

while IFS=' ' read -r INIT PROP N NTASKS NGPUS NODES <&3; do
    [[ -z "$INIT" || "$INIT" == "#"* ]] && continue

    RUN_IDX=$((RUN_IDX + 1))
    TAG="${INIT}_${PROP}_n${N}_t${NTASKS}_g${NGPUS}"
    LOGFILE="$LOG_DIR/bench-${SLURM_JOB_ID}-${RUN_IDX}.out"
    ERRFILE="$LOG_DIR/bench-${SLURM_JOB_ID}-${RUN_IDX}.err"

    echo "--- Run $RUN_IDX: $TAG ---"

    ARGS=(
        --init "$INIT"
        --prop "$PROP"
        "${AR_ARGS[@]}"
        -n "$N"
        -s "$STEPS"
        -w 0
    )

    {
        echo "=== BENCH CONFIG ==="
        echo "tag: $TAG"
        echo "init: $INIT"
        echo "prop: $PROP"
        echo "resistivity: $RESISTIVITY"
        echo "n: $N"
        echo "glass: none"
        echo "ntasks: $NTASKS"
        echo "ngpus_per_node: $NGPUS"
        echo "nodes: $NODES"
        echo "steps: $STEPS"
        echo "slurm_job_id: ${SLURM_JOB_ID}"
        echo "source_commit: $(git -C "$WORKSPACE/sphexa" rev-parse --short HEAD 2>/dev/null || echo unknown)"
        echo "date: $(date -Iseconds)"
        echo "executable: $EXECUTABLE"
        echo "=== END CONFIG ==="

        srun --nodes="$NODES" --ntasks="$NTASKS" \
             --gpus-per-node="rtx_4090:$NGPUS" \
             --cpu-bind=cores --gpu-bind=single:1 \
             "$EXECUTABLE" "${ARGS[@]}"
    } > "$LOGFILE" 2> "$ERRFILE"

    echo "    → $LOGFILE (exit $?)"
done 3< "$CONFIG_FILE"

echo "All runs complete."
