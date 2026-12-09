#!/bin/bash
#
# Parameterized benchmark runner for SPHEXA hydro vs MHD.
#
# Usage:
#   sbatch bench/run_bench.sh <INIT> <PROP> <N> <GLASS> <NTASKS> <NGPUS_PER_NODE> [NODES]
#
# Example:
#   sbatch bench/run_bench.sh sedov-magneto magneto-ve 250 50c 4 4 1
#   sbatch bench/run_bench.sh sedov ve 250 50c 4 4 1

#SBATCH --job-name=bench
# --output and --error are set by submit_matrix.sh via sbatch flags
#SBATCH --output=/cluster/home/nicolmueller/workspace/bench/runs/default/logs/bench-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/bench/runs/default/logs/bench-%j.err
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:10:00

INIT="${1:?Usage: sbatch run_bench.sh <INIT> <PROP> <N> <GLASS> <NTASKS> <NGPUS> [NODES] [RUN_NAME]}"
PROP="${2:?}"
N="${3:?}"
GLASS="${4:?}"
NTASKS="${5:?}"
NGPUS="${6:?}"
NODES="${7:-1}"
RUN_NAME="${8:-default}"

WORKSPACE="/cluster/home/nicolmueller/workspace"
BUILD_DIR="$WORKSPACE/build/gpu"
EXECUTABLE="$BUILD_DIR/main/src/sphexa/sphexa-cuda"
BENCH_DIR="$WORKSPACE/bench"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 cuda/12.6.2 openmpi/4.1.7 hdf5/1.14.5

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export SLURM_NNODES=$NODES
export SLURM_NTASKS=$NTASKS

STEPS=12
FIELDS="x,y,z,h,m,rho"

ARGS=(
    --init "$INIT"
    --prop "$PROP"
    -n "$N"
    -s "$STEPS"
    -w 0
    -f "$FIELDS"
)

if [[ "$GLASS" != "none" ]]; then
    GLASS_FILE="$WORKSPACE/data/${GLASS}.h5"
    ARGS+=(--glass "$GLASS_FILE")
fi

TAG="${INIT}_${PROP}_n${N}_t${NTASKS}_g${NGPUS}"

{
    echo "=== BENCH CONFIG ==="
    echo "tag: $TAG"
    echo "init: $INIT"
    echo "prop: $PROP"
    echo "n: $N"
    echo "glass: $GLASS"
    echo "ntasks: $NTASKS"
    echo "ngpus_per_node: $NGPUS"
    echo "nodes: $NODES"
    echo "steps: $STEPS"
    echo "slurm_job_id: $SLURM_JOB_ID"
    echo "date: $(date -Iseconds)"
    echo "executable: $EXECUTABLE"
    echo "=== END CONFIG ==="
} >&1

srun --nodes="$NODES" --ntasks="$NTASKS" --gpus-per-node="rtx_4090:$NGPUS" \
     --cpu-bind=cores --gpu-bind=single:1 \
     "$EXECUTABLE" "${ARGS[@]}"
