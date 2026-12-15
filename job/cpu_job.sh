#!/bin/bash

#SBATCH --job-name=sphexa-cpu
#SBATCH --output=/cluster/home/nicolmueller/workspace/logs/sphexa-cpu-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/logs/sphexa-cpu-%j.err

#SBATCH --ntasks=4
#SBATCH --cpus-per-task=128
#SBATCH --mem-per-cpu=1024
#SBATCH --time=04:00:00

WORKSPACE="/cluster/home/nicolmueller/workspace"
OUT_ROOT="/cluster/work/math/nicolmueller/out"
REPO_ROOT="$WORKSPACE/sphexa"
BUILD_DIR="$WORKSPACE/build/cpu"
OUT_DIR="$OUT_ROOT/$SLURM_JOB_ID"
EXECUTABLE="$BUILD_DIR/main/src/sphexa/sphexa"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 openmpi/4.1.7 hdf5/1.14.5
module list

# make -C "$BUILD_DIR" clean
make -C "$BUILD_DIR" -j4 sphexa

mkdir -p $OUT_DIR

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

ARGS=(
    --init sedov-magneto
    --prop magneto-ve
    --glass "$WORKSPACE/data/30c.h5"
    -n 250
    -s 0.021
    -w 0.02
    -f x,y,z,rho,h,vx,vy,vz,u,Bx,By,Bz,divB,gradB_norm,dB_diss_x,dB_diss_y,dB_diss_z,du_diss
    -o "$OUT_DIR/dump.h5"
    -op "$OUT_DIR/profile"
    --ar-recon vanleer
)

# log metadata
{
    echo "start: $(date -Iseconds)"
    echo "slurm: $SLURM_JOB_ID"
    echo "command: $EXECUTABLE ${ARGS[*]}"
} >> "$OUT_DIR/info.log"

# run
$EXECUTABLE "${ARGS[@]}"

# Post-run metadata + plotting
python "$WORKSPACE/myscripts/log_run_info.py" "$OUT_DIR/info.log" "$OUT_DIR/dump.h5"
python "$WORKSPACE/myscripts/plot/plot_constants.py" "$OUT_DIR/constants.txt"
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field Bmag
# python "$WORKSPACE/myscripts/plot/plot_profile.py" "$WORKSPACE/logs/sphexa-cpu-$SLURM_JOB_ID.out" --out-dir "$OUT_DIR"