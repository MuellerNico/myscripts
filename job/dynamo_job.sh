#!/bin/bash

# Pakmor+2026 driven subsonic MHD turbulence / small-scale dynamo (see myscripts/pakmor/WORKING_DOC.md)
# usage: sbatch dynamo_job.sh [N] [RESTART]
#   N        particles per dimension, multiple of 30 (30c glass): 30, 60, 120, 240 ~ paper 32^3..256^3 (default 60)
#   RESTART  optional dump to continue from, e.g. /cluster/work/math/nicolmueller/out/<id>/dump.h5:<step>

#SBATCH --job-name=dynamo
#SBATCH --output=/cluster/home/nicolmueller/workspace/logs/sphexa-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/logs/sphexa-%j.err

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=rtx_4090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4096
#SBATCH --time=08:00:00

NSIDE=${1:-60}
RESTART=${2:-}

WORKSPACE="/cluster/home/nicolmueller/workspace"
OUT_ROOT="/cluster/work/math/nicolmueller/out"
REPO_ROOT="$WORKSPACE/sphexa"
BUILD_DIR="$WORKSPACE/build/gpu"
OUT_DIR="$OUT_ROOT/$SLURM_JOB_ID"
EXECUTABLE="$BUILD_DIR/main/src/sphexa/sphexa-cuda"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 cuda/12.6.2 openmpi/4.1.7 hdf5/1.14.5
module load python/3.13.0
module list

# make -C "$BUILD_DIR" -j8 sphexa-cuda

mkdir -p $OUT_DIR

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# # settings override (root attributes take precedence over TurbulenceDynamoConstants)
# SETTINGS_FILE="$OUT_DIR/settings.h5"
# python - "$SETTINGS_FILE" <<'EOF'
# import sys, h5py
# with h5py.File(sys.argv[1], "w") as f:
#     f.attrs["stSqrtP0"] = 1.4142e-2
# EOF

if [ -n "$RESTART" ]; then
    INIT=(--init "$RESTART")
else
    INIT=(--init turbulence-dynamo --glass "$WORKSPACE/data/30c.h5" -n "$NSIDE")
fi

# conserved fields (restart) + structure diagnostics (pakmor/analysis/structure.py)
FIELDS=x,y,z,h,m,temp,vx,vy,vz,x_m1,y_m1,z_m1,du_m1,alpha,Bx,By,Bz,dBx,dBy,dBz,dBx_m1,dBy_m1,dBz_m1,psi_ch,d_psi_ch,d_psi_ch_m1
FIELDS+=,xm,kx,dBxdx,dBxdy,dBxdz,dBydx,dBydy,dBydz,dBzdx,dBzdy,dBzdz
FIELDS+=,dvxdx,dvxdy,dvxdz,dvydx,dvydy,dvydz,dvzdx,dvzdy,dvzdz

ARGS=(
    "${INIT[@]}"
    --prop magneto-dynamo-ve
    --resistivity SLR # dB Jacobian only allocated for SLR-family schemes
    -s 100.0
    -w 1.0
    --duration 28200 # wall-clock limit [s], writes a final dump before SLURM kills the job
    -f "$FIELDS"
    -o "$OUT_DIR/dump.h5"
    -op "$OUT_DIR/profile"
)

# log metadata
{
    echo "Simulation: MHD turbulence dynamo (Pakmor+2026), N = ${NSIDE}^3 ${RESTART:+restart from $RESTART}"
    echo "start: $(date -Iseconds)"
    echo "slurm: $SLURM_JOB_ID"
    echo "git: $(git -C "$REPO_ROOT" rev-parse --short HEAD) $(git -C "$REPO_ROOT" status --porcelain --untracked-files=no | wc -l) modified files"
    echo "command: $EXECUTABLE ${ARGS[*]}"
} >> "$OUT_DIR/info.log"

# run
srun --cpu-bind=cores --gpu-bind=single:1 "$EXECUTABLE" "${ARGS[@]}"

# Post-run metadata + analysis
python "$WORKSPACE/myscripts/log_run_info.py" "$OUT_DIR/info.log" "$OUT_DIR/dump.h5"
python "$WORKSPACE/myscripts/plot/plot_constants.py" "$OUT_DIR/constants.txt" --cs 1.0
python "$WORKSPACE/myscripts/plot/plot_profile.py" "$WORKSPACE/logs/sphexa-$SLURM_JOB_ID.out" --out-dir "$OUT_DIR"

python "$WORKSPACE/myscripts/pakmor/analysis/timeseries.py" "$OUT_DIR/constants.txt" --labels "sph-${NSIDE}" \
    --plot "$OUT_DIR/timeseries.png" | tee "$OUT_DIR/timeseries.csv"
python "$WORKSPACE/myscripts/pakmor/analysis/structure.py" "$OUT_DIR/dump.h5" --window 80 100 --save "$OUT_DIR/structure.npz" \
    | tee "$OUT_DIR/structure.txt"

python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --field Bmag --axis z --cmap magma
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --field vmag --axis z --cmap viridis
