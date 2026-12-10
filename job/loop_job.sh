#!/bin/bash

#SBATCH --job-name=mhd-loop
#SBATCH --output=/cluster/home/nicolmueller/workspace/logs/sphexa-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/logs/sphexa-%j.err

#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --gpus-per-node=rtx_4090:2
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:30:00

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

# make -C "$BUILD_DIR" clean
# make -C "$BUILD_DIR" -j2 sphexa-cuda

mkdir -p $OUT_DIR

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# # settings file to set B to zero
# SETTINGS_FILE="$OUT_DIR/settings.h5"
# python - "$SETTINGS_FILE" <<'EOF'
# import sys, h5py
# with h5py.File(sys.argv[1], "w") as f:
#     f.attrs["rhoIn"]  = 2.0
# EOF

ARGS=(
    --init mhd-loop #"mhd-loop:$SETTINGS_FILE"
    --prop magneto-ve
    --glass "$WORKSPACE/data/30c.h5"
    --no-slr
    # --avswitches
    --resistivity switch
    -n 90
    -s 20.0
    -w 20.0
    --wextra 0.0,5.0,10.0
    -f x,y,z,x_m1,y_m1,z_m1,h,m,temp,du_m1,alpha,vx,vy,vz,Bx,By,Bz,dBx,dBy,dBz,dBx_m1,dBy_m1,dBz_m1,psi_ch,d_psi_ch,d_psi_ch_m1,divv,curlv,rho,p,u,nc,divB,curlB_x,curlB_y,curlB_z,gradB_norm,dB_diss_x,dB_diss_y,dB_diss_z,du_diss
    -o "$OUT_DIR/dump.h5"
    -op "$OUT_DIR/profile"
)

# log metadata
{
    echo "Simulation: MHD Loop"
    echo "start: $(date -Iseconds)"
    echo "slurm: $SLURM_JOB_ID"
    echo "command: $EXECUTABLE ${ARGS[*]}"
} >> "$OUT_DIR/info.log"

# run
srun --cpu-bind=cores --gpu-bind=single:1 "$EXECUTABLE" "${ARGS[@]}"

# Post-run metadata + plotting
python "$WORKSPACE/myscripts/log_run_info.py" "$OUT_DIR/info.log" "$OUT_DIR/dump.h5"
python "$WORKSPACE/myscripts/plot/plot_constants.py" "$OUT_DIR/constants.txt"
# python "$WORKSPACE/myscripts/plot/plot_profile.py" "$WORKSPACE/logs/sphexa-$SLURM_JOB_ID.out" --out-dir "$OUT_DIR"
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field Bmag --cmap magma -j 4
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field vmag --fieldlines vx,vy,vz --cmap viridis -j 4
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field dB_diss --cmap viridis -j 4
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field dB_diss_rel --cmap viridis -j 4
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field mod --cmap viridis -j 4
python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field du_diss --cmap viridis -j 4
