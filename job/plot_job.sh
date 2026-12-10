#!/bin/bash

#SBATCH --job-name=plot
#SBATCH --output=/cluster/home/nicolmueller/workspace/logs/sphexa-plot-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/logs/sphexa-plot-%j.err

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:40:00

module load stack/.2025-06-silent stack/2025-06
module load python
module list

WORKSPACE="/cluster/home/nicolmueller/workspace"
OUT_ROOT="/cluster/work/math/nicolmueller/out"
REPO_ROOT="$WORKSPACE/sphexa"
JOB_ID="$1"
OUT_DIR="$OUT_ROOT/$JOB_ID"

# python "$WORKSPACE"/myscripts/plot/plot_gif.py slice $OUT_DIR/dump.h5 0-99
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --cmap bone --no-shared-scale -j "$SLURM_CPUS_PER_TASK"
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field vmag --cmap viridis --no-shared-scale -j "$SLURM_CPUS_PER_TASK" --fieldlines vx,vy,vz
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --all --field Bmag --cmap magma -j "$SLURM_CPUS_PER_TASK" --clean --resolution 512 --xlim -0.5 0.5 # --fieldlines --no-shared-scale
# python myscripts/plot/plot_pairing.py out/4853177_Sedov_hydro/dump.h5 out/4923595_Sedov_merge_tensile_fix/dump.h5

# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --axis y --cmap gray_r --clean --resolution 512
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --axis y --cmap gray_r --clean --resolution 512 --field p
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --axis y --cmap gray_r --clean --resolution 512 --field Pmag
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$OUT_DIR/dump.h5" --axis y --cmap gray_r --clean --resolution 512 --field KE 

# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$WORKSPACE/out/9549515_OT_510/dump.h5" --cmap gist_heat --all -j 3 --clean --resolution 512
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$WORKSPACE/out/9542597_OT_240/dump.h5" --cmap gist_heat --all -j 3 --clean --resolution 512
# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$WORKSPACE/out/9542508_OT_120/dump.h5" --cmap gist_heat --all -j 3 --clean --resolution 512

# python "$WORKSPACE/myscripts/plot/plot_slice.py" "$WORKSPACE/out/12518185_KH_290c/dump.h5" 1 "$WORKSPACE/out/12518185_KH_290c/dump.h5" 2 "$WORKSPACE/out/12518185_KH_290c/dump.h5" 3 --clean --resolution 512 --label-time

# python myscripts/plot/plot_slice.py out/9532202_Rotor_SLR/dump.h5 1 --field Pmag --vmin 0 --vmax 2.642 --contours 30 --clean --cmap magma --resolution 512

python myscripts/plot/plot_gif.py slice out/14272653/dump.h5 0-20 --cmap gray_r --axis y --resolution 512 -j "$SLURM_CPUS_PER_TASK"
python myscripts/plot/plot_gif.py slice out/14272446/dump.h5 0-20 --cmap gray_r --axis y --resolution 512 -j "$SLURM_CPUS_PER_TASK"