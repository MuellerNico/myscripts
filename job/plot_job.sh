#!/bin/bash

#SBATCH --job-name=sphexa-plot
#SBATCH --output=/cluster/home/nicolmueller/workspace/logs/sphexa-plot-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/logs/sphexa-plot-%j.err

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:30:00

module load stack/.2025-06-silent stack/2025-06
module load python
module list

WORKSPACE="/cluster/home/nicolmueller/workspace"
OUT_ROOT="/cluster/work/math/nicolmueller/out"
REPO_ROOT="$WORKSPACE/sphexa"
JOB_ID="$1"
OUT_DIR="$OUT_ROOT/$JOB_ID"

# python "$REPO_ROOT"/scripts/plot_gif.py slice $OUT_DIR/dump.h5 0-99
# python "$REPO_ROOT/scripts/plot_slice.py" "$OUT_DIR/dump.h5" --all --cmap bone --no-shared-scale -j "$SLURM_CPUS_PER_TASK"
# python "$REPO_ROOT/scripts/plot_slice.py" "$OUT_DIR/dump.h5" --all --field vmag --cmap viridis --no-shared-scale -j "$SLURM_CPUS_PER_TASK" --fieldlines vx,vy,vz
python "$REPO_ROOT/scripts/plot_slice.py" "$OUT_DIR/dump.h5" --all --field Bmag --no-shared-scale -j "$SLURM_CPUS_PER_TASK" --fieldlines
