#!/bin/bash

#SBATCH --job-name=sphexa-kernel-test
#SBATCH --output=/cluster/home/nicolmueller/workspace/logs/sphexa-kernel-test-%j.out
#SBATCH --error=/cluster/home/nicolmueller/workspace/logs/sphexa-kernel-test-%j.err

#SBATCH --gpus=rtx_4090:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4096
#SBATCH --time=01:00:00

# Checks --kernel on GPU: runs sinc/mixed on CPU and GPU (GPU sinc also under compute-sanitizer)
# and compares. Expect: GPU==CPU per kernel (to float precision), sinc!=mixed, kernelChoice attr correct.

WORKSPACE="/cluster/home/nicolmueller/workspace"
OUT_DIR="/cluster/work/math/nicolmueller/out/debug/$SLURM_JOB_ID"
CPU_EXE="$WORKSPACE/build/cpu/main/src/sphexa/sphexa"
GPU_EXE="$WORKSPACE/build/gpu/main/src/sphexa/sphexa-cuda"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 cuda/12.6.2 openmpi/4.1.7 hdf5/1.14.5
module load python/3.13.0

make -C "$WORKSPACE/build/cpu" -j8 sphexa || exit 1
make -C "$WORKSPACE/build/gpu" -j8 sphexa-cuda || exit 1

mkdir -p $OUT_DIR
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

ARGS=(--init sedov-magneto --prop magneto-ve --glass "$WORKSPACE/data/30c.h5" -n 30 -s 5 -w 5 -f x,y,z,rho,h,temp,Bx,By,Bz)

for k in sinc mixed; do
    $CPU_EXE "${ARGS[@]}" --kernel $k -o $OUT_DIR/cpu_$k.h5 -op $OUT_DIR/prof_cpu_$k || exit 1
    $GPU_EXE "${ARGS[@]}" --kernel $k -o $OUT_DIR/gpu_$k.h5 -op $OUT_DIR/prof_gpu_$k || exit 1
done

compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 42 --print-limit 0 \
    $GPU_EXE "${ARGS[@]}" --kernel sinc -o $OUT_DIR/san_sinc.h5 -op $OUT_DIR/prof_san
echo "compute-sanitizer exit code: $? (0 = clean, 42 = errors)"

python - "$OUT_DIR" <<'EOF'
import sys, h5py, numpy as np
d = sys.argv[1]
def load(name):
    f = h5py.File(f"{d}/{name}.h5", "r")
    s = f[sorted(f.keys(), key=lambda k: int(k.split("#")[-1]))[-1]]
    return int(np.ravel(s.attrs["kernelChoice"])[0]), {k: np.sort(np.asarray(s[k])) for k in ("rho", "h", "temp")}
runs = {n: load(n) for n in ("cpu_sinc", "gpu_sinc", "cpu_mixed", "gpu_mixed")}
for n, (kc, _) in runs.items(): print(f"{n:10s} kernelChoice={kc}")
def diff(a, b):
    return {k: float(np.max(np.abs(runs[a][1][k] - runs[b][1][k])) / np.max(np.abs(runs[a][1][k]))) for k in ("rho", "h", "temp")}
print("rel max diff of sorted fields (should be small):")
print("  cpu_sinc  vs gpu_sinc ", diff("cpu_sinc", "gpu_sinc"))
print("  cpu_mixed vs gpu_mixed", diff("cpu_mixed", "gpu_mixed"))
print("rel max diff (should be clearly larger):")
print("  gpu_sinc  vs gpu_mixed", diff("gpu_sinc", "gpu_mixed"))
EOF
