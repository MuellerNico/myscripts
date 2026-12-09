#!/bin/bash

#SBATCH --job-name=build
#SBATCH --output=logs/sphexa-build-%j.out
#SBATCH --error=logs/sphexa-build-%j.err

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2048
#SBATCH --time=00:20:00

WORKSPACE="/cluster/home/nicolmueller/workspace"
REPO_ROOT="$WORKSPACE/sphexa"
BUILD_DIR="$WORKSPACE/build/gpu"
EXECUTABLE="$BUILD_DIR/main/src/sphexa/sphexa-cuda"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 cuda/12.6.2 openmpi/4.1.7 hdf5/1.14.5
module load python/3.13.0
module list

make -C "$BUILD_DIR" clean
make -C "$BUILD_DIR" -j8 sphexa-cuda 2>&1 | tee /tmp/build_full.log
grep -niE 'error' /tmp/build_full.log | head -50
