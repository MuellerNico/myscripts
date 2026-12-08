#!/bin/bash

#SBATCH --job-name=build
#SBATCH --output=logs/sphexa-build-%j.out
#SBATCH --error=logs/sphexa-build-%j.err

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4096
#SBATCH --time=00:20:00

REPO_ROOT="sphexa"
BUILD_DIR="build/gpu"
EXECUTABLE="$BUILD_DIR/main/src/sphexa/sphexa-cuda"

module load stack/.2025-06-silent stack/2025-06
module load gcc/12.2.0 cmake/3.30.5 cuda/12.6.2 openmpi/4.1.7 hdf5/1.14.5
module load python/3.13.0
module list

make -C "$BUILD_DIR" clean
make -C "$BUILD_DIR" -j4 sphexa-cuda 2>&1 | tee /tmp/build_full.log
grep -niE 'error' /tmp/build_full.log | head -50
