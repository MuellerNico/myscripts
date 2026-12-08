#!/bin/bash
# CPU build on the Bari laptop.
set -e

ROOT=/scratch/users/nicolmueller/Projects/SPH-EXA
export PATH=/usr/lib64/openmpi/bin:$PATH
export CMAKE_PREFIX_PATH=/usr/lib64/openmpi

# cstone/ryoanji would otherwise pick up the installed ROCm clang and fail.
cmake -S $ROOT/sphexa -B $ROOT/build/cpu \
    -DSPH_EXA_WITH_CUDA=OFF -DSPH_EXA_WITH_HIP=OFF \
    -DCSTONE_WITH_CUDA=OFF -DCSTONE_WITH_HIP=OFF \
    -DRYOANJI_WITH_CUDA=OFF -DRYOANJI_WITH_HIP=OFF

make -C $ROOT/build/cpu -j8 sphexa
