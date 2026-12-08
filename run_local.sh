#!/bin/bash
# Small CPU smoke test on the Bari laptop.

ROOT=/scratch/users/nicolmueller/Projects/SPH-EXA
OUT_DIR=$ROOT/out/$(date +%Y%m%d-%H%M%S)
EXECUTABLE=$ROOT/build/cpu/main/src/sphexa/sphexa

mkdir -p $OUT_DIR

export OMP_NUM_THREADS=2

ARGS=(
    --init sedov
    -n 10
    -s 2
    -o "$OUT_DIR/dump.h5"
    -w 1
)

{
    echo "start: $(date -Iseconds)"
    echo "command: $EXECUTABLE ${ARGS[*]}"
} >> "$OUT_DIR/info.log"

$EXECUTABLE "${ARGS[@]}" 2>&1 | tee "$OUT_DIR/sphexa.out"
