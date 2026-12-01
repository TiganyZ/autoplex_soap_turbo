#!/bin/bash
# Copies the carbon GAP of turboGAP's test data (energy XML, sparse files, compress.dat, the
# Hirshfeld model and the hand-written carbon.gap used for TS and MBD) to data/gap_files/.

HOST=alt
SOURCE_DIR=/u/74/zarrout1/unix/work/cpu_vs_gpu_tests/turbogap_tests/C/gap_files
DEST=$(dirname "$0")/gap_files

copy_gap() {
    mkdir -p "$DEST"
    scp -q "$HOST:$SOURCE_DIR/carbon.*" "$HOST:$SOURCE_DIR/hirshfeld.*" \
        "$HOST:$SOURCE_DIR/alphas_*.dat" "$HOST:$SOURCE_DIR/compress.dat" \
        "$HOST:$SOURCE_DIR/corepot.dat" "$DEST/"
    rm -f "$DEST/carbon.gap~"
    ls "$DEST"
}

copy_gap
