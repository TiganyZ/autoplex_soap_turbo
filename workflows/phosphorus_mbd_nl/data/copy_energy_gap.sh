#!/bin/bash
# Copies the phosphorus GAP of turboGAP's test data (energy XML, sparse files, the Hirshfeld
# model and the hand-written phosphorus.gap used for TS and MBD) to data/gap_files/.

HOST=alt
SOURCE_DIR=/u/74/zarrout1/unix/work/cpu_vs_gpu_tests/turbogap_tests/vdw_P/gap_files
DEST=$(dirname "$0")/gap_files

copy_gap() {
    mkdir -p "$DEST"
    scp -q "$HOST:$SOURCE_DIR/*" "$DEST/"
    ls "$DEST"
}

copy_gap
