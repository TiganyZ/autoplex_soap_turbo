#!/bin/bash
# Copies the P4 dimer scan of turboGAP's test data (two P4 molecules in a 50 A box) to data/.

HOST=alt
SOURCE=/u/74/zarrout1/unix/work/cpu_vs_gpu_tests/turbogap_tests/vdw_P/p4_dimer.xyz
DEST=$(dirname "$0")

scp -q "$HOST:$SOURCE" "$DEST/p4_dimer.xyz"
ls -la "$DEST/p4_dimer.xyz"
