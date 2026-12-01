#!/bin/bash
# Copies the GAP+MBD-NL 0 K relaxations of four 180-atom a-GST cells (6.1 g/cm3) from alt.
# make_new_structures.py takes the last frame of each.

HOST=alt
REMOTE=/l/zarrout1/gst_mbd_nl_density
FRAMES="f0 f16 f28 f47"
DEST=$(dirname "$0")/dense_amorphous

fetch_frame() {
    scp -q "$HOST:$REMOTE/$1_mbd-nl/trajectory_out.xyz" "$DEST/$1_mbd-nl.xyz"
}

mkdir -p "$DEST"
for frame in $FRAMES; do
    fetch_frame "$frame"
done
ls -la "$DEST"
