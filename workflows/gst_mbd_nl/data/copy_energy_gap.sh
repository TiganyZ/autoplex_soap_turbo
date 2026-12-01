#!/bin/bash
# Copies the energy GAP the ratio models go into (XML and sparse files) to data/gap_files/.

SOURCE_DIR=/home/tigany/Downloads/patri/gap_files
GAP_XML=soap_turbo_pot_v8_3.xml
DEST=$(dirname "$0")/gap_files

copy_gap() {
    mkdir -p "$DEST"
    cp "$SOURCE_DIR/$GAP_XML" "$SOURCE_DIR/$GAP_XML".sparseX.* "$DEST/"
    ls "$DEST"
}

copy_gap
