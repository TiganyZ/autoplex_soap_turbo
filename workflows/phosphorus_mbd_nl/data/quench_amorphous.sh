#!/bin/bash
# Melts and quenches every amorphous/start_*.xyz at once with the phosphorus GAP in turboGAP on alt (NVT), and copies back
# the last frame of the melt (liquid_<density>.xyz) and of the quench (quenched_<density>.xyz).

HOST=alt
TURBOGAP=/l/zarrout1/tg_builds/tg_mbd_nl_perf/bin/turbogap
TOOLCHAIN=/l/zarrout1/toolchain/env.sh
GAP_DIR=/u/74/zarrout1/unix/work/cpu_vs_gpu_tests/turbogap_tests/vdw_P/gap_files
REMOTE=/l/zarrout1/p_gap_melt-quench_64at
POT_FILE=gap_files/phosphorus.gap
SPECIES=P
MASS=30.97
E0=-0.52375977
MD_STEP=2.0
T_MELT=2000
MELT_STEPS=2000
T_FINAL=300
QUENCH_STEPS=5000
WRITE_EVERY=100
RANKS=3
HERE=$(cd "$(dirname "$0")" && pwd)

md_input() {  # atoms_file t_beg t_end nsteps
    cat <<INPUT
atoms_file = '$1'
pot_file = '$POT_FILE'
n_species = 1
species = $SPECIES
masses = $MASS
e0 = $E0
md_nsteps = $4
md_step = $MD_STEP
thermostat = bussi
tau_t = 100.
t_beg = $2
t_end = $3
write_xyz = $WRITE_EVERY
INPUT
}

stage_cell() {  # density
    local dir=$REMOTE/rho_$1
    ssh "$HOST" "mkdir -p $dir && ln -sfn $GAP_DIR $dir/gap_files"
    scp -q "$HERE/amorphous/start_$1.xyz" "$HOST:$dir/start.xyz"
    md_input start.xyz $T_MELT $T_MELT $MELT_STEPS | ssh "$HOST" "cat > $dir/input_melt"
    md_input melt_end.xyz $T_MELT $T_FINAL $QUENCH_STEPS | ssh "$HOST" "cat > $dir/input_quench"
}

run_cell() {  # density
    local dir=$REMOTE/rho_$1
    ssh "$HOST" "source $TOOLCHAIN && export OMP_NUM_THREADS=1 && cd $dir \
        && cp input_melt input && mpirun -np $RANKS $TURBOGAP md > melt.out \
        && mv trajectory_out.xyz melt.xyz && tail -n \$((\$(head -1 start.xyz) + 2)) melt.xyz > melt_end.xyz \
        && cp input_quench input && mpirun -np $RANKS $TURBOGAP md > quench.out \
        && mv trajectory_out.xyz quench.xyz && tail -n \$((\$(head -1 start.xyz) + 2)) quench.xyz > quench_end.xyz"
}

fetch_cell() {  # density
    local dir=$REMOTE/rho_$1
    scp -q "$HOST:$dir/melt_end.xyz" "$HERE/amorphous/liquid_$1.xyz"
    scp -q "$HOST:$dir/quench_end.xyz" "$HERE/amorphous/quenched_$1.xyz"
}

densities() {
    for start in "$HERE"/amorphous/start_*.xyz; do
        name=$(basename "$start" .xyz)
        echo "${name#start_}"
    done
}

# setup
for density in $(densities); do
    stage_cell "$density"
done
# melt and quench, every density at once
for density in $(densities); do
    run_cell "$density" &
done
wait
# post-process
for density in $(densities); do
    fetch_cell "$density"
done
ls -la "$HERE/amorphous"
