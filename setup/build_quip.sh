#!/usr/bin/env bash
# Build QUIP (with GAP and soap_turbo) into <work_dir>/quip.
#
#     bash setup/build_quip.sh --work-dir /scratch/... --modules gcc,openblas
#
# The source is TiganyZ/QUIP, branch turbogap-soap-turbo: libAtoms/QUIP's
# dipole branch with GAP from TiganyZ/GAP (turbogap-soap-turbo), whose
# soap_turbo is TiganyZ/soap_turbo at the commit turboGAP pins. gap_fit then
# computes the soap_turbo descriptor with the code turboGAP runs -- including
# basis=poly3operator, which libAtoms' soap_turbo does not have -- and keeps
# dipole fitting (dipole_parameter_name).
#
# When turboGAP moves its soap_turbo pin, move the GAP branch's submodule to
# the same commit and SOAP_TURBO_COMMIT below with it.
#
# A machine with a gap_fit of its own can skip this build:
#
#     machine triton ... gap_fit_env=/path/to/env.sh
#
# The checks at the end say which kind of gap_fit you ended up with.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

QUIP_URL="https://github.com/TiganyZ/QUIP.git"
QUIP_BRANCH="turbogap-soap-turbo"
# TiganyZ/soap_turbo, as pinned by turboGAP master (src/soap_turbo).
SOAP_TURBO_COMMIT="412b301406507ee8e1d96a1c9efc6a524b95f423"

# A real descriptor probe. `gap_fit --help` lists gap_fit's own options and
# never the descriptor types, so grepping it for soap_turbo answers a different
# question than the one being asked -- and answers it wrongly in both
# directions. A build without soap_turbo aborts with "failed to parse gap
# string"; one with it gets past parsing and fails later, on the data.
probe_soap_turbo() {
    local basis="${1:-poly3}"
    local probe_dir
    probe_dir=$(mktemp -d) || return 2
    printf '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 REF_energy=0.0\nH 0 0 0\nH 0 0 0.8\n' \
        > "$probe_dir/probe.xyz"

    local output
    output=$(cd "$probe_dir" && gap_fit \
        atoms_filename=probe.xyz \
        "gap={soap_turbo rcut_hard=3.0 rcut_soft=2.5 l_max=4 alpha_max={{4}} \
atom_sigma_r={{0.5}} atom_sigma_t={{0.5}} atom_sigma_r_scaling={{0.0}} \
atom_sigma_t_scaling={{0.0}} amplitude_scaling={{1.0}} central_weight={{1.0}} \
basis=$basis scaling_mode=polynomial radial_enhancement=1 nf=4.0 zeta=4 \
delta=1.0 f0=0.0 covariance_type=dot_product n_sparse=2 \
sparse_method=cur_points n_species=1 species_Z={{1}} add_species=F \
central_index=1}" \
        default_sigma="{0.1 0.1 0.1 0.1}" \
        gp_file=probe.xml e0={H:0.0} energy_parameter_name=REF_energy 2>&1)
    local status=$?
    local fitted=0
    [ -s "$probe_dir/probe.xml" ] && fitted=1
    rm -rf "$probe_dir"

    grep -qi "failed to parse gap string" <<< "$output" && return 1
    # Any soap_turbo parses the basis name; only one that has the basis gets
    # through computing the descriptor and writes the potential.
    if [ "$basis" != "poly3" ] && { [ "$status" -ne 0 ] || [ "$fitted" -ne 1 ]; }; then
        return 1
    fi
    return 0
}


work_dir="$PWD"
modules=""
quip_arch="${QUIP_ARCH:-linux_x86_64_gfortran_openmp}"
do_clean=0

while [ $# -gt 0 ]; do
    case "$1" in
        --work-dir) work_dir="$2"; shift 2 ;;
        --modules)  modules="$2"; shift 2 ;;
        --arch)     quip_arch="$2"; shift 2 ;;
        --clean)    do_clean=1; shift ;;
        -h|--help)  sed -n '2,20p' "$0"; exit 0 ;;
        *)          die "unknown option: $1" ;;
    esac
done

src_dir="${work_dir%/}/quip"
bin_dir="${work_dir%/}/quip/bin"

# ------------------------------------------------------------------ modules --
if [ -n "$modules" ]; then
    if init_module_system; then
        IFS=',' read -ra module_list <<< "$modules"
        for mod in "${module_list[@]}"; do
            [ -n "$mod" ] || continue
            log "module load $mod"
            module load "$mod" || warn "could not load module '$mod'"
        done
    else
        warn "no 'module' command available; building with whatever is on PATH"
    fi
fi

# ------------------------------------------------------------------ source --
if [ -d "$src_dir/.git" ]; then
    log "updating $src_dir to $QUIP_BRANCH"
    git -C "$src_dir" remote set-url origin "$QUIP_URL"
    git -C "$src_dir" fetch --quiet origin "$QUIP_BRANCH" || warn "fetch failed; building the checkout as it stands"
    git -C "$src_dir" checkout --quiet -B "$QUIP_BRANCH" "origin/$QUIP_BRANCH" \
        || die "could not check out $QUIP_BRANCH in $src_dir"
    # The submodule URLs changed with the branch; sync before updating.
    git -C "$src_dir" submodule sync --recursive --quiet
    git -C "$src_dir" submodule update --init --recursive --quiet
else
    log "cloning QUIP ($QUIP_BRANCH) into $src_dir"
    mkdir -p "$(dirname "$src_dir")"
    # GAP and soap_turbo are submodules; without --recursive the fitting code is
    # simply absent and the build quietly produces a QUIP that cannot fit.
    git clone --recursive --branch "$QUIP_BRANCH" "$QUIP_URL" "$src_dir"
fi

soap_turbo_head=$(git -C "$src_dir/src/GAP/soap_turbo" rev-parse HEAD)
[ "$soap_turbo_head" = "$SOAP_TURBO_COMMIT" ] || die "src/GAP/soap_turbo is at $soap_turbo_head, not
$SOAP_TURBO_COMMIT (turboGAP's pin). gap_fit would fit a descriptor turboGAP does not compute."
grep -q poly3operator "$src_dir/src/GAP/soap_turbo/src/soap_turbo.f90" \
    || die "src/GAP/soap_turbo has no poly3operator basis; it is not TiganyZ/soap_turbo"
ok "soap_turbo at $SOAP_TURBO_COMMIT (TiganyZ/soap_turbo, turboGAP's pin)"

# ------------------------------------------------------------------- build --
cd "$src_dir"
export QUIP_ARCH="$quip_arch"
[ -f "arch/Makefile.$QUIP_ARCH" ] || die "unknown QUIP_ARCH '$QUIP_ARCH'.
Available:
$(cd arch && ls Makefile.* | sed 's/^Makefile\./    /')"

build_dir="build/$QUIP_ARCH"
mkdir -p "$build_dir"

[ "$do_clean" = "1" ] && rm -f "$build_dir/Makefile.inc"

if [ ! -f "$build_dir/Makefile.inc" ]; then
    log "configuring QUIP for $QUIP_ARCH"
    # `make config` is an interactive questionnaire. Feeding it blank lines
    # accepts every default; the features we actually need are switched on
    # afterwards, because they default to off.
    yes '' | make config >/dev/null 2>&1 || true
    [ -f "$build_dir/Makefile.inc" ] || die "make config did not produce $build_dir/Makefile.inc"
fi

enable_feature() {
    local key="$1"
    if grep -q "^${key}=" "$build_dir/Makefile.inc"; then
        sed -i -E "s|^${key}=.*|${key}=1|" "$build_dir/Makefile.inc"
    else
        printf '%s=1\n' "$key" >> "$build_dir/Makefile.inc"
    fi
}

# GAP is the fitting code itself; SOAP_TURBO is the descriptor this repo fits.
enable_feature HAVE_GAP
enable_feature HAVE_SOAP_TURBO
ok "enabled HAVE_GAP and HAVE_SOAP_TURBO in $build_dir/Makefile.inc"

links() {
    printf 'int main(void){return 0;}\n' | cc -x c - "$@" -o /dev/null >/dev/null 2>&1
}

# QUIP links -llapack -lblas by default. Some module trees (Triton's openblas)
# ship only libopenblas, so the libraries compile and the final link fails.
if ! links -llapack -lblas && links -lopenblas; then
    if grep -q "^MATH_LINKOPTS" "$build_dir/Makefile.inc"; then
        sed -i -E "s|^MATH_LINKOPTS.*|MATH_LINKOPTS=-lopenblas|" "$build_dir/Makefile.inc"
    else
        printf 'MATH_LINKOPTS=-lopenblas\n' >> "$build_dir/Makefile.inc"
    fi
    ok "no liblapack/libblas on the link path; linking -lopenblas instead"
fi

log "building QUIP (this takes a while)"
# QUIP's makefiles do not declare every Fortran module dependency, so a parallel
# build can compile a file before the .mod it uses exists ("Cannot open module
# file 'system_module.mod'"). make resumes where it stopped, so finish serially.
if ! make -j "${QUIP_BUILD_JOBS:-4}"; then
    warn "parallel QUIP build failed; retrying serially"
    make -j 1 || die "the QUIP libraries failed to build. See the output above; the usual
cause is a compiler or LAPACK/BLAS mismatch with arch/Makefile.$QUIP_ARCH."
fi

log "building the QUIP programs"
make Programs || die "the QUIP programs failed to build"
make gap_programs || warn "gap_programs failed: gap_fit may be missing"

mkdir -p "$bin_dir"
{
    echo "quip       $(git -C "$src_dir" rev-parse HEAD) ($QUIP_URL $QUIP_BRANCH)"
    echo "GAP        $(git -C "$src_dir/src/GAP" rev-parse HEAD)"
    echo "soap_turbo $(git -C "$src_dir/src/GAP/soap_turbo" rev-parse HEAD)"
} > "$bin_dir/VERSIONS"
for prog in gap_fit quip; do
    found="$src_dir/build/$QUIP_ARCH/$prog"
    if [ -x "$found" ]; then
        ln -sf "$found" "$bin_dir/$prog"
    else
        warn "$prog was not built"
    fi
done

export PATH="$bin_dir:$PATH"

# ------------------------------------------------------------------- check --
command -v gap_fit >/dev/null 2>&1 || die "gap_fit is not on PATH after the build"
ok "gap_fit built: $(command -v gap_fit)"

log "checking which descriptors and targets this gap_fit supports"
help_text=$(gap_fit --help 2>&1 || true)

# `gap_fit --help` lists gap_fit's own options, never the descriptor types, so
# it cannot answer this. Ask the descriptor parser instead.
if probe_soap_turbo poly3operator; then
    ok "soap_turbo descriptors with turboGAP's basis=poly3operator: supported"
elif probe_soap_turbo; then
    die "this gap_fit fits soap_turbo but not basis=poly3operator, so it is not
      linked against TiganyZ/soap_turbo. Rebuild with --clean."
else
    warn "this gap_fit cannot parse a soap_turbo descriptor. The turboGAP
      workflow needs it. Check that HAVE_SOAP_TURBO survived in
      $build_dir/Makefile.inc and rebuild with --clean."
fi

if grep -qi 'dipole_parameter_name' <<< "$help_text"; then
    ok "dipole fitting: supported"
else
    warn "this gap_fit has no 'dipole_parameter_name', so it cannot fit dipole
      models; $QUIP_BRANCH should have it. Rebuild with --clean."
fi
