#!/usr/bin/env bash
# run_vgeneral_phi_v2_production.sh -- the driver: lnD_ren =
# ln(D'_{dim-reg,MSbar}), the logarithm of the renormalized (MSbar,
# renormalization scale mu = sum_i m_i) and projected fluctuation determinant
# of one bounce, for N scalar fields (--fields) and a polynomial potential of
# degree <= 4 (--couplings); every matrix of the fluctuation problem is N x N.
# With the tree-level action S_E of the bounce it gives the decay rate
# gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren/2); stage 7 prints gamma and ln gamma.
#
# TWO STEPS.  Step 1, without --pair: stage 0 finds the vacua of the
# potential, prints them (label, height in the inverted potential -V,
# position) and stores them (vacua_vgeneral_phi_v2.npz), and plot_vacua draws
# them for one, two or three fields (plot_vacua_vgeneral_phi_v2.png); the run
# ends there.  The user chooses two vacua of different height, that is a
# bounce, and starts step 2 with --pair <false>_<true>: the stages below for
# this one bounce, in this order; each is one code of computation/, reads the
# files of the stages above it and writes its own <name>_<tag>.npz into
# $DATA_DIR.
#
#   0  bounce           the bounce phi_b(r) of --pair: the potential in the
#                       primed field space frame of its false vacuum, the
#                       CT-bounce (CosmoTransitions) as first guess, the
#                       polished bounce (solve_bvp of the O(4) equation of
#                       motion) with its tree-level action S_E, the mode
#                       census (the dangerous mode eigenvalues omega^2 = -s2_z
#                       of the partial waves n = 0, 1: det C(n, s2_z) = 0) and
#                       the reference profile phi_b_ref (the same solve at a
#                       tighter tolerance, for eps_bounce of stage 7); then
#                       the GATE: the run goes on for a bounce with exactly
#                       one negative eigenvalue (n = 0) and the zero mode
#                       (n = 1; positive eigenvalues of n = 1 are allowed),
#                       otherwise it stops and prints the negative eigenvalues
#                       (bounce_vgeneral_phi_v2.py -> bounce_data; the driver
#                       then draws the bounce: plot_bounce_gallery)
#   0a eigenvalue n=0   the negative mode eigenvalue omega2_00 = -s2_z, read
#                       from the mode census, and the curve det C(n = 0, s2)
#                       for its figure
#                       (eigenvalue_neg_vgeneral_phi_v2.py -> eig_n0)
#   0b eigenvalue n=1   the zero mode eigenvalue omega2_10 = -s2_z, read from
#                       the mode census and compared with its exact value 0
#                       (warning ZERO-MODE), and the curve det C(n = 1, s2)
#                       (eigenvalue_zero_vgeneral_phi_v2.py -> eig_n1)
#   1  band             G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2), the
#                       traced Green's function of the partial wave n of Born
#                       order >= 3 in U_int (a partial trace), on the band
#                       n = 2..n_max, 0 < s2 <= s2_max,
#                       in rounds of BAND_JOBS copies of the h-ODE engine that
#                       run at the same time, until the watchers have found
#                       s2_max, n_max and fit_n_start
#                       (band_adaptive_vgeneral_phi_v2.py -> the slices
#                       residual_band_<tag>_s2<v>.npz, band_manifest,
#                       band_cutoffs)
#   2a sector n=0       Delta_0 = -Int_0^{s2_max} ds2
#                       [G_partial_trace_n_geq3(0, s2) - 1/(omega2_00 + s2)]:
#                       the dangerous partial wave
#                       n = 0 with the negative mode contribution taken out,
#                       on its own s2 grid; omega2_00 from eig_n0, s2_max from
#                       band_cutoffs (partial_trace_sector_vgeneral_phi_v2.py
#                       --sector-n 0 -> sector_n0)
#   2b sector n=1       Delta_1, the same for n = 1 with the zero mode
#                       contribution 4/(omega2_10 + s2); omega2_10 from eig_n1
#                       (partial_trace_sector_vgeneral_phi_v2.py --sector-n 1
#                       -> sector_n1)
#   3  band integrals   for every wave n = 2..n_max: I_n(s2_max) =
#                       -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2), the
#                       high-s2 tail T_n(s2_max) = -Int_{s2_max}^inf ds2
#                       G_partial_trace_n_geq3(n, s2) (above s2_max
#                       G_partial_trace_n_geq3 is taken to fall like its Born
#                       order 3 in U_int, scaled to its value at s2_max) and
#                       I_n(inf) = I_n(s2_max) + T_n(s2_max)
#                       (band_integrals_vgeneral_phi_v2.py -> band_integrals)
#   4  high-n tail      the fit function I_n(inf) = a/(n+1)^3 + b/(n+1)^5
#                       + c/(n+1)^7, fitted on the fit window
#                       [fit_n_start, n_max] and summed over n > n_max with
#                       the Hurwitz zeta function:
#                       Zcal = a zeta(3, n_max+2) + b zeta(5, n_max+2)
#                              + c zeta(7, n_max+2)
#                       (tail_high_n_zeta_vgeneral_phi_v2.py -> tail_high_n)
#   5  tadpole addback  A1_fin = (1/8) sum_i m_i^2 [ln(m_i^2/mu^2) - 1]
#                                Int_0^inf dr r^3 [U_int(r)]_ii,
#                       the MSbar finite part of the tadpole, the term of
#                       Born order 1 in U_int of ln D
#                       (addback_tadpole_vgeneral_phi_v2.py -> addback_tadpole)
#   6  fish addback     A2_fin, the MSbar finite part of Tr[(G^v U_int)^2]
#                       (G^v the free Green's function); the fish, the term
#                       of Born order 2 in U_int of ln D, enters lnD_ren as
#                       -A2_fin/2 (addback_fish_vgeneral_phi_v2.py
#                       -> addback_fish)
#   7  assembly         lnD_ren = (T1) Sigma_dang
#                               + (T2) sum_{n=2..n_max} I_n(s2_max)
#                               + (T3) sum_{n=2..n_max} T_n(s2_max)
#                               + (T4) Zcal + (T5) A1_fin + (T6) (-A2_fin/2),
#                       Sigma_dang = Delta_0 + Delta_1 - ln(omega2_00 + s2_max)
#                         - 4 ln(omega2_10 + s2_max) + ln|omega2_00|;
#                       and the indicator eps_bounce of how strongly lnD_ren
#                       depends on the accuracy of the bounce (from
#                       phi_b_ref and from the radial grid refined by its
#                       midpoints; not a part of lnD_ren)
#                       (assemble_lnD_vgeneral_phi_v2.py -> lnD_ren)
# The order follows what each stage needs: 0a and 0b need only the bounce
# file and run before the band, so that the warning ZERO-MODE comes before
# the longest stage; the sectors 2a, 2b need s2_max, which stage 1
# finds; stages 5 and 6 need only the bounce file.  Not run by the driver:
# the Green's function itself (add_on_greensfct/), the Hessian along the
# bounce (computation_aside/) and the other figures (plot_*/), which read the
# files of a run.
#
# WATCHERS AND GUARDS.  No cutoff is set by hand: stage 1 extends the band in
# rounds until four watchers pass on it,
#   S2-PLATEAU    -> s2_max  the band sum sum_n I_n(Lambda^2), cut at the last
#                            nodes Lambda^2 of the s2 grid, follows its
#                            large-s2 law const + baacke_c/(Lambda^2 + m_min2),
#                            baacke_c = -(1/48) Int dr r^3 tr[U_int^3], and the
#                            predicted error of the band sum with its high-s2
#                            tail is <= EPS_S2
#   SECTOR-CUTOFF -> s2_max  the s2 integral of |G_partial_trace_n_geq3(n, s2)|
#                            of n = 0, 1 above s2_max, which Sigma_dang sets to
#                            zero, is at most SECTOR_REMAINDER_TOL (estimated
#                            from the decay of the two partial traces)
#   N-ONSET       -> fit_n_start
#                            |(n+1)^3 I_n(inf)/A3 - 1| <= ONSET_TOL for every
#                            n = fit_n_start..n_max, with the analytical
#                            coefficient A3 = (1/16) Int dr r^5 tr[U_int^3]
#   N-TAIL-BOUND  -> n_max   the parts of Zcal that rest on the fit,
#                            |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2) and
#                            |a - A3| zeta(3, n_max+2), are each <= EPS_N,
#                            and |a/A3 - 1| <= A3_TOL
# Stages 3, 4 and 7 test the same conditions again as guards (S2-BAACKE;
# N-ASYMPTOTE, N-TAIL-BOUND; SECTOR-CUTOFF).  A guard stops the run with
# [ABORT <NAME>], explained where it is raised.  Nothing a watcher or guard
# computes enters lnD_ren, except the SHAPE-RATIO repair of T_n(s2_max) in
# stage 3.
#
# RESUME.  Started again with the same options, the run continues where it
# stopped and never uses another run's data: stage 0 does not solve the
# bounce of the tag again, stage 1 computes only the missing slices, and
# every other stage is skipped when its output (named with the tag) exists,
# is not older than the files it is computed from and stores the cutoffs and
# tolerances of this run.
#
# PINS, to repeat a stored run: PIN_NMAX and PIN_S2MAX, set together, fix
# n_max and s2_max (the first node of the s2 grid >= PIN_S2MAX), so the
# watchers report but do not extend the band; PIN_FIT_N_START fixes
# fit_n_start, with or without them.  The guards still test.

# the run stops at the first command that fails (set -e), also inside a pipe
# such as '| tee' (pipefail)
set -e
set -o pipefail

# python writes no compiled copies (.pyc files) of the codes it imports
export PYTHONDONTWRITEBYTECODE=1
# every stage prints into the terminal and run.log while it computes (python
# holds back what a program prints into a pipe -- here the tee of run_stage --
# and passes it on only in large blocks or when the program ends)
export PYTHONUNBUFFERED=1
# one core per python process: the linear-algebra library of numpy and scipy
# (BLAS) must not start threads of its own, or the BAND_JOBS band workers
# compete for the same cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# a relative PY (e.g. env/bin/python) names a file relative to the caller's
# folder: make it absolute before the cd below
case "${PY:-}" in */*) [ -e "$PY" ] && PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")";; esac
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
COMPUTATION_DIR=computation

# ================== the options of the driver ================================
# Every option but --help sets one shell variable -- FIELDS_ARG,
# COUPLINGS_ARG, PAIR, SEEDRANGE_ARG, DATA_DIR, TAG -- which may also come
# from the environment (FIELDS_ARG, COUPLINGS_ARG and SEEDRANGE_ARG carry
# their flag: FIELDS_ARG='--fields x,y', SEEDRANGE_ARG='--seed-range=-1,15');
# the command line wins when both are given.  An unknown option stops the
# run.
usage(){
  cat <<'EOF'
Usage: ./run_vgeneral_phi_v2_production.sh [options]

  Step 1, without --pair: the vacua of the potential are listed (label,
  height in the inverted potential -V, position) and, for one to three
  fields, drawn; choose two of them.  Step 2, with --pair: lnD_ren of the
  bounce between these two vacua.
  The potential is required: pass --fields and --couplings (worked example
  below); a run without them aborts.

Options (write the values of --fields, --couplings and --seed-range without spaces):
  --fields x,y,z          the scalar fields (distinct single lowercase letters
                          other than c, the constant term)
  --couplings 'x2=-2,...' the potential: degree-<=4 monomial coefficients
                          (names concatenate field+power: x2 = x^2, xy2 = x*y^2)
                          and the constant term c
  --pair FALSE_TRUE       the bounce, named by the labels of its false and of
                          its true vacuum (FV_TV, M1_TV, FV_M0, ...): TV = the
                          true vacuum, the highest point of -V; M0, M1, ...
                          the vacua below it; FV = the false vacuum, the
                          lowest.  Step 1 prints the labels
  --seed-range LO,HI      the box [LO,HI]^N in which the search for the vacua
                          starts (default: from the couplings, the Cauchy
                          bound of the roots of grad V)
  --data-dir DIR          the data folder, for the stage files and run.log
                          (default: results in the pipeline folder; a
                          relative DIR is taken inside the pipeline folder;
                          or set the DATA_DIR env var)
  --tag TAG               explicit run tag, must contain vgeneral_phi_v2
                          (default: auto, unique per pair+potential)
  -h, --help              this help

Example (two coupled fields: first the vacua, then the bounce M1_TV):
  ./run_vgeneral_phi_v2_production.sh --fields x,y \
      --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --data-dir results
  ./run_vgeneral_phi_v2_production.sh --fields x,y \
      --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1' --data-dir results \
      --pair M1_TV
EOF
}
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0;;
    --fields)        [ $# -ge 2 ] || { echo "[ABORT] --fields needs a value"; exit 1; }
                     FIELDS_ARG="--fields $2"; shift 2;;
    --couplings)     [ $# -ge 2 ] || { echo "[ABORT] --couplings needs a value"; exit 1; }
                     COUPLINGS_ARG="--couplings $2"; shift 2;;
    --pair)          [ $# -ge 2 ] || { echo "[ABORT] --pair needs a value"; exit 1; }
                     PAIR="$2"; shift 2;;
    --seed-range)    [ $# -ge 2 ] || { echo "[ABORT] --seed-range needs LO,HI"; exit 1; }
                     SEEDRANGE_ARG="--seed-range=$2"; shift 2;;   # with '=': a negative LO (-1,15) is not read as an option
    --data-dir)      [ $# -ge 2 ] || { echo "[ABORT] --data-dir needs a value"; exit 1; }
                     DATA_DIR="$2"; shift 2;;
    --tag)           [ $# -ge 2 ] || { echo "[ABORT] --tag needs a value"; exit 1; }
                     TAG="$2"; shift 2;;
    *) echo "[ABORT] unknown option: $1  (see --help)"; exit 1;;
  esac
done

# ---- the python interpreter: PY=<python>, else python3; it must have the
#      packages of requirements.txt
PY="${PY:-python3}"
if ! "$PY" -c 'import numpy, scipy.integrate, sympy, matplotlib, cosmoTransitions' >/dev/null 2>&1; then
  echo "[ABORT] python interpreter unusable: $PY (an import of numpy, scipy.integrate, sympy, matplotlib or cosmoTransitions failed)." >&2
  echo "        Install the requirements (pip install -r $SCRIPT_DIR/requirements.txt)" >&2
  echo "        or point PY=<python> at an interpreter that has them." >&2
  exit 1
fi
echo "[python] $PY ($("$PY" -V 2>&1))"

# ---- storage: a relative --data-dir is read from the pipeline folder (the
#      folder of this script), not from the folder the driver is started in;
#      the default is ./results in the pipeline folder (override with
#      --data-dir or the DATA_DIR env var) ----
if [ -z "${DATA_DIR:-}" ]; then
  DATA_DIR="$SCRIPT_DIR/results"
fi
case "$DATA_DIR" in /*) ;; *) DATA_DIR="$SCRIPT_DIR/$DATA_DIR";; esac
mkdir -p "$DATA_DIR"
if [ -z "${COUPLINGS_ARG:-}" ] || [ -z "${FIELDS_ARG:-}" ]; then
  echo "[ABORT] no potential given: this pipeline ships no built-in model."
  echo "        Pass --fields and --couplings, e.g."
  echo "        ./run_vgeneral_phi_v2_production.sh --fields x,y \\"
  echo "            --couplings 'c=1.2,x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1'"
  exit 2
fi
# an explicit --tag must contain vgeneral_phi_v2 (every stage file name carries the
# tag, and the plot codes find a run by it); checked before anything is solved.
# The automatic tag below always contains it.
case "${TAG:-vgeneral_phi_v2}" in *vgeneral_phi_v2*) ;; *) echo "[ABORT] TAG='$TAG' must contain 'vgeneral_phi_v2'"; exit 1;; esac

# ---- STEP 1 (no --pair): the vacua of the potential; the run ends here -----
if [ -z "${PAIR:-}" ]; then
  "$PY" $COMPUTATION_DIR/bounce_vgeneral_phi_v2.py --data-dir "$DATA_DIR" \
      ${FIELDS_ARG:-} ${COUPLINGS_ARG:-} ${SEEDRANGE_ARG:-}
  "$PY" plot_computation/plot_vacua_vgeneral_phi_v2.py --data-dir "$DATA_DIR"
  echo ""
  echo "STEP 1 is done.  Choose a bounce: two vacua of different height from the list above."
  echo "Start again with the same options and"
  echo "    --pair <false>_<true>     for example --pair FV_TV, the bounce from the true"
  echo "                              vacuum TV to the false vacuum FV"
  exit 0
fi

# ---- automatic run tag (no --tag given) ------------------------------------
#   rk_vgeneral_phi_v2_<NAME>_<Nfields>_<Ncouplings>_<date>_<time>
# NAME is the bounce name <false>_<true> in the vacuum labels (TV, M0, M1, ...,
# FV): stage 0 checks --pair against the vacua of the potential (--pair-name;
# the name is the last line it prints) and stops the run on a pair that names
# no bounce.  The name is part of the tag, so two bounces of one potential
# never share a bounce file; the tag is stored per (bounce name, potential) in
# autotag_<hash>.txt, so a resumed run finds the same tag.  An explicit --tag
# wins.
# the first 10 characters of the md5 checksum of the text it reads, the key
# of the tag file (macOS: md5, Linux: md5sum)
md5_10(){
  if command -v md5 >/dev/null 2>&1; then md5; else md5sum | awk '{print $1}'; fi | cut -c1-10
}
if [ -z "${TAG:-}" ]; then
  _PAIR_OUT=$("$PY" $COMPUTATION_DIR/bounce_vgeneral_phi_v2.py --pair "$PAIR" --pair-name \
      ${FIELDS_ARG:-} ${COUPLINGS_ARG:-} ${SEEDRANGE_ARG:-}) || exit 1
  PAIR=$(printf '%s\n' "$_PAIR_OUT" | tail -n 1)
  # the texts of --couplings and --fields without flag, quotes and spaces,
  # and their numbers of entries
  _COUP_SPEC=$(echo "${COUPLINGS_ARG#*--couplings}" | tr -d " '\"")
  _FIELD_SPEC=$(echo "${FIELDS_ARG#*--fields}" | tr -d " '\"")
  N_FIELDS=$(echo "$_FIELD_SPEC" | awk -F',' '{print NF}')
  N_COUPS=$(echo "$_COUP_SPEC" | awk -F',' '{n=0; for(i=1;i<=NF;i++) if($i!="") n++; print n}')
  _AUTOKEY=$(printf '%s|%s|%s' "$PAIR" "$_FIELD_SPEC" "$_COUP_SPEC" | md5_10)
  _TAGFILE="$DATA_DIR/autotag_${_AUTOKEY}.txt"
  if [ -f "$_TAGFILE" ]; then
    TAG=$(cat "$_TAGFILE")
    echo "[autotag] same bounce and potential as an earlier run -> its tag $TAG (this run continues it)"
  else
    TAG="rk_vgeneral_phi_v2_${PAIR}_${N_FIELDS}_${N_COUPS}_$(date '+%Y%m%d_%H%M%S')"
    echo "$TAG" > "$_TAGFILE"
    echo "[autotag] new run tag $TAG (pair=$PAIR fields=$N_FIELDS couplings=$N_COUPS)"
  fi
fi
BOUNCE="$DATA_DIR/bounce_data_${TAG}.npz"
LOG="$DATA_DIR/run.log"

# ---- the run settings; each can also be set in the environment.  The
#      targets of the watchers and guards are dimensionless and the same for
#      every potential; every cutoff and window that depends on the
#      potential is found by the watchers or taken from the bounce. ----
EPS_S2=${EPS_S2:-1e-2}           # S2-PLATEAU, S2-BAACKE
EPS_N=${EPS_N:-1e-2}             # N-TAIL-BOUND
ONSET_TOL=${ONSET_TOL:-0.2}      # N-ONSET
A3_TOL=${A3_TOL:-0.10}           # N-TAIL-BOUND (watcher), N-ASYMPTOTE
# S2-STEP (stage 3): no I_n(s2_max) changes by more than S2_STEP_TOL of the
# largest |I_n(s2_max)| when every second node of the s2 grid is left out
S2_STEP_TOL=${S2_STEP_TOL:-0.005}
# SECTOR-STEP (stages 2a, 2b): Delta_n changes by at most SECTOR_STEP_TOL
# when every second node is left out; the sector stages double their nodes
# until it holds
SECTOR_STEP_TOL=${SECTOR_STEP_TOL:-1e-3}
# the number of copies of the h-ODE engine that stage 1 runs at the same time
BAND_JOBS=${BAND_JOBS:-2}
# SECTOR_S2_LO: the lowest node sector_s2_lo of the s2 grids of stages 2a,
# 2b, an s2 value (not dimensionless).  Empty, the default: the sector stages
# derive it from s2_min, the lowest node of the band, and omega^2_{n,0}.  Set
# it only, with the pins, to repeat a stored run exactly.
# SECTOR_S2_LO_FLAG is its option for stages 2a, 2b (${X:+text} is text when
# X is set, else empty), SECTOR_S2_LO_MATCH what their stored files must hold
# to be reused.
SECTOR_S2_LO_FLAG=${SECTOR_S2_LO:+--sector-s2-lo $SECTOR_S2_LO}
SECTOR_S2_LO_MATCH="sector_s2_lo_is_default 1"
if [ -n "${SECTOR_S2_LO:-}" ]; then
  SECTOR_S2_LO_MATCH="sector_s2_lo_is_default 0 sector_s2_lo $SECTOR_S2_LO"
fi
# the pins, passed to stage 1 when they are set (stage 1 stops
# when only one of PIN_NMAX, PIN_S2MAX is set)
PIN_FLAGS="${PIN_NMAX:+--pin-n-max $PIN_NMAX} ${PIN_S2MAX:+--pin-s2-max $PIN_S2MAX} ${PIN_FIT_N_START:+--pin-fit-n-start $PIN_FIT_N_START}"

# the files the stages write, named with the tag
BAND_CUTOFFS_NPZ="$DATA_DIR/band_cutoffs_${TAG}.npz"
EIG_N0_NPZ="$DATA_DIR/eig_n0_${TAG}.npz"
EIG_N1_NPZ="$DATA_DIR/eig_n1_${TAG}.npz"
SECTOR_N0_NPZ="$DATA_DIR/sector_n0_${TAG}.npz"
SECTOR_N1_NPZ="$DATA_DIR/sector_n1_${TAG}.npz"
BAND_INTEGRALS_NPZ="$DATA_DIR/band_integrals_${TAG}.npz"
TAIL_HIGH_N_NPZ="$DATA_DIR/tail_high_n_${TAG}.npz"
ADDBACK_TADPOLE_NPZ="$DATA_DIR/addback_tadpole_${TAG}.npz"
ADDBACK_FISH_NPZ="$DATA_DIR/addback_fish_${TAG}.npz"
LND_REN_NPZ="$DATA_DIR/lnD_ren_${TAG}.npz"

# ts: the clock time; stage: the title line of a stage, in the terminal and
# in run.log
ts(){ date '+%H:%M:%S'; }
stage(){ echo "" | tee -a "$LOG"; echo "===== [$(ts)] $* =====" | tee -a "$LOG"; }
# run_stage <label> <output file> <command ...>: runs one stage, prints its
# time and copies everything it prints into run.log; the run stops when the
# stage fails (a guard, or the gate of stage 0) or ends without its output
# file.
run_stage(){
  local label="$1" output="$2"; shift 2
  set +e
  time "$@" 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" -eq 0 ] || { echo "[ABORT] stage ($label) failed (exit $rc)" | tee -a "$LOG"; exit "$rc"; }
  [ -f "$output" ] || { echo "[ABORT] stage ($label) did not write $output" | tee -a "$LOG"; exit 1; }
}
# npz_matches FILE key value [key value ...]: true when FILE exists and
# stores every key with this value (to a relative 1e-12) -- the test that a
# stored stage file was computed with the cutoffs and tolerances of this run
# and may be reused
npz_matches(){
  local stage_file="$1"; shift
  [ -f "$stage_file" ] || return 1
  NPZF="$stage_file" NPZARGS="$*" "$PY" - <<'PYEOF'
import os, sys
import numpy as np
stored = np.load(os.environ['NPZF'])
keys_values = os.environ['NPZARGS'].split()
for key, value in zip(keys_values[::2], keys_values[1::2]):
    # a NaN never matches (np.isclose is False when either value is NaN)
    if key not in stored.files or not np.isclose(float(stored[key]), float(value), rtol=1e-12, atol=0.0):
        sys.exit(1)
sys.exit(0)
PYEOF
}
# append (-a): a resumed run must not erase the previous run's log
echo "[$(ts)] vgeneral_phi_v2 run: tag=$TAG data=$DATA_DIR" | tee -a "$LOG"
echo "[$(ts)] accuracy targets: eps_s2=$EPS_S2 eps_n=$EPS_N onset_tol=$ONSET_TOL a3_tol=$A3_TOL s2_step_tol=$S2_STEP_TOL sector_step_tol=$SECTOR_STEP_TOL; $BAND_JOBS engine workers" | tee -a "$LOG"
echo "[$(ts)] pins: n_max=${PIN_NMAX:-none} s2_max=${PIN_S2MAX:-none} fit_n_start=${PIN_FIT_N_START:-none}" | tee -a "$LOG"

stage "0: BOUNCE $PAIR -> $BOUNCE (primed field space frame -> CT-bounce -> polished bounce -> guards -> mode census -> gate: exactly one negative eigenvalue)"
run_stage "0 bounce" "$BOUNCE" "$PY" $COMPUTATION_DIR/bounce_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --tag "$TAG" \
     --pair "$PAIR" ${FIELDS_ARG:-} ${COUPLINGS_ARG:-} ${SEEDRANGE_ARG:-}
# the pictures of the bounce: its profiles and, for two or three fields, its
# path in field space (pictures/pictures_<potential>_<bounce>/bounce_gallery/)
"$PY" plot_computation/plot_bounce_gallery_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --tag "$TAG" --bounce-npz "$BOUNCE" 2>&1 | tee -a "$LOG"

# ---- stages 0a, 0b: reused when they are not older than the bounce file,
#      the one file they are computed from ----
stage "0a: EIGENVALUE n=0 -> $EIG_N0_NPZ (the negative mode eigenvalue omega2_00 = -s2_z from the mode census of stage 0; the curve det C(n = 0, s2))"
if [ -f "$EIG_N0_NPZ" ] && [ ! "$BOUNCE" -nt "$EIG_N0_NPZ" ]; then
  echo "  [skip] $EIG_N0_NPZ exists and is newer than the bounce" | tee -a "$LOG"
else
  run_stage "0a eigenvalue n=0" "$EIG_N0_NPZ" "$PY" $COMPUTATION_DIR/eigenvalue_neg_vgeneral_phi_v2.py --data-dir "$DATA_DIR" \
       --bounce-npz "$BOUNCE" --tag "$TAG"
fi

stage "0b: EIGENVALUE n=1 -> $EIG_N1_NPZ (the zero mode eigenvalue omega2_10 = -s2_z from the mode census of stage 0, warning ZERO-MODE; the curve det C(n = 1, s2))"
if [ -f "$EIG_N1_NPZ" ] && [ ! "$BOUNCE" -nt "$EIG_N1_NPZ" ]; then
  echo "  [skip] $EIG_N1_NPZ exists and is newer than the bounce" | tee -a "$LOG"
else
  run_stage "0b eigenvalue n=1" "$EIG_N1_NPZ" "$PY" $COMPUTATION_DIR/eigenvalue_zero_vgeneral_phi_v2.py --data-dir "$DATA_DIR" \
       --bounce-npz "$BOUNCE" --tag "$TAG"
fi

stage "1: BAND -> $BAND_CUTOFFS_NPZ (G_partial_trace_n_geq3(n, s2) of the waves n = 2..n_max at 0 < s2 <= s2_max, $BAND_JOBS engine workers; the watchers find s2_max, n_max, fit_n_start)"
# stage 1 reads the slices of the tag that exist (it stops at a slice of
# another bounce file or engine version) and computes only the missing ones;
# it always writes band_cutoffs and the manifest again
run_stage "1 band" "$BAND_CUTOFFS_NPZ" "$PY" $COMPUTATION_DIR/band_adaptive_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" \
     --tag "$TAG" --eps-s2 $EPS_S2 --eps-n $EPS_N --onset-tol $ONSET_TOL --a3-tol $A3_TOL \
     --jobs $BAND_JOBS $PIN_FLAGS
# the cutoffs found by stage 1, for the titles, the reuse tests below and the
# last line of the log (the stages read them from band_cutoffs themselves)
N_MAX=$("$PY" -c "import sys, numpy as np; print(int(np.load(sys.argv[1])['n_max']))" "$BAND_CUTOFFS_NPZ")
S2_MAX=$("$PY" -c "import sys, numpy as np; print(float(np.load(sys.argv[1])['s2_max']))" "$BAND_CUTOFFS_NPZ")
FIT_N_START=$("$PY" -c "import sys, numpy as np; print(int(np.load(sys.argv[1])['fit_n_start']))" "$BAND_CUTOFFS_NPZ")

stage "2a: SECTOR n=0 -> $SECTOR_N0_NPZ (Delta_0 = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3(0, s2) - 1/(omega2_00 + s2)], the negative mode contribution taken out; omega2_00 from eig_n0)"
# reused when it stores the s2_max of this run, the same rule for its lowest
# node (derived, or the same SECTOR_S2_LO) and the same SECTOR_STEP_TOL, and
# is not older than the bounce file and the eigenvalue file.  s2_min of the
# band, which bounds a derived lowest node, is not compared: it depends on
# the bounce alone.
if npz_matches "$SECTOR_N0_NPZ" s2_max $S2_MAX $SECTOR_S2_LO_MATCH sector_step_tol $SECTOR_STEP_TOL && [ ! "$BOUNCE" -nt "$SECTOR_N0_NPZ" ] && [ ! "$EIG_N0_NPZ" -nt "$SECTOR_N0_NPZ" ]; then
  echo "  [skip] $SECTOR_N0_NPZ exists at s2_max=$S2_MAX sector_s2_lo=${SECTOR_S2_LO:-derived} sector_step_tol=$SECTOR_STEP_TOL" | tee -a "$LOG"
else
  run_stage "2a sector n=0" "$SECTOR_N0_NPZ" "$PY" $COMPUTATION_DIR/partial_trace_sector_vgeneral_phi_v2.py --sector-n 0 --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG" \
       $SECTOR_S2_LO_FLAG --sector-step-tol $SECTOR_STEP_TOL
fi

stage "2b: SECTOR n=1 -> $SECTOR_N1_NPZ (Delta_1 = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3(1, s2) - 4/(omega2_10 + s2)], the zero mode contribution taken out; omega2_10 from eig_n1)"
if npz_matches "$SECTOR_N1_NPZ" s2_max $S2_MAX $SECTOR_S2_LO_MATCH sector_step_tol $SECTOR_STEP_TOL && [ ! "$BOUNCE" -nt "$SECTOR_N1_NPZ" ] && [ ! "$EIG_N1_NPZ" -nt "$SECTOR_N1_NPZ" ]; then
  echo "  [skip] $SECTOR_N1_NPZ exists at s2_max=$S2_MAX sector_s2_lo=${SECTOR_S2_LO:-derived} sector_step_tol=$SECTOR_STEP_TOL" | tee -a "$LOG"
else
  run_stage "2b sector n=1" "$SECTOR_N1_NPZ" "$PY" $COMPUTATION_DIR/partial_trace_sector_vgeneral_phi_v2.py --sector-n 1 --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG" \
       $SECTOR_S2_LO_FLAG --sector-step-tol $SECTOR_STEP_TOL
fi

stage "3: BAND INTEGRALS + HIGH-s2 TAIL -> $BAND_INTEGRALS_NPZ (I_n(s2_max), T_n(s2_max) and I_n(inf) = I_n(s2_max) + T_n(s2_max) of every wave n = 2..n_max; guards BAND-TABLES/MANIFEST/S2-COVERAGE/N-COVERAGE/SHAPE-RATIO/S2-STEP/REPAIR-SHARE/S2-BAACKE)"
# reused when it stores the cutoffs and tolerances of this run and is newer
# than the bounce file and every slice of the band
if npz_matches "$BAND_INTEGRALS_NPZ" s2_max $S2_MAX n_max $N_MAX eps_s2 $EPS_S2 s2_step_tol $S2_STEP_TOL && [ ! "$BOUNCE" -nt "$BAND_INTEGRALS_NPZ" ] && [ -z "$(find "$DATA_DIR" -maxdepth 1 -name "residual_band_${TAG}_s2*.npz" -newer "$BAND_INTEGRALS_NPZ" -print -quit)" ]; then
  echo "  [skip] $BAND_INTEGRALS_NPZ exists at (n_max=$N_MAX, s2_max=$S2_MAX)" | tee -a "$LOG"
else
  run_stage "3 band integrals" "$BAND_INTEGRALS_NPZ" "$PY" $COMPUTATION_DIR/band_integrals_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG" \
       --s2-step-tol $S2_STEP_TOL
fi

stage "4: HIGH-N TAIL -> $TAIL_HIGH_N_NPZ (the fit function a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7 fitted to I_n(inf) on the fit window [$FIT_N_START,$N_MAX] and summed over n > $N_MAX with the Hurwitz zeta function: Zcal; guards N-WINDOW/N-ASYMPTOTE/N-TAIL-BOUND)"
if npz_matches "$TAIL_HIGH_N_NPZ" fit_n_start $FIT_N_START n_max $N_MAX a3_tol $A3_TOL eps_n $EPS_N && [ ! "$BAND_INTEGRALS_NPZ" -nt "$TAIL_HIGH_N_NPZ" ]; then
  echo "  [skip] $TAIL_HIGH_N_NPZ exists at fit_n_start..n_max=[$FIT_N_START,$N_MAX] and is newer than stage 3" | tee -a "$LOG"
else
  run_stage "4 high-n tail" "$TAIL_HIGH_N_NPZ" "$PY" $COMPUTATION_DIR/tail_high_n_zeta_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG"
fi

stage "5: TADPOLE ADDBACK -> $ADDBACK_TADPOLE_NPZ (A1_fin = sum_i M_i tau_fin_fv(m_i^2), the MSbar finite part of the term of Born order 1 in U_int of ln D)"
if [ -f "$ADDBACK_TADPOLE_NPZ" ] && [ ! "$BOUNCE" -nt "$ADDBACK_TADPOLE_NPZ" ]; then
  echo "  [skip] $ADDBACK_TADPOLE_NPZ exists" | tee -a "$LOG"
else
  run_stage "5 tadpole addback" "$ADDBACK_TADPOLE_NPZ" "$PY" $COMPUTATION_DIR/addback_tadpole_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG"
fi

stage "6: FISH ADDBACK -> $ADDBACK_FISH_NPZ (A2_fin, the MSbar finite part of the term of Born order 2 in U_int of ln D, enters lnD_ren as -A2_fin/2; its q integral converged in the momentum cutoff and spacing, guard FISH-CONVERGED)"
if [ -f "$ADDBACK_FISH_NPZ" ] && [ ! "$BOUNCE" -nt "$ADDBACK_FISH_NPZ" ]; then
  echo "  [skip] $ADDBACK_FISH_NPZ exists" | tee -a "$LOG"
else
  run_stage "6 fish addback" "$ADDBACK_FISH_NPZ" "$PY" $COMPUTATION_DIR/addback_fish_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG"
fi

stage "7: ASSEMBLE lnD_ren -> $LND_REN_NPZ (the six terms (T1)-(T6); guards SECTOR-CUTOFF/FICT-BLOCK/LND-FINITE)"
# reused only when it is newer than every file it is computed from (the
# eigenvalue files enter through the sector files)
NEED_ASSEMBLY=0
if [ ! -f "$LND_REN_NPZ" ]; then
  NEED_ASSEMBLY=1
else
  for input_file in "$BOUNCE" "$EIG_N0_NPZ" "$EIG_N1_NPZ" "$SECTOR_N0_NPZ" "$SECTOR_N1_NPZ" "$BAND_INTEGRALS_NPZ" "$TAIL_HIGH_N_NPZ" "$ADDBACK_TADPOLE_NPZ" "$ADDBACK_FISH_NPZ"; do
    if [ "$input_file" -nt "$LND_REN_NPZ" ]; then NEED_ASSEMBLY=1; fi
  done
fi
if [ "$NEED_ASSEMBLY" = 0 ]; then
  echo "  [skip] $LND_REN_NPZ exists and is newer than all inputs" | tee -a "$LOG"
else
  run_stage "7 assemble" "$LND_REN_NPZ" "$PY" $COMPUTATION_DIR/assemble_lnD_vgeneral_phi_v2.py --data-dir "$DATA_DIR" --bounce-npz "$BOUNCE" --tag "$TAG"
fi

echo "[$(ts)] vgeneral_phi_v2 run done: lnD_ren -> $LND_REN_NPZ (n_max=$N_MAX s2_max=$S2_MAX fit_n_start=$FIT_N_START)" | tee -a "$LOG"
