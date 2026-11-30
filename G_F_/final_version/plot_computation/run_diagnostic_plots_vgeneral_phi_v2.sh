#!/usr/bin/env bash
# run_diagnostic_plots_vgeneral_phi_v2.sh -- draws the figures of
# plot_computation/ for one finished run, in this order:
# the bounce -> the dangerous mode eigenvalues (det C) -> the negative mode
# and the zero mode contributions -> the unrenormalized projected core
# equation -> lnD_ren in its numerical and analytical part, against Lambda^2
# and against n_c -> the fit function behind the high-n tail Zcal.  Every
# plot code reads only the stored files of the run; nothing is solved.  The
# figures of plot_computation_aside/ and plot_add_on_greensfct/ are drawn by
# the codes of those folders.
#
# USAGE
#   plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh <DATA_DIR> [TAG] [BOUNCE_NPZ] [OUT_DIR]
#
#   DATA_DIR    directory holding the stage npz of the run
#   TAG         run tag (default: found from the most recent lnD_ren_*.npz,
#               else bounce_data_*.npz, in DATA_DIR)
#   BOUNCE_NPZ  default <DATA_DIR>/bounce_data_<TAG>.npz
#   OUT_DIR     default: every plot code's own folder of this run,
#               pictures/pictures_<potential>_<bounce>/<group>/ inside the
#               pipeline (plot_common.figure_folder)
#
#   Bare invocation on a finished run dir:
#       plot_computation/run_diagnostic_plots_vgeneral_phi_v2.sh <DATA_DIR>
#
# Every picture is named after its plot code and the bounce name of the run
# (pair_name of the bounce file, e.g. M1_TV), never after the tag.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PY:-python3}"                 # override with PY=<interpreter> if wanted

# --help prints the comment lines at the top of this file
case "${1:-}" in -h|--help) awk 'NR > 1 && !/^#/ {exit} NR > 1' "${BASH_SOURCE[0]}"; exit 0;; esac
DATA_DIR="${1:?usage: $0 <DATA_DIR> [TAG] [BOUNCE_NPZ] [OUT_DIR]}"
TAG="${2:-}"                        # empty = auto-discovered by the scripts
BOUNCE="${3:-}"                     # empty = auto-discovered by the scripts
OUT="${4:-}"                        # empty = the run's folder in pictures/

echo "[plots] python  : $PY"
echo "[plots] data-dir: $DATA_DIR"
echo "[plots] tag     : ${TAG:-(auto-discover)}"
echo "[plots] bounce  : ${BOUNCE:-(auto-discover)}"
echo "[plots] out-dir : ${OUT:-(each figure in its run folder below $ROOT/pictures)}"
# COMMON: the options every plot code gets (what is left empty, the plot
# code finds itself)
COMMON=(--data-dir "$DATA_DIR")
[ -n "$TAG" ]    && COMMON+=(--tag "$TAG")
[ -n "$BOUNCE" ] && COMMON+=(--bounce-npz "$BOUNCE")
[ -n "$OUT" ]    && COMMON+=(--out-dir "$OUT")

echo; echo "===== plot_bounce_gallery_vgeneral_phi_v2: the pictures of the bounce ====="
"$PY" "$HERE/plot_bounce_gallery_vgeneral_phi_v2.py" "${COMMON[@]}"

echo; echo "===== plot_det_C_vgeneral_phi_v2: the dangerous mode eigenvalues, det C(n, s2) = 0 (n = 0, 1) ====="
"$PY" "$HERE/plot_det_C_vgeneral_phi_v2.py" "${COMMON[@]}"

echo; echo "===== plot_G_partial_trace_n0_vgeneral_phi_v2: the negative mode contribution (n = 0) ====="
"$PY" "$HERE/plot_G_partial_trace_n0_vgeneral_phi_v2.py" "${COMMON[@]}"

echo; echo "===== plot_G_partial_trace_n1_vgeneral_phi_v2: the zero mode contribution (n = 1) ====="
"$PY" "$HERE/plot_G_partial_trace_n1_vgeneral_phi_v2.py" "${COMMON[@]}"

echo; echo "===== plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2: the unrenormalized projected core equation ====="
"$PY" "$HERE/plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2.py" "${COMMON[@]}"

# lnD_ren in its numerical part, its analytical part and both summed, one
# picture each, first against Lambda^2, then against n_c
for cutoff in s2 n; do
    for part in numerical_part analytical_part numerical_plus_analytical_part; do
        echo; echo "===== plot_lnD_ren_${part}_vs_${cutoff}_vgeneral_phi_v2 ====="
        "$PY" "$HERE/plot_lnD_ren_${part}_vs_${cutoff}_vgeneral_phi_v2.py" "${COMMON[@]}"
    done
done

echo; echo "===== plot_lnD_ren_high_n_fit_vgeneral_phi_v2: the fit function behind the high-n tail ====="
"$PY" "$HERE/plot_lnD_ren_high_n_fit_vgeneral_phi_v2.py" "${COMMON[@]}"

echo; echo "[plots] DONE"
