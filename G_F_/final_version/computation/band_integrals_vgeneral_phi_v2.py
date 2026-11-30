#!/usr/bin/env python3
"""band_integrals_vgeneral_phi_v2.py -- stage 3: the s2 integral of every
partial wave of the band, n = 2..n_max, and its high-s2 tail,

    I_n(s2_max) = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2),
    T_n(s2_max) = -Int_{s2_max}^inf ds2 G_partial_trace_n_geq3(n, s2)
                = -G_partial_trace_n_geq3(n, s2_max) R_n(s2_max),
    I_n(inf)    = I_n(s2_max) + T_n(s2_max),

with G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2) on the s2 grid of the band (the
slices of stage 1).  I_n(s2_max) is integrated through the nodes of that
grid (pipeline_quadrature.I_n_from_G_partial_trace_n).  Above s2_max, G_partial_trace_n_geq3 is
taken to follow its Born order 3 in U_int (pipeline_quadrature.high_s2_tail),

    G_partial_trace_n_geq3(n, s2)         = A_n G_partial_trace_n_born_order_3(n, s2)   (s2 >= s2_max),
    G_partial_trace_n_born_order_3(n, s2) = -(5/32) nu^2 Int dr tr[U_int^3] q^-7,
    q(r)                                  = sqrt(nu^2/r^2 + m_min2 + s2),   nu = n + 1,
    A_n                                   = G_partial_trace_n_geq3(n, s2_max)
                                            / G_partial_trace_n_born_order_3(n, s2_max),

whose s2 integral is exact, with q_max = q at s2 = s2_max:

    R_n(s2_max) = (2/5) Int dr tr[U_int^3] q_max^-5
                        / Int dr tr[U_int^3] q_max^-7 .

G_partial_trace_n_born_order_3 carries one mass for every field component, m_min2 = min_i m_i^2 (the
equal-mass approximation, valid for large s2).  Summed over n, I_n(s2_max)
and T_n(s2_max) are two terms of
    lnD_ren = Sigma_dang + sum_{n=2..n_max} [I_n(s2_max) + T_n(s2_max)]
              + Zcal + A1_fin - A2_fin/2
(stage 7); stage 4 fits the fit function to I_n(inf) and sums it over
n > n_max to the high-n tail Zcal.

GUARDS of this stage, each explained where it runs (each aborts the run):
BAND-TABLES and MANIFEST (in read_band_tables), S2-COVERAGE, N-COVERAGE,
SHAPE-RATIO (in high_s2_tail), S2-STEP, REPAIR-SHARE, S2-BAACKE.  None of
them enters lnD_ren, except SHAPE-RATIO: a wave whose denominator of R_n
cancels takes A_n = 1 (it aborts only when this happens for every wave).

READS   residual_band_<tag>_s2*.npz and band_manifest_<tag>.json (stage 1);
        band_cutoffs_<tag>.npz: n_max, s2_max, baacke_c, baacke_c_scale,
        eps_s2; the bounce file (--bounce-npz): R, m_min2, tr[U_int^3](r).
WRITES  band_integrals_<tag>.npz, with W = n_max - 1 waves:
    band_n             (W,)  the waves n = 2..n_max
    s2_max, n_max      ()    the two numerical cutoffs
    I_n_s2_max         (W,)  I_n(s2_max)
    T_n_s2_max         (W,)  T_n(s2_max)
    I_n_inf            (W,)  I_n(inf)
    eps_s2, s2_step_tol
                       ()    the limits of S2-BAACKE and S2-STEP
    and the three stamps of every stage file.
"""
import argparse
import os
import sys
import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              bounce_fingerprint, load_background,
                                              load_stage_npz, parse_standard_cli,
                                              provenance_stamp,
                                              read_band_tables, stage_paths)
from pipeline_quadrature_vgeneral_phi_v2 import (I_n_from_G_partial_trace_n,
                                                 band_candidate_sums)
from watchers_guards_vgeneral_phi_v2 import (guard_s2_baacke, watch_s2_plateau,
                                             BAACKE_MISS_TOL)

# GUARD REPAIR-SHARE: the largest share of sum_n T_n(s2_max) that the waves
# with A_n = 1 (their denominator of R_n(s2_max) cancels) may carry
REPAIR_SHARE_MAX = 0.05


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 3: the s2 integrals I_n(s2_max) '
                    'of the band and their high-s2 tails T_n(s2_max)')
    add_standard_cli(ap)
    ap.add_argument('--s2-step-tol', type=float, default=5e-3,
                    help='S2-STEP guard: max |I_n_half_grid-I_n_s2_max| / max_n |I_n_s2_max| of the '
                         'grid-halving quadrature meter (loosen it only for '
                         'a quick test on a coarse s2 grid)')
    args = parse_standard_cli(ap)

    # ---- from stage 1 (band_cutoffs): the cutoffs n_max, s2_max and what
    # guard S2-BAACKE needs (baacke_c, baacke_c_scale, eps_s2)
    paths = stage_paths(args.data_dir, args.tag)
    band_cutoffs_npz = load_stage_npz(paths['band_cutoffs'], args.bounce_npz,
                                      'band_adaptive_vgeneral_phi_v2')
    n_max, s2_max = int(band_cutoffs_npz['n_max']), float(band_cutoffs_npz['s2_max'])
    baacke_c, eps_s2 = float(band_cutoffs_npz['baacke_c']), float(band_cutoffs_npz['eps_s2'])
    baacke_c_scale = float(band_cutoffs_npz['baacke_c_scale'])

    # ---- the bounce: R, m_min2 and tr[U_int^3](r), for the high-s2 tail and
    # the Baacke law
    background = load_background(args.bounce_npz)
    R, U_int3_trace, m_min2 = (background['R'], background['U_int3_trace'],
                               background['m_min2'])

    # ---- the band slices up to s2_max.  GUARDS BAND-TABLES and MANIFEST (in
    # read_band_tables): every slice belongs to this bounce, potential and
    # engine version, and the slices are exactly the files stage 1 listed
    manifest = os.path.join(args.data_dir, f'band_manifest_{args.tag}.json')
    if not os.path.isfile(manifest):
        raise RuntimeError(f'[ABORT MANIFEST] {manifest} not found -- run the '
                           f'adaptive band driver (band_adaptive_vgeneral_phi_v2) '
                           f'first; this stage reads no slice file without the '
                           f'list of the slice files that belong to the band.')
    s2_values, tables, files = read_band_tables(
        args.data_dir, args.tag,
        expect_bounce_fingerprint=bounce_fingerprint(args.bounce_npz),
        manifest_path=manifest, s2_cap=s2_max,
        params=background['params'], fields=background['fields'])
    print(f'[MANIFEST] OK: {len(files)} slice files match '
          f'{os.path.basename(manifest)}')
    # GUARD S2-COVERAGE: the s2 grid of the slices ends at s2_max (compared
    # relative to s2_max: 1e-9 is far below the distance of two nodes)
    if abs(s2_values[-1] - s2_max) > 1e-9 * s2_max:
        raise RuntimeError(f'[ABORT S2-COVERAGE] the s2 grid of the band '
                           f'slices ends at {s2_values[-1]}, not at '
                           f's2_max={s2_max} of band_cutoffs.')

    # GUARD N-COVERAGE: every slice holds every wave of the band,
    # band_n = 2..n_max (the waves n = 0, 1 belong to stages 2a, 2b)
    band_n = np.arange(2, n_max + 1)
    for s2 in s2_values:
        missing = [int(n) for n in band_n if int(n) not in tables[s2]]
        if missing:
            raise RuntimeError(f'[ABORT N-COVERAGE] slice s2={s2:g} is missing waves '
                               f'{missing[:6]}{"..." if len(missing) > 6 else ""} '
                               f'(run stage 1 again).')
    # G_partial_trace_n_geq3_table[j, k] = G_partial_trace_n_geq3(band_n[j], s2_values[k]): one row per
    # wave, one column per s2 node (the degeneracy (n+1)^2 is included)
    G_partial_trace_n_geq3_table = np.array([[tables[s2][int(n)] for s2 in s2_values]
                                             for n in band_n])

    # ---- I_n(s2_max), T_n(s2_max) and I_n(inf) of every wave
    # (band_candidate_sums; one entry per wave of band_n):
    #   I_n_s2_max = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2)   (Simpson's rule
    #                in ln s2 through the nodes; the strip [0, s2_min] by the
    #                quadratic through the three lowest nodes)
    #   T_n_s2_max = -G_partial_trace_n_geq3(n, s2_max) R_n(s2_max)
    #   I_n_inf    = I_n_s2_max + T_n_s2_max
    # shape_ratio_repaired marks the waves whose denominator of R_n(s2_max)
    # cancels (GUARD SHAPE-RATIO in high_s2_tail: they take A_n = 1).  The
    # first three results, for GUARD S2-BAACKE below, are the last nodes L2
    # of the s2 grid taken as cutoff and the band sums sum_n I_n(L2) and
    # sum_n [I_n(L2) + T_n(L2)] there; watcher S2-PLATEAU of stage 1
    # accepted s2_max on the same numbers.
    s2_cutoff_candidates, band_sum_to_cutoff, band_sum_with_high_s2_tail, per_wave_at_s2_max = band_candidate_sums(
        s2_values, G_partial_trace_n_geq3_table, band_n, m_min2, R, U_int3_trace)
    I_n_s2_max = per_wave_at_s2_max['I_n_s2_max']
    T_n_s2_max = per_wave_at_s2_max['T_n_s2_max']
    I_n_inf = per_wave_at_s2_max['I_n_inf']
    shape_ratio_repaired = per_wave_at_s2_max['shape_ratio_repaired']

    # ---- GUARD S2-STEP: are the nodes of the s2 grid dense enough?  I_n is
    # integrated once more through every second node (the last node s2_max
    # is kept, so both integrals run over the same interval), and
    #     s2_step_meter = |I_n_half_grid - I_n_s2_max| / max_n |I_n_s2_max|
    # must stay below --s2-step-tol for every wave.  The change is measured
    # against the largest |I_n| of the band, because the I_n of a single
    # wave can lie close to zero.
    half_grid_idx = np.unique(np.r_[np.arange(0, len(s2_values), 2),
                                    len(s2_values) - 1])
    I_n_half_grid = I_n_from_G_partial_trace_n(s2_values[half_grid_idx], G_partial_trace_n_geq3_table[:, half_grid_idx])
    s2_step_meter = np.abs(I_n_half_grid - I_n_s2_max) / np.max(np.abs(I_n_s2_max))
    s2_step_meter_max = float(np.max(s2_step_meter))
    print(f"[S2-STEP] grid-halving quadrature meter: max over the waves of "
          f"|I_n_half_grid - I_n_s2_max| / max_n |I_n_s2_max| = "
          f"{s2_step_meter_max:.2e} (limit {args.s2_step_tol:g})")
    if s2_step_meter_max > args.s2_step_tol:
        raise RuntimeError(f'[ABORT S2-STEP] grid-halving meter '
                           f'{s2_step_meter_max:.2e} > {args.s2_step_tol:g} at '
                           f'n={int(band_n[np.argmax(s2_step_meter)])}: the s2 '
                           f'grid of the band (band_adaptive.band_s2_grid) is '
                           f'too coarse for this bounce.')
    # ---- GUARD REPAIR-SHARE: the T_n(s2_max) of a wave with A_n = 1 is the
    # Born order 3 in U_int alone, not scaled to the computed
    # G_partial_trace_n_geq3(n, s2_max).  That is harmless only while these waves carry
    # little of the high-s2 tail: their share sum |T_n| / |sum_n T_n(s2_max)|
    # must stay below REPAIR_SHARE_MAX.
    repaired_high_s2_share = (float(np.abs(T_n_s2_max[shape_ratio_repaired]).sum())
                              / max(abs(float(T_n_s2_max.sum())), 1e-300))
    if shape_ratio_repaired.any():
        print(f'[GUARD REPAIR-SHARE] {int(shape_ratio_repaired.sum())} wave(s) {band_n[shape_ratio_repaired].tolist()} '
              f'took A_n = 1 (GUARD SHAPE-RATIO); their |T_n(s2_max)| sum to '
              f'{np.abs(T_n_s2_max[shape_ratio_repaired]).sum():.3e} against sum T_n(s2_max) = '
              f'{T_n_s2_max.sum():+.6f} '
              f'({100*repaired_high_s2_share:.3f}%, limit {100*REPAIR_SHARE_MAX:g}%)')
    if repaired_high_s2_share > REPAIR_SHARE_MAX:
        raise RuntimeError(
            f'[ABORT REPAIR-SHARE] the waves {band_n[shape_ratio_repaired].tolist()} with A_n = 1 '
            f'(GUARD SHAPE-RATIO) carry {100*repaired_high_s2_share:.2f}% of the high-s2 tail (limit '
            f'{100*REPAIR_SHARE_MAX:g}%): '
            f'their T_n(s2_max) is the Born order 3 in U_int alone, not scaled '
            f'to the computed G_partial_trace_n_geq3(n, s2_max), and would set a real '
            f'part of lnD_ren -- inspect tr[U_int^3](r) of this bounce.')

    # ---- GUARD S2-BAACKE: is the cutoff s2_max high enough?  The two
    # conditions of watcher S2-PLATEAU of stage 1, measured again on the
    # band read here (watch_s2_plateau; guard_s2_baacke aborts): the band
    # sum depends on its cutoff L2 as
    #     sum_n I_n(L2) = const + baacke_c/(L2 + m_min2)       (Baacke law),
    # and the predicted error of the cutoff s2_max is <= eps_s2
    plateau = watch_s2_plateau(s2_cutoff_candidates, band_sum_with_high_s2_tail, band_sum_to_cutoff,
                               baacke_c, baacke_c_scale, m_min2)
    print(f"[S2-BAACKE] s2_trunc_err_pred = completed_sum_drift x envelope = "
          f"{plateau['completed_sum_drift']:.2e} x {plateau['baacke_envelope']:.3f} = "
          f"{plateau['s2_trunc_err_pred']:.2e} (limit {eps_s2:g}); "
          f"Baacke-law miss |baacke_c_measured - baacke_c| / baacke_c_scale = "
          f"{plateau['baacke_c_miss']:.3f} (limit {BAACKE_MISS_TOL:g})")
    guard_s2_baacke(plateau, eps_s2)

    atomic_savez(paths['band_integrals'],
                 band_n=band_n, s2_max=s2_max,
                 I_n_s2_max=I_n_s2_max, T_n_s2_max=T_n_s2_max,
                 I_n_inf=I_n_inf,
                 eps_s2=eps_s2, s2_step_tol=args.s2_step_tol,
                 n_max=n_max,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[BAND] SUMMARY: {len(band_n)} waves (n = {band_n[0]}..{band_n[-1]}), "
          f"{len(s2_values)} s2 slices to s2_max = {s2_max:g}; sum I_n(inf) over the "
          f"band = {float(np.sum(I_n_inf)):+.6f}")
    print(f"[OK] wrote {paths['band_integrals']}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
