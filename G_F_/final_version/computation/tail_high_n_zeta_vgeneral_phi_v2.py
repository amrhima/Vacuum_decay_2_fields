#!/usr/bin/env python3
"""tail_high_n_zeta_vgeneral_phi_v2.py -- stage 4: the high-n tail of lnD_ren,
the contribution of the partial waves beyond n_max,

    Zcal = sum_{n > n_max} I_n(inf)
         = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2).

a, b, c are the fit coefficients of the fit function

    I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7,

fitted to the computed I_n(inf) = I_n(s2_max) + T_n(s2_max) of the fit window
n = fit_n_start..n_max (pipeline_quadrature.high_n_fit);
zeta(p, n_max + 2) = sum_{n > n_max} (n+1)^-p is the Hurwitz zeta function.
I_n(inf) contains the high-s2 tail T_n, so Zcal covers every s2 of the
partial waves n > n_max.
Three guards abort the stage: N-WINDOW (inside high_n_fit) unless the fit
window holds at least N_WINDOW_MIN_WAVES consecutive partial waves on which
the three powers can be told apart; the other two test the fit, with
A3 = (1/16) Int dr r^5 tr[U_int^3] the analytical coefficient of the
(n+1)^-3 term:
    N-ASYMPTOTE   |a/A3 - 1| <= a3_tol,
    N-TAIL-BOUND  |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2) <= eps_n (the b
                  and c terms of Zcal) and |a - A3| zeta(3, n_max+2) <= eps_n
                  (the change of Zcal when A3 replaces a).

READS   band_integrals_<tag>.npz (stage 3): band_n, I_n_inf;
        band_cutoffs_<tag>.npz (stage 1): fit_n_start, n_max, A3, a3_tol, eps_n;
        the bounce file (--bounce-npz): only to stamp the output and to
        check that the two files above belong to this bounce.
WRITES  tail_high_n_<tag>.npz: Zcal, fit_a, fit_b, fit_c; fit_n_start, n_max, A3,
        a3_tol, eps_n as read; and the three stamps of every stage file.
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
                                              load_background, load_stage_npz,
                                              parse_standard_cli,
                                              provenance_stamp, require_finite,
                                              stage_paths)
from pipeline_quadrature_vgeneral_phi_v2 import high_n_fit
from watchers_guards_vgeneral_phi_v2 import (guard_n_asymptote,
                                             guard_n_tail_bound,
                                             leading_zeta_shift)


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 4: the high-n tail Zcal of lnD_ren '
                    '-- the fit function a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7, '
                    'fitted to I_n(inf) on the fit window [fit_n_start, n_max] '
                    'and summed over n > n_max')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    # the background of the bounce, here only for the stamps of the output
    background = load_background(args.bounce_npz)
    # ---- from stage 1: the fit window [fit_n_start, n_max], the analytical
    # coefficient A3 and the limits a3_tol, eps_n of the two guards ----------
    paths = stage_paths(args.data_dir, args.tag)
    band_cutoffs_npz = load_stage_npz(paths['band_cutoffs'], args.bounce_npz,
                                      'band_adaptive_vgeneral_phi_v2')
    fit_n_start, n_max = (int(band_cutoffs_npz['fit_n_start']),
                          int(band_cutoffs_npz['n_max']))
    A3 = float(band_cutoffs_npz['A3'])
    a3_tol, eps_n = float(band_cutoffs_npz['a3_tol']), float(band_cutoffs_npz['eps_n'])

    # ---- from stage 3: I_n(inf) = I_n(s2_max) + T_n(s2_max) of the band waves
    band_integrals_npz = load_stage_npz(paths['band_integrals'], args.bounce_npz,
                                        'band_integrals_vgeneral_phi_v2')
    band_n = np.asarray(band_integrals_npz['band_n'], int)
    I_n_inf = np.asarray(band_integrals_npz['I_n_inf'], float)
    require_finite(I_n_inf, '[ABORT] non-finite I_n(inf) in the band '
                            'integrals npz')

    # ---- the fit coefficients a, b, c and Zcal (GUARD N-WINDOW inside) ------
    fit_a, fit_b, fit_c, Zcal, subleading_zeta_bound = high_n_fit(
        band_n, I_n_inf, fit_n_start, n_max)
    # A3 != 0: stage 1 aborts on a cancelled A3 before it computes the band
    a_over_A3_dev = abs(fit_a / A3 - 1.0)
    print(f"[TAIL-FIT] I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7 on the fit "
          f"window [{fit_n_start},{n_max}]: a = {fit_a:+.5g} (A3 {A3:+.5g}, "
          f"|a/A3 - 1| = {100*a_over_A3_dev:.1f}%)  b = {fit_b:+.4g}  "
          f"c = {fit_c:+.4g}")

    # ---- GUARD N-ASYMPTOTE: |a/A3 - 1| <= a3_tol ----------------------------
    guard_n_asymptote(fit_a, A3, a3_tol)
    # ---- GUARD N-TAIL-BOUND: the b and c terms of Zcal, and the change of
    # Zcal when A3 replaces a, are each at most eps_n -------------------------
    leading_shift = leading_zeta_shift(fit_a, A3, n_max)
    print(f"[N-TAIL-BOUND] |b| zeta(5,{n_max+2}) + |c| zeta(7,{n_max+2}) = "
          f"{subleading_zeta_bound:.2e}, |a - A3| zeta(3,{n_max+2}) = "
          f"{leading_shift:.2e} (limit {eps_n:g} each)")
    guard_n_tail_bound(subleading_zeta_bound, leading_shift, eps_n)

    atomic_savez(paths['tail_high_n'],
                 fit_a=fit_a, fit_b=fit_b, fit_c=fit_c, Zcal=Zcal,
                 fit_n_start=fit_n_start, n_max=n_max,
                 A3=A3,
                 a3_tol=a3_tol, eps_n=eps_n,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[TAIL] SUMMARY: Zcal = a zeta(3,{n_max+2}) + b zeta(5,{n_max+2}) + "
          f"c zeta(7,{n_max+2}) = {Zcal:+.6f}   (the partial waves n > {n_max})")
    print(f"[OK] wrote {paths['tail_high_n']}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
