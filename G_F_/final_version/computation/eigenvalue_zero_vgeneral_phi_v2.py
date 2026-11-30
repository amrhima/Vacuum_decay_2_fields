"""eigenvalue_zero_vgeneral_phi_v2.py -- stage 0b: the zero mode eigenvalue
omega2_10 = omega^2_{1,0} of the bounce, and det C(n = 1, s2) against s2.

The four zero modes of the bounce, dphi_b/dx_mu (mu = 1..4: the translations
of its center), lie in the partial wave n = 1 and have the eigenvalue
omega^2_{1,0} = 0.  Like every eigenvalue of a partial wave it shows as a
zero s2_z of the determinant of the constant Wronskian C(n, s2),

    det C(n = 1, s2_z) = 0,     omega2_10 = -s2_z,

and the computed s2_z differs from zero by the numerical error of the bounce
and of the h-ODE solve.

s2_z is found by the mode census of stage 0 (the search for the dangerous mode
eigenvalues; of the zero crossings of n = 1 it is the one nearest s2 = 0) and
stored in the bounce file.  This stage reads it, compares omega2_10 with its
exact value 0 (the warning ZERO-MODE when |omega2_10| lies above the trust
level zero_mode_trust of the census) and adds the curve det C(n = 1, s2) of
the det C figure.  It stops unless stage 0 accepted the bounce (census_accept:
exactly one negative mode eigenvalue, in n = 0, and one zero mode eigenvalue,
in n = 1, not below -zero_mode_tol).

READS   the bounce file (--bounce-npz): R, U_int, m_i^2 and m_min2 through
        load_background, and the mode census (keys census_*).
WRITES  eig_n1_<tag>.npz, with P the number of nodes of the s2-grid:
    omega2_10         ()      omega^2_{1,0} = -s2_z
    s2_scan           (P,)    the s2-grid of the det C curve
    det_scan          (P,)    det C(n = 1, s2) on it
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

from bounce_polish_vgeneral_phi_v2 import POLISH_TOL
from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp, stage_paths)
from mode_census_vgeneral_phi_v2 import (DET_SCAN_PTS, det_C_scan,
                                         stored_census,
                                         variational_s2_ceiling,
                                         zero_mode_s2_low)


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 0b: the zero mode eigenvalue '
                    'omega2_10, read from the mode census of stage 0 and '
                    'compared with its exact value 0 (warning ZERO-MODE), and '
                    'the curve det C(n = 1, s2)')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    # the bounce on its radial grid R with the interaction Hessian U_int(r)
    # and the squared masses m_i^2, and the h-ODE engine on it, whose
    # solution at (n, s2) gives the constant Wronskian C(n, s2)
    background = load_background(args.bounce_npz)
    engine = GreensFunction(background['R'], background['U_int_matrix'], background['m2'])

    # ---- omega2_10 = -s2_z from the mode census of stage 0 ------------------
    # stored_census: the keys census_* of the bounce file (None if one is
    # missing).  census_s2_z is the zero crossing of an eigenvalue of
    # C(n = 1, s2) nearest s2 = 0, the one of the zero mode.  census_accept
    # is the verdict of stage 0: exactly one negative mode eigenvalue (n = 0)
    # and one zero mode eigenvalue (n = 1).
    with np.load(args.bounce_npz) as bounce_data:
        census = stored_census(bounce_data)
    if census is None or not census['census_accept']:
        raise SystemExit(
            f'[ABORT NEGATIVE-EIGENVALUES] stage 0 has not accepted the '
            f'bounce of {args.bounce_npz} (no stored mode census, or its '
            f'verdict census_accept is False): lnD_ren is computed only for '
            f'a bounce with exactly one negative mode eigenvalue.  Stage 0 '
            f'(bounce_vgeneral_phi_v2) runs the mode census and prints the '
            f'eigenvalues it finds.')
    s2_z = census['census_s2_z']                  # det C(n = 1, s2_z) = 0
    omega2_10 = -s2_z
    crossing_resid = census['census_n1_resid']    # |det C(n = 1, s2_z)|

    # ---- ZERO-MODE: omega2_10 against its exact value 0 ---------------------
    # The census stores two levels of |s2_z| for this bounce, zero_mode_tol >
    # zero_mode_trust (fixed fractions of the part of its first n = 1 window
    # below s2 = 0).  The gate of stage 0 has stopped a bounce with
    # omega2_10 < -zero_mode_tol (the partial wave n = 1 would hold four
    # negative modes).  Below zero_mode_trust the zero mode eigenvalue counts
    # as converged; above it this stage prints a warning, and the run
    # continues.
    # omega2_10 sees the error of the bounce only where the zero mode
    # dphi_b/dr is large, at the bubble wall: the bounce sensitivity
    # indicator of lnD_ren is eps_bounce (stage 7).
    zero_mode_tol = census['census_zero_mode_tol']
    zero_mode_trust = census['census_zero_mode_trust']
    remedy = ("  The exact value is 0: the offset is numerical, most likely "
              "from the bounce.  Compare a run with a tighter tolerance of "
              "its boundary-value solve (VGENERAL_PHI_POLISH_TOL, e.g. "
              f"{POLISH_TOL / 10:g} instead of {POLISH_TOL:g}) in a new "
              "--data-dir; a rerun in this one reuses the stored bounce file.")
    if abs(omega2_10) > zero_mode_trust:
        print(f"[WARN ZERO-MODE] |omega2_10| = {abs(omega2_10):.2e} is above "
              f"the trust level {zero_mode_trust:.4e} (omega2_10 = "
              f"{omega2_10:+.6e}; the gate of stage 0 stops below "
              f"{-zero_mode_tol:.4e}).  "
              f"The run continues: judge lnD_ren by eps_bounce (stage 7).\n"
              + remedy, file=sys.stderr)
    else:
        print(f"[ZERO-MODE] |omega2_10| = {abs(omega2_10):.2e} is within the "
              f"trust level {zero_mode_trust:.4e}: zero within the numerical "
              f"accuracy")

    # ---- det C(n = 1, s2) against s2, the curve of the det C figure: a
    # linear s2-grid of P = DET_SCAN_PTS nodes around s2 = 0,
    #     s2_j    = s2_low + j (s2_high - s2_low)/(P - 1),   j = 0..P-1,
    #     s2_high = (1 + eps) |min_r lambda_Hessian(r)|,
    #     s2_low  = -min(s2_high, c m_min2),
    # with min_r lambda_Hessian(r) the most negative eigenvalue of the
    # Hessian H'(phi_b(r)) = diag(m_i^2) + U_int(r) over all radii r, eps a
    # small margin and m_min2 = min_i m_i^2.  c = CONTINUUM_MARGIN is slightly
    # below one: the grid ends short of s2 = -m_min2, the threshold of the
    # continuous spectrum.  It is the window of the mode census of n = 1, so
    # every zero crossing the census finds lies on the curve.
    s2_high = variational_s2_ceiling(background['U_int_matrix'], background['m2'])
    s2_low = zero_mode_s2_low(s2_high, background['m_min2'])
    s2_scan = np.linspace(s2_low, s2_high, DET_SCAN_PTS)
    det_scan = det_C_scan(engine, 1, s2_scan)

    eig_npz_path = stage_paths(args.data_dir, args.tag)['eig_n1']
    atomic_savez(eig_npz_path,
                 omega2_10=omega2_10,
                 s2_scan=s2_scan, det_scan=det_scan,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[EIG n=1] omega2_10 = -s2_z = {omega2_10:+.6e} "
          f"(|det C(n = 1, s2_z)| = {crossing_resid:.2e}); det C curve on "
          f"[{s2_low:.6e}, {s2_high:.6e}]")
    print(f"[OK] wrote {eig_npz_path}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
