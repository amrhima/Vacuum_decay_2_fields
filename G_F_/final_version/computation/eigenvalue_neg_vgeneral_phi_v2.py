"""eigenvalue_neg_vgeneral_phi_v2.py -- stage 0a: the negative mode eigenvalue
omega2_00 = omega^2_{0,0} of the bounce, and det C(n = 0, s2) against s2.

An eigenvalue omega^2 of the partial wave n shows as a zero s2_z of the
determinant of the constant Wronskian C_ab(n, s2) = delta_ab + h^-_{ab}(inf),

    det C(n, s2_z) = 0,     omega^2 = -s2_z,

where the radial Green's function, which contains C^-1, has an isolated pole.
The partial wave n = 0 holds the negative mode: s2_z > 0, omega2_00 < 0.

The zero crossing s2_z is found by the mode census of stage 0 (the search for
the dangerous mode eigenvalues: the eigenvalues lambda_k(s2) of C on a coarse
s2-grid, a refined grid at every sign change, then brentq) and stored in the
bounce file.  This stage reads it and adds the curve det C(n = 0, s2) of the
det C figure.  It stops unless stage 0 accepted the bounce (census_accept:
exactly one negative mode eigenvalue, in n = 0, and one zero mode eigenvalue,
in n = 1).

READS   the bounce file (--bounce-npz): R, U_int and m_i^2 through
        load_background, and the mode census (keys census_*).
WRITES  eig_n0_<tag>.npz, with P the number of nodes of the s2-grid:
    omega2_00         ()      omega^2_{0,0} = -s2_z
    s2_scan           (P,)    the s2-grid of the det C curve
    det_scan          (P,)    det C(n = 0, s2) on it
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

from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp, stage_paths)
from mode_census_vgeneral_phi_v2 import (DET_SCAN_PTS, det_C_scan,
                                         negative_mode_window, stored_census)


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 0a: the negative mode eigenvalue '
                    'omega2_00, read from the mode census of stage 0, and '
                    'the curve det C(n = 0, s2)')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    # the bounce on its radial grid R with the interaction Hessian U_int(r)
    # and the squared masses m_i^2, and the h-ODE engine on it, whose
    # solution at (n, s2) gives the constant Wronskian C(n, s2)
    background = load_background(args.bounce_npz)
    engine = GreensFunction(background['R'], background['U_int_matrix'], background['m2'])

    # ---- omega2_00 = -s2_z from the mode census of stage 0 ------------------
    # stored_census: the keys census_* of the bounce file (None if one is
    # missing).  census_n0_s2 holds every s2 at which an eigenvalue of
    # C(n = 0, s2) is zero.  census_accept is the verdict of stage 0, exactly
    # one negative mode eigenvalue (n = 0) and one zero mode eigenvalue
    # (n = 1): census_n0_s2 then has one entry, s2_z of the negative mode.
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
    s2_z = float(census['census_n0_s2'][0])       # det C(n = 0, s2_z) = 0
    omega2_00 = -s2_z
    crossing_resid = census['census_n0_resid']    # |det C(n = 0, s2_z)|

    # ---- det C(n = 0, s2) against s2, the curve of the det C figure, on the
    # s2 window of the mode census: a geometric s2-grid of P = DET_SCAN_PTS
    # nodes (the grid of the figure; the census has its own coarse s2-grid
    # on this window),
    #     s2_j    = s2_low q^j,  q = (s2_high/s2_low)^(1/(P - 1)),  j = 0..P-1,
    #     s2_high = (1 + eps) |min_r lambda_Hessian(r)|,
    #     s2_low  = f_0 s2_high.
    # min_r lambda_Hessian(r) is the most negative eigenvalue of the Hessian
    # H'(phi_b(r)) = diag(m_i^2) + U_int(r) over all radii r and eps a small
    # margin: no zero crossing s2_z = -omega^2 lies above s2_high.  f_0 is
    # the accuracy floor of the eigenvalue of C(n = 0, s2 = 0) nearest
    # zero. --------------------------------------------------------------
    s2_low, s2_high = negative_mode_window(engine, background['U_int_matrix'],
                                           background['m2'])
    s2_scan = np.geomspace(s2_low, s2_high, DET_SCAN_PTS)
    det_scan = det_C_scan(engine, 0, s2_scan)

    eig_npz_path = stage_paths(args.data_dir, args.tag)['eig_n0']
    atomic_savez(eig_npz_path,
                 omega2_00=omega2_00,
                 s2_scan=s2_scan, det_scan=det_scan,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[EIG n=0] omega2_00 = -s2_z = {omega2_00:+.10e} "
          f"(|det C(n = 0, s2_z)| = {crossing_resid:.2e}); det C curve on "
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
