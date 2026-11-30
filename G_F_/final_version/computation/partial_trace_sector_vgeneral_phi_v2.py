"""partial_trace_sector_vgeneral_phi_v2.py -- stages 2a (--sector-n 0) and 2b
(--sector-n 1): Delta_n of a dangerous partial wave ("sector n"), n = 0 with
the negative mode or n = 1 with the four zero modes,

    Delta_n = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3(n, s2)
                                   - (n+1)^2/(omega^2_{n,0} + s2)].

G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2) is the traced Green's
function of the partial wave n of Born order >= 3 in U_int, degeneracy
(n+1)^2 included, from the h-ODE engine: a partial trace, the trace of one
partial wave.  (n+1)^2/(omega^2_{n,0} + s2) is the contribution of the
dangerous mode to the partial trace: the negative mode contribution
1/(omega2_00 + s2) or the zero mode contribution 4/(omega2_10 + s2).  It
diverges at s2 = -omega^2_{n,0}; the difference G_partial_trace_n_geq3_sub is
finite there.  Every other eigenvalue of the partial wave is positive (stage 0
accepts no other bounce) and stays in the partial trace.  Above s2_max
G_partial_trace_n_geq3 of the two dangerous partial waves is set to zero
(the guard SECTOR-CUTOFF of stage 7 bounds what is dropped), and the two
Delta_n enter lnD_ren through

    Sigma_dang = Delta_0 + Delta_1 - ln(omega2_00 + s2_max)
                 - 4 ln(omega2_10 + s2_max) + ln|omega2_00|.

The s2 integral runs over an s2-grid from sector_s2_lo to s2_max, geometric
in s2, or, when s2 = -omega^2_{n,0} lies inside it, geometric in the
distance to that point on both sides of it; the part [0, sector_s2_lo] is
added by extrapolation.  The number of nodes is doubled until Delta_n
changes by no more than --sector-step-tol when every second node is left
out (SECTOR-STEP).

READS   the bounce file (--bounce-npz): R, U_int and m_i^2 through
        load_background;
        eig_n<n>_<tag>.npz (stage 0a or 0b): omega2_00 or omega2_10;
        band_cutoffs_<tag>.npz (stage 1, the band of the partial waves
        n = 2..n_max): the numerical cutoff s2_max and s2_min, the lowest s2
        node of the band.
WRITES  sector_n<n>_<tag>.npz, with M the number of nodes of the final grid:
    Delta_n           ()    the integral above
    s2_sector         (M,)  the s2-grid
    G_partial_trace_n_geq3      (M,)  Gbar^(k>=3)_n(s2) on it
    G_partial_trace_n_geq3_sub  (M,)  G_partial_trace_n_geq3
                                      - (n+1)^2/(omega^2_{n,0} + s2)
    G_partial_trace_n_minus_fv  (M,)  Gbar_n - Gbar^v_n, the partial trace of
                                      all Born orders >= 1 in U_int:
                                      G_partial_trace_n_born_order_1
                                      + G_partial_trace_n_born_order_2
                                      + G_partial_trace_n_geq3
    G_partial_trace_n_born_order_1, G_partial_trace_n_born_order_2
                                (M,)  the partial traces of Born order 1 and
                                      2 in U_int
    G_partial_trace_n_fv        (M,)  Gbar^v_n, the free partial trace, its
                                      radial integral cut at r_max
    omega2_00 | omega2_10   ()  omega^2_{n,0}
    deg               ()    (n+1)^2
    s2_max, sector_s2_lo    ()  the two ends of the s2-grid
    sector_s2_lo_is_default ()  False when --sector-s2-lo was given
    sector_step_tol   ()    the limit of SECTOR-STEP
    and the three stamps of every stage file.
"""
import argparse
import os
import sys
import time

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              load_background, load_stage_npz,
                                              parse_standard_cli,
                                              provenance_stamp, stage_paths)
from pipeline_quadrature_vgeneral_phi_v2 import (adaptive_sector_integral,
                                                 sector_s2_lo_default)


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stages 2a/2b: Delta_n = -Int_0^{s2_max} '
                    'ds2 [G_partial_trace_n_geq3(n, s2) - (n+1)^2/'
                    '(omega^2_{n,0} + s2)] of the dangerous partial wave '
                    'n = 0 or 1, its dangerous mode contribution taken out')
    add_standard_cli(ap)
    ap.add_argument('--sector-n', type=int, choices=(0, 1), required=True,
                    help='the dangerous partial wave: 0 (negative mode) or 1 '
                         '(zero modes)')
    ap.add_argument('--sector-s2-lo', type=float, default=None,
                    help='lower end of the s2-grid; default: s2_min, the '
                         'lowest s2 node of the band, lowered to '
                         '|omega^2_{n,0}|/10 when s2_min < |omega^2_{n,0}| '
                         '< 10 s2_min')
    ap.add_argument('--sector-nodes', type=int, default=81,
                    help='nodes N of the first s2-grid: rounded up to N = 1 '
                         'mod 4, it must be at least 61 (a grid split at the '
                         'pole has N + 1 nodes); N -> 2N - 1 until '
                         'SECTOR-STEP passes')
    ap.add_argument('--sector-step-tol', type=float, default=1e-3,
                    help='SECTOR-STEP limit: the largest change of Delta_n '
                         'allowed when every second s2 node is left out')
    args = parse_standard_cli(ap)
    n = args.sector_n

    # the bounce on its radial grid R with the interaction Hessian U_int(r)
    # and the squared masses m_i^2, and the h-ODE engine on it, whose
    # solution at an s2 node gives the partial traces of the partial wave n
    background = load_background(args.bounce_npz)
    engine = GreensFunction(background['R'], background['U_int_matrix'],
                            background['m2'])
    paths = stage_paths(args.data_dir, args.tag)

    # from stage 1: the numerical cutoff s2_max of the s2 integrals and
    # s2_min, the lowest s2 node of the band
    band_cutoffs_npz = load_stage_npz(paths['band_cutoffs'], args.bounce_npz,
                                      'band_adaptive_vgeneral_phi_v2')
    s2_max = float(band_cutoffs_npz['s2_max'])
    s2_min = float(band_cutoffs_npz['s2_min'])

    # from stage 0a (n = 0) or 0b (n = 1): omega2_n0 = omega^2_{n,0}, the
    # eigenvalue of the dangerous mode (key omega2_00 or omega2_10); eig_stage
    # is the code that writes this file, named if the file is missing
    eig_stage = ('eigenvalue_neg_vgeneral_phi_v2' if n == 0
                 else 'eigenvalue_zero_vgeneral_phi_v2')
    eig_npz = load_stage_npz(paths[f'eig_n{n}'], args.bounce_npz, eig_stage)
    omega2_n0 = float(eig_npz[f'omega2_{n}0'])

    # the lower end of the s2-grid: --sector-s2-lo, else s2_min, lowered to
    # |omega2_n0|/10 when s2_min < |omega2_n0| < 10 s2_min (the grid then
    # starts a decade below s2 = |omega2_n0|).  Not above s2_min: the figures
    # of the parts of lnD_ren need the running integral at the band nodes.
    sector_s2_lo = (float(args.sector_s2_lo) if args.sector_s2_lo is not None
                    else sector_s2_lo_default(s2_min, omega2_n0))
    print(f"[SECTOR n={n}] omega2_{n}0 = {omega2_n0:+.10e} (from eig_n{n}); "
          f"s2-grid from {sector_s2_lo:g} to s2_max = {s2_max:g}")

    # ---- Delta_n = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3
    #                                     - (n+1)^2/(omega2_n0 + s2)]
    # with its s2-grid s2_sector, the partial traces on it
    # (G_partial_trace_n_geq3, G_partial_trace_n_geq3_sub, and in
    # G_partial_traces: G_partial_trace_n_minus_fv,
    # G_partial_trace_n_born_order_1, G_partial_trace_n_born_order_2,
    # G_partial_trace_n_fv) and sector_step_meter, the change of Delta_n when
    # every second node is left out -----------------------------------------
    t_start = time.time()
    (s2_sector, G_partial_trace_n_geq3, G_partial_trace_n_geq3_sub, Delta_n,
     sector_step_meter, G_partial_traces) = adaptive_sector_integral(
        engine, n, omega2_n0, sector_s2_lo, s2_max,
        args.sector_nodes, args.sector_step_tol)
    runtime_s = time.time() - t_start

    # the eigenvalue under its own key, omega2_00 or omega2_10
    dangerous_mode_keys = {f'omega2_{n}0': omega2_n0}
    sector_npz_path = paths[f'sector_n{n}']
    atomic_savez(sector_npz_path,
                 s2_sector=s2_sector,
                 G_partial_trace_n_geq3=G_partial_trace_n_geq3,
                 G_partial_trace_n_geq3_sub=G_partial_trace_n_geq3_sub,
                 G_partial_trace_n_minus_fv=G_partial_traces['G_partial_trace_n_minus_fv'],
                 G_partial_trace_n_born_order_1=G_partial_traces['G_partial_trace_n_born_order_1'],
                 G_partial_trace_n_born_order_2=G_partial_traces['G_partial_trace_n_born_order_2'],
                 G_partial_trace_n_fv=G_partial_traces['G_partial_trace_n_fv'],
                 Delta_n=Delta_n,
                 sector_step_tol=float(args.sector_step_tol),
                 deg=float((n + 1) ** 2),        # (n+1)^2 angular degeneracy
                 s2_max=s2_max,
                 sector_s2_lo=sector_s2_lo,
                 sector_s2_lo_is_default=(args.sector_s2_lo is None),
                 **dangerous_mode_keys,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[SECTOR n={n}] Delta_{n} = {Delta_n:+.6f} on {len(s2_sector)} "
          f"s2 nodes (SECTOR-STEP {sector_step_meter:.2e}, limit "
          f"{args.sector_step_tol:g}); {runtime_s:.1f} s")
    print(f"[OK] wrote {sector_npz_path}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
