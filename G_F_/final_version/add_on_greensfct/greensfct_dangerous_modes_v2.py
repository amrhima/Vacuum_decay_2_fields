#!/usr/bin/env python3
"""greensfct_dangerous_modes_v2.py -- dangerous mode contributions to G_n.

The contributions of the dangerous modes to the radial off-coincident Green's
function G_n (add-on, run by hand): the negative mode (n = 0, omega2_00 < 0)
and the four zero modes (n = 1, omega2_10 ~ 0), each

    phi^f_i(r) phi^f_j(r') / (omega^2_{n,0} + s2),

the term that the projection operator removes from G_n (G_n minus it is the
projected G^perp_n):

    python3 greensfct_dangerous_modes_v2.py --s2 <s2> [--n-r 300] [--data-dir <dir>] [--tag <tag>]

For n = 0 and n = 1:
  1. omega^2_{n,0} = -s2_z, the zero crossing of det C(n, s2) found by the
     mode census of stage 0, from eig_n0 / eig_n1; C(n, s2_z) must be
     singular on this engine, else the code aborts.
  2. The normalized eigenfunction phi^f_i(r) from the basisfunctions at s2_z
     (eigenfunction_from_null_vectors); for n = 1 its overlap with the
     normalized dphi_b/dr (translation_mode) is printed.
  3. The contribution at r' = r and at every (r, r').  It carries no factor
     (n+1)^2: the (n+1)^2 degenerate modes of the wave share phi^f.  Traced,
         (n+1)^2 sum_i Int dr r^3 phi^f_i(r)^2/(omega^2_{n,0} + s2) = (n+1)^2/(omega^2_{n,0} + s2)
                                                                     = Pbar_n(s2),
     the negative or zero mode contribution that the sector stages 2a, 2b
     subtract from G_partial_trace_n_geq3; every other add-on code keeps it inside G_n.

READS   the bounce file (--bounce-npz) through load_background; eig_n0_<tag>.npz,
        eig_n1_<tag>.npz (stages 0a, 0b): omega2_00, omega2_10.  The radial grid is
        radial_grid, so at the same --n-r it is the grid of
        greensfct_off_coincident_radial_v2.py and the two outputs can be
        subtracted point by point.
WRITES  greensfct_dangerous_modes_v2_<tag>_s2<v>.npz: r_grid (nr,), s2,
        omega2_00, omega2_10, phi_f_n0, phi_f_n1 (nr, N), pole_term_matrix_coinc_n0,
        _n1 (nr, N, N) [the contribution at r' = r], pole_term_matrix_offc_n0, _n1
        (nr, nr, N, N) [at every (r, r')], null_quality_n0, _n1 and
        match_dev_n0, _n1 [the checks of eigenfunction_from_null_vectors],
        overlap_dphi_n1 and the stamps bounce_sha, potential_id, code_version.
"""
import argparse

import numpy as np
from scipy.interpolate import CubicSpline

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine,
                                  check_cli, log_bessel_tables, radial_grid,
                                  resolve_bounce,
                                  save_greensfct_npz)
# the toolbox import above is what puts computation/ on sys.path
from pipeline_helpers_vgeneral_phi_v2 import (load_stage_npz, radius_first,
                                              s2_filetag, stage_paths,
                                              wall_radius)
# the mode census's level for a located zero crossing of det C
from mode_census_vgeneral_phi_v2 import VERIFY_FRAC

# the two dangerous partial waves: n -> (its eig file in stage_paths, the key
# of omega^2_{n,0} in it, the stage that writes it)
DANGEROUS_WAVE_EIG_SOURCES_N0_N1 = {0: ('eig_n0', 'omega2_00', 'eigenvalue_neg_vgeneral_phi_v2'),
                                    1: ('eig_n1', 'omega2_10', 'eigenvalue_zero_vgeneral_phi_v2')}


# --------------------------------------------------------------------------- #
#  The eigenfunction at an eigenvalue, from the null vectors of C             #
# --------------------------------------------------------------------------- #
def eigenfunction_from_null_vectors(engine, n, s2_z, r_grid, r_w):
    """The normalized eigenfunction phi^f_i(r) of the partial wave n at its
    eigenvalue omega^2_{n,0} = -s2_z, shape (nr, N), from the basisfunctions at
    s2_z; no eigenvalue problem is solved.  At an eigenvalue one function is a
    combination of the - basisfunctions (regular at r = 0) and also of
    the + basisfunctions (decaying):

        psi^f_i(r) = sum_alpha a_alpha phi^-_{i alpha}(r) = sum_alpha b_alpha phi^+_{i alpha}(r).

    Its Wronskian with every basisfunction vanishes, so C a = 0 and b^T C = 0
    (C_{alpha beta} = r^3 times the Wronskian of phi^+_alpha and phi^-_beta):
    a and b are the right and the left null vector of C.  Each form is used
    where it is accurate, the - form inside and the + form outside, joined
    where |psi^f| is largest inside the bubble wall, r <= r_w.  Then

        phi^f_i = psi^f_i / sqrt(N),   N = sum_i Int dr r^3 psi^f_i(r)^2.

    Returns dict(phi_f (nr, N), match_dev, null_quality)."""
    # the two branches at s2_z, from the engine directly: solve_branches would
    # abort there, where det C = 0
    state_minus = engine.solve_on_grid('-', n, s2_z, r_grid)[0]   # [0]: the one point (n, s2_z)
    state_plus = engine.solve_on_grid('+', n, s2_z, r_grid)[0]
    branch_objects = engine.branch_objects(n, s2_z, state_minus, state_plus)
    nu, kappa_i = branch_objects['nu'], branch_objects['kappa_i']

    # a, b from the singular value decomposition C = U diag(S) Vt (S descending,
    # so the last singular pair is the smallest): the last right singular vector
    # solves C a = 0, the last left one b^T C = 0 (both of unit length; the
    # joining below fixes the common factor of the b_alpha)
    C_matrix = branch_objects['C_matrix']
    U_matrix, S, Vt_matrix = np.linalg.svd(C_matrix)
    a_alpha = Vt_matrix[-1, :]         # the coefficients of the - basisfunctions
    b_alpha = U_matrix[:, -1]          # the coefficients of the + basisfunctions
    # null_quality: the smallest singular value of C against the size
    # 1 + max|C - 1| of the two terms of C = 1 + h^-(inf) before they cancel;
    # ~0 at an eigenvalue (a scale outside the singular values of C, so the
    # check holds at N = 1 too, where C is a single number)
    null_quality = float(S[-1] / (1.0 + np.max(np.abs(C_matrix - np.eye(engine.N)))))
    if null_quality > VERIFY_FRAC:
        raise RuntimeError(
            f'[ABORT DANG-MODES] wave n={n}: C(n, s2={s2_z:+.9e}) is not '
            f'singular (sigma_min/(1 + max|C - 1|) = {null_quality:.2e} > '
            f'{VERIFY_FRAC:g}): the eigenvalue of the eig file, from the mode '
            f'census stored in the bounce file, is not one of this engine on '
            f'this bounce (a census made by another version of the '
            f'pipeline).  Start again from stage 0 with another --tag or '
            f'--data-dir, then stages 0a, 0b, so that the bounce and its mode '
            f'census are solved anew.')

    # the two forms of psi^f on the grid, (nr, N) each, with
    # B^-_i = I_nu(kappa_i r)/r and B^+_i = K_nu(kappa_i r)/r:
    #     psi_minus_i(r) = B^-_i(r) sum_alpha [delta_{i alpha} + h^-_{i alpha}(r)] a_alpha
    #     psi_plus_i(r)  = B^+_i(r) sum_alpha [delta_{i alpha} + h^+_{i alpha}(r)] b_alpha
    # (log_bessel_tables gives [field component, radius]; radius_first turns
    # this into [radius, field component])
    logI, logK = log_bessel_tables(nu, kappa_i, r_grid)          # (N, nr)
    psi_minus = (radius_first(np.exp(logI)) / r_grid[:, None]
                 * (branch_objects['one_plus_h_minus_matrix'] @ a_alpha))
    psi_plus = (radius_first(np.exp(logK)) / r_grid[:, None]
                * (branch_objects['one_plus_h_plus_matrix'] @ b_alpha))

    # join the two forms where |psi^f| is largest inside the wall, r <= r_w
    # (the first n_inside grid points): further out the - form can grow back
    # (the remainder of C a at the eigenvalue, of solver precision, rides on
    # the growing I_nu(kappa_i r), fastest in the heaviest field component) and
    # overtake the mode before r_max.  match_coeff, the common factor of the
    # b_alpha, makes the two forms equal at the joining point.
    n_inside = np.count_nonzero(r_grid <= r_w)
    i_match_radius = int(np.argmax(np.max(np.abs(psi_minus[:n_inside]), axis=1)))
    i_match_component = int(np.argmax(np.abs(psi_minus[i_match_radius])))
    match_coeff = psi_minus[i_match_radius, i_match_component] / psi_plus[i_match_radius, i_match_component]
    # match_dev: the relative jump of psi^f at the next grid radius (at the
    # joining radius the two forms agree by construction in the joining field
    # component, which at N = 1 is the only one)
    i_seam = min(i_match_radius + 1, len(r_grid) - 1)
    match_dev = float(np.max(np.abs(psi_minus[i_seam] - match_coeff * psi_plus[i_seam]))
                      / np.max(np.abs(psi_minus[i_seam])))
    psi = np.where((np.arange(len(r_grid)) <= i_match_radius)[:, None],
                   psi_minus, match_coeff * psi_plus)

    # phi^f = psi^f/sqrt(N), N = sum_i Int dr r^3 psi^f_i^2 (trapezoid rule),
    # with the sign the null vectors leave open fixed so that the joining
    # component of phi^f is positive (phi^f_i phi^f_j does not depend on it)
    norm = np.sqrt(np.trapezoid(r_grid**3 * np.sum(psi**2, axis=1), r_grid))
    phi_f = psi / norm * np.sign(psi[i_match_radius, i_match_component])
    return dict(phi_f=phi_f, match_dev=match_dev, null_quality=null_quality)


def translation_mode(background, r_grid):
    """dphi^b_i/dr, normalized like phi^f (sum_i Int dr r^3 (dphi^b_i/dr)^2 = 1),
    shape (nr, N): the radial part of the four zero modes, since differentiating
    the equation of motion gives M(s2 = 0) d_mu phi_b = 0.  The derivative is that
    of a cubic spline through the stored bounce (nu=1: scipy's first derivative,
    not the Bessel order)."""
    dphi = CubicSpline(background['R'], background['phi_b'], axis=0)(r_grid, nu=1)
    norm = np.sqrt(np.trapezoid(r_grid**3 * np.sum(dphi**2, axis=1), r_grid))
    return dphi / norm


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap)                       # --s2, --n-r, --data-dir, --bounce-npz, --tag
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    r_grid = radial_grid(engine, args.n_r)   # the radial code's grid at the same --n-r
    r_w = wall_radius(background['R'], background['phi_b'])   # psi^f is joined inside r <= r_w
    s2 = args.s2
    print(f'[DANG-MODES] s2={s2:g}  N={engine.N}  nr={len(r_grid)}')

    # an s2 closer than s2_resolution = 1e-8 min_i m_i^2 to -omega^2_{n,0} counts
    # as the eigenvalue itself, where the contribution is infinite
    s2_resolution = 1e-8 * float(np.min(engine.m2))
    stored_arrays = dict(r_grid=r_grid, s2=s2)
    for n, (eig_key, omega2_key, stage) in DANGEROUS_WAVE_EIG_SOURCES_N0_N1.items():
        # ---- 1. omega^2_{n,0} from the eig file ------------------------------
        eig_npz = load_stage_npz(stage_paths(args.data_dir, args.tag)[eig_key],
                                 bounce_npz, rerun_hint=stage)
        omega2_n0 = float(eig_npz[omega2_key])
        if abs(omega2_n0 + s2) <= s2_resolution:
            raise RuntimeError(
                f'[ABORT DANG-MODES] s2={s2:g} sits at the eigenvalue of the wave '
                f'n={n}, s2 = -omega2_n0 = {-omega2_n0:.9e}: the contribution '
                f'phi_f phi_f/(omega2_n0 + s2) is infinite there -- choose another s2.')
        print(f'[DANG-MODES n={n}] eigenvalue omega2_n0 = {omega2_n0:+.8e} (eig file)')

        # ---- 2. the eigenfunction phi^f from the null vectors of C -----------
        mode = eigenfunction_from_null_vectors(engine, n, -omega2_n0, r_grid, r_w)
        phi_f = mode['phi_f']                                  # (nr, N)
        print(f'[CHECK n={n}] null quality sigma_min/(1 + max|C - 1|) = '
              f'{mode["null_quality"]:.2e} (~0 at an eigenvalue); '
              f'jump where the two forms of psi^f are joined = {mode["match_dev"]:.2e}')

        # ---- 3. the contribution of the mode at this s2 ----------------------
        #     at r' = r:         phi^f_i(r) phi^f_j(r)  / (omega^2_{n,0} + s2)   (pole_term_matrix_coinc)
        #     at every (r, r'):  phi^f_i(r) phi^f_j(r') / (omega^2_{n,0} + s2)   (pole_term_matrix_offc)
        # (np.einsum letters: r, s the radii r, r'; i, j the field components)
        pole_term_matrix_coinc = np.einsum('ri,rj->rij', phi_f, phi_f) / (omega2_n0 + s2)
        pole_term_matrix_offc = np.einsum('ri,sj->rsij', phi_f, phi_f) / (omega2_n0 + s2)

        stored_arrays[omega2_key] = omega2_n0
        stored_arrays[f'phi_f_n{n}'] = phi_f
        stored_arrays[f'pole_term_matrix_coinc_n{n}'] = pole_term_matrix_coinc
        stored_arrays[f'pole_term_matrix_offc_n{n}'] = pole_term_matrix_offc
        stored_arrays[f'null_quality_n{n}'] = mode['null_quality']
        stored_arrays[f'match_dev_n{n}'] = mode['match_dev']
        if n == 1:
            # |sum_i Int dr r^3 phi^f_i dphi^b_i/dr|, both normalized: near 1 when
            # phi^f is the zero mode dphi^b/dr (the sign of phi^f is free)
            phi_f_translation = translation_mode(background, r_grid)
            overlap = float(np.trapezoid(r_grid**3 * np.sum(phi_f * phi_f_translation, axis=1), r_grid))
            stored_arrays['overlap_dphi_n1'] = abs(overlap)
            print(f'[CHECK n=1] overlap of phi_f_n1 with the normalized dphi_b/dr = '
                  f'{abs(overlap):.6f} (near 1 for the zero mode)')

    npz_name = (f'greensfct_dangerous_modes_v2_{args.tag}'
                f'_s2{s2_filetag(s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{npz_name}', bounce_npz, background,
                       **stored_arrays)


if __name__ == '__main__':
    main()
