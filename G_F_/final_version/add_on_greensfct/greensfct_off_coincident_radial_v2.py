#!/usr/bin/env python3
"""greensfct_off_coincident_radial_v2.py -- radial off-coincident Green's function.

[G_n(r, r', s2)]_ij of one partial wave n at one s2 (add-on, run by hand):

    python3 greensfct_off_coincident_radial_v2.py --s2 <s2> --n <n>

With nu = n + 1 and kappa_i = sqrt(m_i^2 + s2), the fundamental matrices of
the - branch (regular at r = 0) and of the + branch (decaying at r -> inf),

    phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
    B^-_i(r) = I_nu(kappa_i r)/r,   B^+_i(r) = K_nu(kappa_i r)/r,

and their constant Wronskian C_ab = r^3 W_ab = delta_ab + h^-_{ab}(inf) give

    r > r':  [G_n(r, r', s2)]_ij = sum_ab phi^+_{ia}(r) [C^-1]_ba phi^-_{jb}(r')
    r < r':  [G_n(r, r', s2)]_ij = sum_ab phi^-_{ia}(r) [C^-1]_ab phi^+_{jb}(r')

(build_G_n).  The second line is the first with (r, i) and (r', j) exchanged,
so the reciprocity [G_n(r, r')]_ij = [G_n(r', r)]_ji holds by construction for
r != r'; at r = r' it is the continuity of G_n (coincident_symmetry_dev).
G_n is not projected: for n = 0, 1 it contains the negative mode and the zero
mode contribution phi^f_i(r) phi^f_j(r')/(omega^2_{n,0} + s2), which
greensfct_dangerous_modes_v2.py computes on the same grid.  At s2 = -omega^2 of
an eigenvalue of the wave, det C(n, s2) = 0 and G_n has a pole: the code aborts
there (solve_branches).

READS   the bounce file (--bounce-npz) through load_background: R, m_i^2 and
        U_int(r) = H'(phi_b(r)) - diag(m_i^2), on which the h-ODE engine solves
        the two branches.
WRITES  greensfct_off_coincident_radial_v2_<tag>_n<n>_s2<v>.npz: r_grid (nr,),
        G_n_matrix (nr, nr, N, N) [axes r, r', i, j], C_matrix, kappa_i, n, s2,
        coincident_sym_dev (coincident_symmetry_dev), the stamps bounce_sha,
        potential_id, code_version, and for the figures h_minus_matrix, h_plus_matrix
        (nr, N, N) and log_B_minus_fv = ln B^-_i(r), log_B_plus_fv = ln B^+_i(r)
        (nr, N) (B^pm themselves leave the float64 range at small r for large nu).
"""
import argparse

import numpy as np

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine, radial_grid,
                                  resolve_bounce, save_greensfct_npz,
                                  solve_branches, log_bessel_tables,
                                  check_cli)
# the toolbox import above is what puts computation/ on sys.path
from pipeline_helpers_vgeneral_phi_v2 import radius_first, s2_filetag


def build_G_n(engine, n, s2, r_grid, branch_objects=None):
    """[G_n(r, r', s2)]_ij on r_grid x r_grid, shape (nr, nr, N, N) [axes r, r', i, j],
    from the two branches at (n, s2): branch_objects, when the caller has solved the wave
    already (solve_waves, all waves of a sum together), else one solve here
    (solve_branches).  It is written as

        r >= r':  B^+_i(r) B^-_j(r') sum_ab [delta_ia + h^+_{ia}(r)] [C^-1]_ba [delta_jb + h^-_{jb}(r')]
        r <  r':  B^-_i(r) B^+_j(r') sum_ab [delta_ia + h^-_{ia}(r)] [C^-1]_ab [delta_jb + h^+_{jb}(r')]

    (the first line is used at r = r' too, where the two agree).  Returns
    (G_n_matrix, branch_objects, log_B_minus_fv, log_B_plus_fv): G_n_matrix, the dict of
    GreensFunction.branch_objects it was built from, and ln B^-_i(r), ln B^+_i(r),
    shape (nr, N) each."""
    if branch_objects is None:
        branch_objects = solve_branches(engine, n, s2, r_grid)
    logI, logK = log_bessel_tables(branch_objects['nu'], branch_objects['kappa_i'],
                                   r_grid)                                  # (N, nr) each
    # ln B^-_i(r) = ln I_nu(kappa_i r) - ln r,  ln B^+_i(r) = ln K_nu(kappa_i r) - ln r,
    # as [radius, field component] (radius_first)
    log_B_minus_fv = radius_first(logI) - np.log(r_grid)[:, None]              # (nr, N)
    log_B_plus_fv = radius_first(logK) - np.log(r_grid)[:, None]

    # the sums over a, b of the two lines ('outer': r >= r', r the outer radius;
    # 'inner': r < r').  np.einsum sums over the letters that do not stand after
    # '->': r, s are the radii r, r'; i, j the field components; a, b the
    # basisfunctions.  optimize=True only lets numpy multiply the three factors
    # two at a time, which is faster.
    one_plus_h_plus_matrix = branch_objects['one_plus_h_plus_matrix']         # (nr, N, N)
    one_plus_h_minus_matrix = branch_objects['one_plus_h_minus_matrix']       # (nr, N, N)
    G_matrix_outer = np.einsum('ria,ba,sjb->rsij', one_plus_h_plus_matrix,    # (nr, nr, N, N)
                               branch_objects['C_inv_matrix'], one_plus_h_minus_matrix,
                               optimize=True)
    G_matrix_inner = np.einsum('ria,ab,sjb->rsij', one_plus_h_minus_matrix,
                               branch_objects['C_inv_matrix'], one_plus_h_plus_matrix,
                               optimize=True)

    # the free factors B^+_i(r) B^-_j(r') (outer) and B^-_i(r) B^+_j(r') (inner),
    # formed from their logarithms.  On its own triangle each product is at most
    # 1/(2 nu r r') times the ratio I_nu(kappa_j r_<)/I_nu(kappa_i r_<) (outer) or
    # its inverse (inner), which the engine's GUARD BESSEL-RATIO keeps below
    # exp(BESSEL_LOG_RATIO_MAX) for every pair that U_int couples
    # (engine.same_block_matrix).  A pair that U_int does not couple has
    # [G_n]_ij = 0 (its entry of G_matrix_outer, G_matrix_inner is round-off):
    # its factor is set to 0 (ln = -inf).  On the other triangle a product may
    # overflow to inf; np.where drops it.
    log_fv_weight_matrix_outer = np.where(engine.same_block_matrix,
                                          log_B_plus_fv[:, None, :, None]
                                          + log_B_minus_fv[None, :, None, :], -np.inf)
    log_fv_weight_matrix_inner = np.where(engine.same_block_matrix,
                                          log_B_minus_fv[:, None, :, None]
                                          + log_B_plus_fv[None, :, None, :], -np.inf)
    outer_mask = (r_grid[:, None] >= r_grid[None, :])   # r >= r'
    with np.errstate(over='ignore'):                    # no warning for that inf
        G_n_matrix = np.where(outer_mask[:, :, None, None],
                              np.exp(log_fv_weight_matrix_outer) * G_matrix_outer,
                              np.exp(log_fv_weight_matrix_inner) * G_matrix_inner)
    return G_n_matrix, branch_objects, log_B_minus_fv, log_B_plus_fv


def coincident_symmetry_dev(G_n_matrix):
    """The continuity check of G_n at r' = r.  There the two lines of build_G_n
    must agree, phi^+ (C^-1)^T (phi^-)^T = phi^- C^-1 (phi^+)^T, and the second
    is the transpose of the first, so continuity is the symmetry
    [G_n(r, r)]_ij = [G_n(r, r)]_ji.  It holds when C is the Wronskian of the two
    branches G_matrix_outer and G_matrix_inner are built from (value and slope of h^- at
    r_max); an overall factor of C leaves it unchanged (that factor is fixed by the jump
    -1/r'^3 of d[G_n(r, r')]_ii/dr at r = r', the Green's equation), and at
    N = 1 the check reads 0.  Returns the largest |[G_n(r, r)]_ij - [G_n(r, r)]_ji|
    on the grid, at each radius relative to the largest entry of G_n(r, r) there."""
    G_n_matrix_coinc = np.einsum('rrij->rij', G_n_matrix)                    # (nr, N, N): r' = r
    # 'rij->rji' transposes the N x N matrix at every radius
    asymmetry_matrix = np.abs(G_n_matrix_coinc - np.einsum('rij->rji', G_n_matrix_coinc))
    return float(np.max(np.max(asymmetry_matrix, axis=(1, 2))
                        / np.max(np.abs(G_n_matrix_coinc), axis=(1, 2))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap, need_n=True)
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    r_grid = radial_grid(engine, args.n_r)

    print(f'[GF-ADDON] radial off-coincident G_n:  n={args.n}  s2={args.s2:g}'
          f'  N={engine.N}  grid {len(r_grid)} points on '
          f'[{r_grid[0]:.4g}, {r_grid[-1]:.4g}]')
    G_n_matrix, branch_objects, log_B_minus_fv, log_B_plus_fv = build_G_n(engine, args.n, args.s2,
                                                                          r_grid)
    coincident_sym_dev = coincident_symmetry_dev(G_n_matrix)
    print(f'[CHECK] continuity at r\' = r, max over r of max_ij|G_ij(r,r) - G_ji(r,r)| / '
          f'max_ij|G_ij(r,r)| = {coincident_sym_dev:.3e} (tests C as the Wronskian '
          f'of the two branches; identically 0 at N = 1)')

    out = (f'greensfct_off_coincident_radial_v2_{args.tag}_n{args.n}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                r_grid=r_grid, G_n_matrix=G_n_matrix, C_matrix=branch_objects['C_matrix'],
                kappa_i=branch_objects['kappa_i'], n=args.n, s2=args.s2,
                coincident_sym_dev=coincident_sym_dev,
                h_minus_matrix=branch_objects['h_minus_matrix'],
                h_plus_matrix=branch_objects['h_plus_matrix'],
                log_B_minus_fv=log_B_minus_fv, log_B_plus_fv=log_B_plus_fv)


if __name__ == '__main__':
    main()
