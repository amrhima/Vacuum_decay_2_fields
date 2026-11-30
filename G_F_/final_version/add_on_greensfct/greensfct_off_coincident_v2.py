#!/usr/bin/env python3
"""greensfct_off_coincident_v2.py -- off-coincident Green's function in x-space.

[G(x, x', s2)]_ij at one s2 and one angle theta between x and x'
(cos theta = e_r . e_r'), on the grid of the radii r = |x|, r' = |x'|
(add-on, run by hand):

    python3 greensfct_off_coincident_v2.py --s2 <s2> [--n-max <n_max>]   (same ray)
    python3 greensfct_off_coincident_v2.py --s2 <s2> [--n-max <n_max>] --theta <theta>

    [G(x, x', s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1) U_n(cos theta)
                                       [G_n(r, r', s2)]_ij,

where (n+1) U_n(cos theta)/(2 pi^2) = sum_{l,m} Y_nlm(e_r) Y_nlm(e_r')^* is the
sum over the (n+1)^2 hyperspherical harmonics of the wave n and U_n are the
Chebyshev polynomials of the second kind (chebyshev_U).  Every G_n comes from
build_G_n; the waves n = 0, 1 contain the negative mode and the zero mode
contribution.

Convergence in n_max.  Off the diagonal the free factor
I_nu(kappa r_<) K_nu(kappa r_>) of a wave falls like (r_</r_>)^nu, so the sum
converges, but slowly for close radii: at theta = 0, where every wave adds with
the weight (n+1)^2, the waves left out are the fraction (1 + x) e^(-x) of the
diagonal entries of G, x = (n_max+1) |r - r'|/r_> (below 1e-3 only for
x > 9.2), so next to the diagonal the stored matrix is too small.  At
theta != 0 the waves left out (about the size of the last waves) and the
round-off of the sum (16 digits of G on the same ray) are absolute errors;
they matter wherever G, which falls with the distance |x - x'|, has come down
to them.  On the diagonal r = r' the summand does not decay (at theta = 0 the
sum is the divergent coincident Green's function, at theta != 0 it is only
Abel-summable): it is stored as NaN.

READS   the bounce file (--bounce-npz) through load_background; n_max from
        band_cutoffs_<tag>.npz (stage 1) unless --n-max is given.
WRITES  greensfct_off_coincident_v2_<tag>_s2<v>.npz: r_grid (nr,),
        G_matrix_off_coincident (nr, nr, N, N) [axes r, r', i, j; NaN on r = r'],
        theta, n_max, s2, last_wave_magnitude [the largest |term of the wave
        n_max| off the diagonal] and the stamps bounce_sha, potential_id,
        code_version.
"""
import argparse

import numpy as np

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine, radial_grid,
                                  resolve_bounce, save_greensfct_npz,
                                  check_cli, chebyshev_U, solve_waves,
                                  read_n_max)
from greensfct_off_coincident_radial_v2 import build_G_n
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap)
    ap.add_argument('--theta', type=float, default=0.0,
                    help='angle theta between x and x-prime, in radians '
                         '(default 0: both points on the same ray)')
    ap.add_argument('--n-max', type=int, default=None,
                    help='wave cutoff n_max of the sum (default: the n_max '
                         'of the run, from band_cutoffs_<tag>.npz)')
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    n_max = (args.n_max if args.n_max is not None
             else read_n_max(args.data_dir, args.tag, bounce_npz))
    r_grid = radial_grid(engine, args.n_r)
    nr, N = len(r_grid), engine.N
    cos_theta = float(np.cos(args.theta))
    U_n = chebyshev_U(n_max, cos_theta)                # U_0 .. U_n_max at cos theta

    print(f'[GF-ADDON] off-coincident G(x,x\'):  s2={args.s2:g}  '
          f'theta={args.theta:g}  n_max={n_max}  N={N}')
    print('[WARN] the truncated sum is not converged next to the diagonal '
          'r = r\' (at theta = 0 it misses the fraction (1 + x) e^(-x) of G, '
          'x = (n_max+1) |r - r\'|/r_>); the diagonal itself is masked with '
          'NaN.')
    if args.theta != 0.0:
        print('[WARN] theta != 0: the waves left out and the round-off of the '
              'sum are absolute errors; they matter wherever G (falling with '
              '|x - x\'|) has come down to their size, also away from the '
              'diagonal.')

    # the wave sum 1/(2 pi^2) sum_n (n+1) U_n(cos theta) G_n(r, r'), every
    # wave from build_G_n, the waves n = 0..n_max solved together (solve_waves:
    # entry n is the wave n); the last term is kept for the diagnostic below
    G_matrix_off_coincident = np.zeros((nr, nr, N, N))
    for n, branch_objects in enumerate(solve_waves(engine, range(n_max + 1), args.s2, r_grid)):
        G_n_matrix, _, _, _ = build_G_n(engine, n, args.s2, r_grid, branch_objects)
        term_matrix = (n + 1) * U_n[n] * G_n_matrix / (2.0 * np.pi**2)
        G_matrix_off_coincident += term_matrix
        last_wave_term_matrix = term_matrix
        print(f'  wave n={n:3d} done  (weight (n+1)U_n = {(n+1)*U_n[n]:+.3g})')

    # last_wave_magnitude: the largest |term of the wave n_max| off the diagonal
    # (~equal_radius: the pairs r != r')
    equal_radius = np.eye(nr, dtype=bool)                    # r = r' pairs
    last_wave_magnitude = float(np.max(np.abs(last_wave_term_matrix[~equal_radius])))

    # the diagonal r = r', where the summand does not decay: stored as NaN
    G_matrix_off_coincident[equal_radius] = np.nan

    out = (f'greensfct_off_coincident_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                r_grid=r_grid, G_matrix_off_coincident=G_matrix_off_coincident,
                theta=args.theta, n_max=n_max,
                s2=args.s2, last_wave_magnitude=last_wave_magnitude)
    print(f'[INFO] last-wave magnitude off the diagonal (|term of '
          f'wave n_max|): {last_wave_magnitude:.3e}')


if __name__ == '__main__':
    main()
