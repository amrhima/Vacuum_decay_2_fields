#!/usr/bin/env python3
"""greensfct_coincident_unrenorm_v2.py -- unrenormalized coincident Green's function.

[G(x, x, s2)]_ij at one s2, add-on (run by hand), with the sum over the partial
waves cut at n_max (every wave from coincident_wave of the toolbox):

    [G(x, x, s2)]_ij   = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G_n(r, r, s2)]_ij,
    [G_n(r, r, s2)]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2 [G_matrix(r)]_ij,
    [G_matrix]_ij     = sum_ab [delta_ia + h^+_{ia}] [C^-1]_ba [delta_jb + h^-_{jb}],
    kappa_i = sqrt(m_i^2 + s2),  nu = n + 1.

The sum diverges with n_max, the angular momentum cutoff that regularizes it: at
large n the weighted wave is
    (n+1)/(4 pi^2 r^2) delta_ij - (kappa_i^2 delta_ij + [U_int(r)]_ij)/(8 pi^2 (n+1))
        + O((n+1)^-3),
the terms with delta_ij from the free wave (zeroth Dyson term), the term with
[U_int]_ij from the tadpole wave (first Dyson term).  G_unren_matrix_half, the same sum up
to n_half = n_max/2, shows the divergence beside G_unren_matrix;
greensfct_coincident_renorm_v2.py removes it.

    python3 greensfct_coincident_unrenorm_v2.py --s2 <s2> [--n-max <n_max>]

READS   bounce_data_<tag>.npz (R, U_int, m_i^2); n_max from band_cutoffs_<tag>.npz
        unless --n-max is given.
WRITES  greensfct_coincident_unrenorm_v2_<tag>_s2<v>.npz: r_grid (nr,), G_unren_matrix and
        G_unren_matrix_half (nr, N, N), n_max, n_half, s2.
"""
import argparse

import numpy as np

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine, radial_grid,
                                  resolve_bounce, save_greensfct_npz,
                                  check_cli, solve_waves, coincident_wave,
                                  read_n_max)
# the toolbox import above is what puts computation/ on sys.path
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap)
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

    print(f'[GF-ADDON] unrenormalized coincident G(x, x, s2):  s2={args.s2:g}  '
          f'n_max={n_max}  N={N}')
    print('[NOTE] the sum diverges with n_max; G_unren_matrix_half, the sum up to '
          'n_half = n_max/2, shows it.')

    # the sum over the partial waves n = 0..n_max, all solved together (solve_waves: entry n
    # is the wave n); G_unren_matrix_half: the sum up to n_half
    G_unren_matrix = np.zeros((nr, N, N))
    n_half = n_max // 2
    for n, branch_objects in enumerate(solve_waves(engine, range(n_max + 1), args.s2, r_grid)):
        deg_weight = (n + 1)**2 / (2.0 * np.pi**2)
        G_n_matrix_coinc, _ = coincident_wave(engine, branch_objects, r_grid)
        G_unren_matrix += deg_weight * G_n_matrix_coinc
        if n == n_half:
            G_unren_matrix_half = G_unren_matrix.copy()

    out = (f'greensfct_coincident_unrenorm_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                r_grid=r_grid, G_unren_matrix=G_unren_matrix,
                G_unren_matrix_half=G_unren_matrix_half,
                n_max=n_max, n_half=n_half, s2=args.s2)


if __name__ == '__main__':
    main()
