#!/usr/bin/env python3
"""greensfct_fv_coincident_v2.py -- free coincident Green's function, wave by wave.

The zeroth Dyson term at one s2, add-on (run by hand): the free coincident Green's
function of every partial wave n = 0..n_max and their sum, the first subtractionwave,

    [G^v_n(r, r, s2)]_ij        = delta_ij K_nu(kappa_i r) I_nu(kappa_i r)/r^2,
    [G^(0)(x, x, s2, n_max)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^v_n(r, r, s2)]_ij,
    kappa_i = sqrt(m_i^2 + s2),  nu = n + 1.

No h-ODE is solved: G^v_n(r, r) is the diagonal of the product B^+_i(r) B^-_j(r) of the
free modefunctions in every coincident wave.  The sum diverges with n_max: at large n the
weighted wave is (n+1)/(4 pi^2 r^2) - kappa_i^2/(8 pi^2 (n+1)) + O((n+1)^-3) on the
diagonal.  G_fv_matrix_sum_half, the sum up to n_half = n_max/2, shows the divergence beside
G_fv_matrix_sum.  What dimensional regularization and the MSbar scheme leave of this term is
computed by greensfct_fv_coincident_renorm_v2.py.

    python3 greensfct_fv_coincident_v2.py --s2 <s2> [--n-max <n_max>]

READS   bounce_data_<tag>.npz (m_i^2, the radial grid); n_max from band_cutoffs_<tag>.npz
        unless --n-max is given.
WRITES  greensfct_fv_coincident_v2_<tag>_s2<v>.npz: r_grid (nr,), G_n_fv_coinc_diag
        (n_max+1, nr, N) [the diagonals of the waves G^v_n(r, r), without the weight],
        G_fv_matrix_sum = G^(0) and G_fv_matrix_sum_half (nr, N, N), kappa_i (N,),
        n_max, n_half, s2.
"""
import argparse

import numpy as np

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine,
                                  radial_grid, resolve_bounce,
                                  check_cli, save_greensfct_npz,
                                  read_n_max)
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag
from fv_analytic_toolbox_vgeneral_phi_v2 import IK_prod_fv


def fv_coincident_wave_matrix(nu, kappa_i, r_grid):
    """[G^v_n(r, r, s2)]_ij = delta_ij I_nu(kappa_i r) K_nu(kappa_i r)/r^2, shape (nr, N, N),
    without the weight (n+1)^2/(2 pi^2).  I_nu K_nu is bounded and is taken directly
    (IK_prod_fv), not from logarithms."""
    IK_over_r2_fv = IK_prod_fv(nu, np.outer(r_grid, kappa_i)) / r_grid[:, None]**2   # (nr, N)
    return IK_over_r2_fv[:, :, None] * np.eye(len(kappa_i))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap)
    ap.add_argument('--n-max', type=int, default=None,
                    help='wave cutoff n_max of the sum (default: the n_max '
                         'of the run, from band_cutoffs_<tag>.npz)')
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    # the engine gives the radial grid r_start .. r_max of the add-on and kappa_i;
    # no h-ODE is solved
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    n_max = (args.n_max if args.n_max is not None
             else read_n_max(args.data_dir, args.tag, bounce_npz))
    r_grid = radial_grid(engine, args.n_r)
    nr, N = len(r_grid), engine.N
    kappa_i = engine.kappa(args.s2)       # kappa_i = sqrt(m_i^2 + s2)

    print(f'[GF-ADDON] free coincident Green\'s function, wave by wave:  s2={args.s2:g}  '
          f'n_max={n_max}  N={N}')
    print('[NOTE] the sum over n diverges like n_max^2; G_fv_matrix_sum_half, the sum up to '
          'n_half = n_max/2, shows it.')

    # every wave n = 0..n_max: its diagonal is stored, the weighted sum runs into
    # G_fv_matrix_sum, and G_fv_matrix_sum_half keeps the sum up to n_half
    G_n_fv_coinc_diag = np.empty((n_max + 1, nr, N))
    G_fv_matrix_sum = np.zeros((nr, N, N))
    n_half = n_max // 2
    for n in range(n_max + 1):
        G_n_fv_matrix_coinc = fv_coincident_wave_matrix(n + 1.0, kappa_i, r_grid)
        G_n_fv_coinc_diag[n] = np.diagonal(G_n_fv_matrix_coinc, axis1=1, axis2=2)
        G_fv_matrix_sum += (n + 1)**2 / (2.0 * np.pi**2) * G_n_fv_matrix_coinc
        if n == n_half:
            G_fv_matrix_sum_half = G_fv_matrix_sum.copy()

    out = (f'greensfct_fv_coincident_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                r_grid=r_grid, G_n_fv_coinc_diag=G_n_fv_coinc_diag,
                G_fv_matrix_sum=G_fv_matrix_sum, G_fv_matrix_sum_half=G_fv_matrix_sum_half,
                kappa_i=kappa_i, n_max=n_max, n_half=n_half,
                s2=args.s2)


if __name__ == '__main__':
    main()
