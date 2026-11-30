#!/usr/bin/env python3
"""greensfct_fv_coincident_renorm_v2.py -- first finite addback term, MSbar.

[G^(0)_{dim-reg,MSbar}(x, x, s2)]_ij at one s2, add-on (run by hand): the
MSbar value of the zeroth Dyson term, the free coincident Green's function,

    [G0_fv_ren_addback_matrix]_ij = delta_ij tau_fin_fv(kappa_i^2),
    tau_fin_fv(W^2)        = W^2/(16 pi^2) [ln(W^2/mu^2) - 1],
    kappa_i^2              = m_i^2 + s2:

what dimensional regularization and the MSbar scheme leave of the loop
Int d^4p/(2 pi)^4 1/(p^2 + kappa_i^2), at the renormalization scale
mu = sum_i m_i (or --mu).  It is diagonal and does not depend on r.
greensfct_coincident_renorm_v2.py adds it to G_ren through
fv_coincident_renorm_matrix, after its sum over the partial waves has left
out the free wave of every partial wave.  It does not enter lnD_ren: the
determinant is the ratio det M / det M^v, in which the free term cancels.

    python3 greensfct_fv_coincident_renorm_v2.py --s2 <s2> [--mu <mu>]

READS   bounce_data_<tag>.npz (m_i^2, mu); tau_fin_fv of the tadpole addback
        (addback_tadpole_vgeneral_phi_v2).
WRITES  greensfct_fv_coincident_renorm_v2_<tag>_s2<v>.npz: G0_fv_ren_addback_matrix
        (N, N), kappa_i (N,), s2, mu.
"""
import argparse

import numpy as np

from greensfct_toolbox_v2 import (add_greensfct_cli, resolve_bounce,
                                  check_cli, save_greensfct_npz)
from pipeline_helpers_vgeneral_phi_v2 import load_background, s2_filetag
from addback_tadpole_vgeneral_phi_v2 import tau_fin_fv


def fv_coincident_renorm_matrix(kappa_i, mu):
    """G0_fv_ren_addback_matrix = delta_ij tau_fin_fv(kappa_i^2), shape (N, N)."""
    return np.diag(tau_fin_fv(kappa_i**2, mu))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_greensfct_cli(ap, need_r_grid=False)      # the matrix is r-independent
    ap.add_argument('--mu', type=float, default=None,
                    help='renormalization scale mu (default mu = sum_i m_i)')
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    # no engine: the object is a closed form of (m_i^2, s2, mu) alone
    background = load_background(bounce_npz)
    check_cli(args, background)
    mu = float(args.mu) if args.mu is not None else float(background['mu'])
    kappa_i = np.sqrt(background['m2'] + args.s2)

    G0_fv_ren_addback_matrix = fv_coincident_renorm_matrix(kappa_i, mu)
    print(f'[GF-ADDON] first finite addback term:  s2={args.s2:g}  mu={mu:g}  '
          f'tau_fin_fv(kappa_i^2) = '
          f'{np.array2string(np.diag(G0_fv_ren_addback_matrix), precision=6)}')

    out = (f'greensfct_fv_coincident_renorm_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                G0_fv_ren_addback_matrix=G0_fv_ren_addback_matrix,
                kappa_i=kappa_i, s2=args.s2, mu=mu)


if __name__ == '__main__':
    main()
