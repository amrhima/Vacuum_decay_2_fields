#!/usr/bin/env python3
"""greensfct_fv_off_coincident_v2.py -- free off-coincident Green's function in x-space.

[G^v(x, x', s2)]_ij of the false vacuum at one s2 and one angle theta
between x and x' (cos theta = e_r . e_r'), on the grid of the radii r = |x|,
r' = |x'|: the counterpart of greensfct_off_coincident_v2.py without U_int
(add-on, run by hand; no h-ODE is solved):

    python3 greensfct_fv_off_coincident_v2.py --s2 <s2> [--n-max <n_max>] (same ray)
    python3 greensfct_fv_off_coincident_v2.py --s2 <s2> [--n-max <n_max>] --theta <theta>

Every partial wave is the free radial Green's function (fv_off_coincident_wave_matrix),

    [G^v_n(r, r', s2)]_ij = delta_ij I_nu(kappa_i r_<) K_nu(kappa_i r_>)/(r r'),
    nu = n + 1,  kappa_i = sqrt(m_i^2 + s2),  r_< = min(r, r'),  r_> = max(r, r'),

and the waves are summed as in x-space,

    [G^v(x, x', s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1) U_n(cos theta)
                                         [G^v_n(r, r', s2)]_ij.

The sum is checked against its closed form (free_propagator_fv),

    [G^v(x, x', s2)]_ii = kappa_i K_1(kappa_i d)/(4 pi^2 d),
    d = |x - x'|,  d^2 = r^2 + r'^2 - 2 r r' cos theta,

on the grid pairs the truncated sum resolves (main): free_propagator_fv_dev is
the largest relative deviation there.  The sum converges in n_max as that of
greensfct_off_coincident_v2.py: slowly next to the diagonal, not at all on it
(stored as NaN).  The false vacuum has no negative mode and no zero modes.

READS   the bounce file (--bounce-npz) through load_background, of which only
        m_i^2 and the radial grid ends r_start, r_max are used; n_max from
        band_cutoffs_<tag>.npz (stage 1) unless --n-max is given.
WRITES  greensfct_fv_off_coincident_v2_<tag>_s2<v>.npz: r_grid (nr,),
        G_fv_matrix_off_coincident (nr, nr, N, N) [axes r, r', i, j; NaN on
        r = r'], theta, n_max, s2, kappa_i, free_propagator_fv_dev (NaN when no
        grid pair is resolved) and the stamps bounce_sha, potential_id, code_version.
"""
import argparse

import numpy as np
from scipy.special import kv

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine,
                                  check_cli, chebyshev_U, radial_grid,
                                  resolve_bounce, save_greensfct_npz,
                                  log_bessel_tables,
                                  read_n_max)
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag


def fv_off_coincident_wave_matrix(nu, kappa_i, r_grid):
    """[G^v_n(r, r', s2)]_ij = delta_ij I_nu(kappa_i r_<) K_nu(kappa_i r_>)/(r r') on
    r_grid x r_grid, shape (nr, nr, N, N): the free radial Green's function of
    one partial wave.  It is formed from the logarithms of the Bessel
    functions, which alone leave the float64 range at small r for large nu; the
    product, at most [I_nu K_nu](kappa_i r_<) < 1/(2 nu), never overflows."""
    nr, N = len(r_grid), len(kappa_i)
    logI, logK = log_bessel_tables(nu, kappa_i, r_grid)       # (N, nr) each
    i_r = np.arange(nr)                                       # grid index of r
    i_lt = np.minimum(i_r[:, None], i_r[None, :])             # grid index of r_<
    i_gt = np.maximum(i_r[:, None], i_r[None, :])             # grid index of r_>
    r_r_prime = r_grid[:, None] * r_grid[None, :]             # r r'
    G_n_fv_matrix = np.zeros((nr, nr, N, N))
    for i in range(N):
        G_n_fv_matrix[:, :, i, i] = np.exp(logI[i][i_lt] + logK[i][i_gt]) / r_r_prime
    return G_n_fv_matrix


def free_propagator_fv(kappa, d):
    """kappa K_1(kappa d)/(4 pi^2 d): the closed form of [G^v(x, x', s2)]_ii at
    kappa = kappa_i and the distance d = |x - x'|."""
    return kappa * kv(1, kappa * d) / (4.0 * np.pi**2 * d)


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
    # the engine gives only the radial grid ends r_start, r_max and kappa_i:
    # no h-ODE is solved
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    n_max = (args.n_max if args.n_max is not None
             else read_n_max(args.data_dir, args.tag, bounce_npz))
    r_grid = radial_grid(engine, args.n_r)
    nr, N = len(r_grid), engine.N
    kappa_i = engine.kappa(args.s2)       # sqrt(m_i^2 + s2), the shifted masses
    cos_theta = float(np.cos(args.theta))
    U_n = chebyshev_U(n_max, cos_theta)                # U_0 .. U_n_max at cos theta

    print(f'[GF-ADDON] free off-coincident G^v(x,x\'):  s2={args.s2:g}  '
          f'theta={args.theta:g}  n_max={n_max}  N={N}  '
          f'(closed-form waves, no h-ODE solve)')

    # ---- the wave sum over the free waves ---------------------------------
    #   G^v(x, x') = 1/(2 pi^2) sum_n (n+1) U_n(cos theta) G^v_n(r, r')
    G_fv_matrix_off_coincident = np.zeros((nr, nr, N, N))
    for n in range(n_max + 1):
        G_fv_matrix_off_coincident += ((n + 1) * U_n[n] / (2.0 * np.pi**2)
                                       * fv_off_coincident_wave_matrix(n + 1.0, kappa_i, r_grid))

    # ---- the check: the wave sum against its closed form ------------------
    #     [G^v(x, x', s2)]_ii = kappa_i K_1(kappa_i d)/(4 pi^2 d)   (free_propagator_fv).
    # The truncated sum has two errors, both absolute:
    #   * the waves left out (n > n_max), at most
    #         (n_max+2) q^(n_max+2) / ((1-q)^2 4 pi^2 r r'),   q = r_</r_>
    #     (|U_n| <= n+1 and I_nu(kappa r_<) K_nu(kappa r_>) <= q^nu/(2 nu));
    #   * the round-off of the waves kept, 16 digits of their total size, which
    #     is G^v on the same ray (theta = 0, d = r_> - r_<), where all waves add
    #     with one sign.
    # At theta != 0 the waves cancel down to a G^v that can be exponentially
    # smaller than both, so a grid pair is compared only where both errors are
    # below 1e-10 of G^v at the angle theta, taken for the heaviest field
    # component (the smallest G^v: the pair is then resolved in every
    # component).  On the diagonal r = r' the bound is infinite (q = 1).
    r_lt = np.minimum(r_grid[:, None], r_grid[None, :])
    r_gt = np.maximum(r_grid[:, None], r_grid[None, :])
    d = np.sqrt(np.maximum(r_grid[:, None]**2 + r_grid[None, :]**2
                           - 2.0 * r_grid[:, None] * r_grid[None, :] * cos_theta, 0.0))
    kappa_max = float(np.max(kappa_i))
    with np.errstate(all='ignore'):
        q = r_lt / r_gt
        omitted_waves_bound = ((n_max + 2) * q**(n_max + 2)
                               / ((1.0 - q)**2 * 4.0 * np.pi**2 * r_lt * r_gt))
        roundoff_fv = np.finfo(float).eps * free_propagator_fv(kappa_max, r_gt - r_lt)
        resolved = (omitted_waves_bound + roundoff_fv
                    < 1e-10 * free_propagator_fv(kappa_max, d))
    if not resolved.any():
        # a low wave cutoff (a small --n-max) resolves no grid pair: the
        # partial sum is still stored, the check is reported as not made
        free_propagator_fv_dev = float('nan')
        print(f'[CHECK] wave sum vs closed form: no grid pair is resolved at '
              f'n_max = {n_max} (the waves left out and the round-off must both '
              f'be below 1e-10 of G^v); '
              f'free_propagator_fv_dev is stored as NaN, not measured.')
    else:
        free_propagator_fv_dev_i = []                 # one per field component i
        with np.errstate(all='ignore'):   # inf, nan where d = 0 or K_1 underflows: never resolved
            for i in range(N):
                G_fv_closed_form = free_propagator_fv(kappa_i[i], d)
                rel_dev_fv = (np.abs(G_fv_matrix_off_coincident[:, :, i, i] - G_fv_closed_form)
                              / np.abs(G_fv_closed_form))
                free_propagator_fv_dev_i.append(float(np.max(rel_dev_fv[resolved])))
        free_propagator_fv_dev = max(free_propagator_fv_dev_i)
        print(f'[CHECK] wave sum vs closed form kappa_i K_1(kappa_i d)/(4 pi^2 d)'
              f': max relative deviation = {free_propagator_fv_dev:.3e} on '
              f'{int(resolved.sum())}/{resolved.size} resolved grid pairs '
              f'(per field component: '
              f'{", ".join(f"{v:.2e}" for v in free_propagator_fv_dev_i)})')

    # the diagonal r = r', where the summand does not decay: stored as NaN
    G_fv_matrix_off_coincident[np.eye(nr, dtype=bool)] = np.nan

    out = (f'greensfct_fv_off_coincident_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                r_grid=r_grid, G_fv_matrix_off_coincident=G_fv_matrix_off_coincident,
                theta=args.theta, n_max=n_max, s2=args.s2, kappa_i=kappa_i,
                free_propagator_fv_dev=free_propagator_fv_dev)


if __name__ == '__main__':
    main()
