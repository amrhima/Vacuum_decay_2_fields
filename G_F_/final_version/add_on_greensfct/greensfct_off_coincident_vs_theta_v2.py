#!/usr/bin/env python3
"""greensfct_off_coincident_vs_theta_v2.py -- off-coincident Green's function against theta.

[G(x, x', s2)]_ij in x-space at one s2 against the angle theta between
x and x' (cos theta = e_r . e_r'), at one pair of radii r0 = |x|, r0' = |x'|
(add-on, run by hand):

    python3 greensfct_off_coincident_vs_theta_v2.py --s2 <s2>                 (r0 = r_w, r0' = r_w/2)
    python3 greensfct_off_coincident_vs_theta_v2.py --s2 <s2> --r <radius> --r-prime <radius>

    [G(x, x', s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1) U_n(cos theta)
                                       [G_n(r0, r0', s2)]_ij,

with U_n the Chebyshev polynomials of the second kind (chebyshev_U) and every
G_n from build_G_n (the waves n = 0, 1 contain the negative mode and the zero
mode contribution).  theta runs over [0, pi]: at theta = 0 both points lie on
one ray from the bubble center, at theta = pi on opposite sides of it.  r_w is
the bubble wall radius of the bounce (wall_radius), so the default pair
correlates a point on the wall with one halfway in.

Convergence.  For r0 != r0' the waves fall like (r_</r_>)^nu and the sum
converges at every theta; equal radii are refused (there the summand does not
decay).  The errors of the truncated sum are absolute: the waves left out, at
most of the order of last_wave_magnitude (the largest |term of the wave n_max|
over theta), and the round-off, 16 digits of G at theta = 0.  G itself falls
with the distance |x - x'|, like exp(-kappa_i |x - x'|) in the false vacuum:
where the curve comes down to these errors (large theta at large radii) it
shows the errors, not G.  main prints both next to the smallest diagonal entry
of the curve.

READS   the bounce file (--bounce-npz) through load_background: R, phi_b, m_i^2,
        U_int; n_max from band_cutoffs_<tag>.npz (stage 1).
WRITES  greensfct_off_coincident_vs_theta_v2_<tag>_s2<v>.npz: theta_grid (nt,),
        G_matrix_theta (nt, N, N) [the curves], G_n_matrix_at_r0_pair (n_max+1, N, N)
        [G_n(r0, r0') of every wave], G_matrix_partial_sums_theta0 (n_max+1, N, N)
        [entry K: 1/(2 pi^2) sum_{n<=K} (n+1)^2 G_n(r0, r0'), the sum at
        theta = 0 up to the wave K], r0, r0_prime, r_w, s2, n_max,
        last_wave_magnitude and the stamps bounce_sha, potential_id,
        code_version.
"""
import argparse

import numpy as np

from greensfct_toolbox_v2 import (add_greensfct_cli, background_and_engine,
                                  check_cli, chebyshev_U, read_n_max,
                                  resolve_bounce, save_greensfct_npz, solve_waves)
from greensfct_off_coincident_radial_v2 import build_G_n
from pipeline_helpers_vgeneral_phi_v2 import s2_filetag, wall_radius


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # no --n-r: G_n is needed at the two radii r0, r0' only
    add_greensfct_cli(ap, need_r_grid=False)
    ap.add_argument('--r', type=float, default=None,
                    help='first radius r0 (default: the bubble wall '
                         'radius r_w, printed)')
    ap.add_argument('--r-prime', type=float, default=None,
                    help='second radius r0\' (default: r_w / 2, printed); '
                         'must differ from --r (at equal radii the wave sum '
                         'does not converge)')
    ap.add_argument('--n-theta', type=int, default=361,
                    help='number of theta grid points on [0, pi] '
                         '(default 361)')
    args = ap.parse_args()

    bounce_npz = resolve_bounce(args)
    background, engine = background_and_engine(bounce_npz)
    check_cli(args, background)
    N = engine.N

    # ---- the wave cutoff n_max of the run ---------------------------------
    n_max = read_n_max(args.data_dir, args.tag, bounce_npz)

    # ---- the two radii, by default r_w and r_w/2 ---------------------------
    r_w = wall_radius(background['R'], background['phi_b'])
    r0 = args.r if args.r is not None else r_w
    r0_prime = args.r_prime if args.r_prime is not None else r_w / 2.0
    print(f'[GF-ADDON] G(x,x\') vs theta:  s2={args.s2:g}  n_max={n_max}  '
          f'N={N}')
    print(f'[RADII] bubble wall radius r_w = {r_w:.6f};  evaluating at '
          f'r0 = {r0:.6f}' + (' (= r_w)' if args.r is None else '')
          + f',  r0\' = {r0_prime:.6f}'
          + (' (= r_w/2)' if args.r_prime is None else ''))
    if abs(r0 - r0_prime) <= 1e-9 * max(abs(r0), abs(r0_prime)):
        raise SystemExit('[ABORT] --r equals --r-prime: at equal radii the '
                         'wave summand does not decay (the sum diverges at theta = 0, '
                         'at theta != 0 it is only Abel-summable) '
                         '-- pick two different radii.')
    for option, radius in (('--r', r0), ('--r-prime', r0_prime)):
        if not (engine.r_start <= radius <= engine.r_max):
            raise SystemExit(f'[ABORT] {option} = {radius:g} lies outside '
                             f'r_start = {engine.r_start:g} .. r_max = '
                             f'{engine.r_max:.4f}, where the branches are solved.')

    # ---- the radii at which the branches are sampled ----------------------
    # r0, r0' and the two ends of the solve: r_start, where the - branch
    # starts, and r_max, where the + branch starts and C is read.  LSODA
    # chooses its own steps, so four samples give G_n(r0, r0') to the accuracy
    # of the solve.  np.unique sorts the radii and drops a repeated one;
    # np.searchsorted finds the place of r0 and r0' in r_grid.
    r_grid = np.unique(np.asarray(
        [engine.r_start, r0, r0_prime, engine.r_max], float))
    i_r0 = int(np.searchsorted(r_grid, r0))
    i_r0_prime = int(np.searchsorted(r_grid, r0_prime))

    # ---- [G_n(r0, r0', s2)]_ij of every wave n = 0 .. n_max (build_G_n) ----
    # the waves solved together (solve_waves: entry n is the wave n)
    G_n_matrix_at_r0_pair = np.empty((n_max + 1, N, N))
    for n, branch_objects in enumerate(solve_waves(engine, range(n_max + 1), args.s2, r_grid)):
        G_n_matrix, _, _, _ = build_G_n(engine, n, args.s2, r_grid, branch_objects)
        G_n_matrix_at_r0_pair[n] = G_n_matrix[i_r0, i_r0_prime]
        print(f'  wave n={n:3d} done  max|G_n(r0,r0\')| = '
              f'{np.max(np.abs(G_n_matrix_at_r0_pair[n])):.3e}', flush=True)

    # last-wave magnitude: |U_n(cos theta)| <= n+1, so the last term
    # is bounded by (n_max+1)^2 |G_{n_max}| / (2 pi^2) at every theta (the
    # summand decays exponentially in n at separated radii)
    last_wave_magnitude = float((n_max + 1)**2 * np.max(np.abs(G_n_matrix_at_r0_pair[-1]))
                                / (2.0 * np.pi**2))

    # ---- assemble the theta curves ----------------------------------------
    theta_grid = np.linspace(0.0, np.pi, args.n_theta)
    n_plus_1 = np.arange(1, n_max + 2)                        # nu = n + 1 of every wave
    angular_weight = np.empty((len(theta_grid), n_max + 1))   # (n+1) U_n(cos theta)
    for t, th in enumerate(theta_grid):
        angular_weight[t] = n_plus_1 * chebyshev_U(n_max, float(np.cos(th)))
    # G_matrix_theta[t] = 1/(2 pi^2) sum_n angular_weight[t, n] G_n(r0, r0'): the sum
    # runs over the wave index n only
    G_matrix_theta = np.einsum('tn,nij->tij', angular_weight, G_n_matrix_at_r0_pair) / (2.0 * np.pi**2)
    # the two absolute errors of the curve: the waves left out (about the
    # last-wave magnitude) and the round-off, 16 digits of its largest
    # diagonal entry (theta = 0); it is resolved where it stays well above both
    G_theta_ii = np.abs(np.einsum('tii->ti', G_matrix_theta))       # |[G_matrix_theta]_ii|, (nt, N)
    roundoff_G_theta = np.finfo(float).eps * float(np.max(G_theta_ii))
    print(f'[INFO] last-wave magnitude over all theta: {last_wave_magnitude:.3e};  '
          f'round-off of the sum: {roundoff_G_theta:.3e};  smallest diagonal '
          f'entry of G_matrix_theta: {float(np.min(G_theta_ii)):.3e}  (the curve is '
          f'resolved where it stays well above the first two)')
    # the partial sums of the same-ray slice theta = 0, where U_n(1) = n+1 and
    # every wave enters with the weight (n+1)^2:
    #   G_matrix_partial_sums_theta0[K] = 1/(2 pi^2) sum_{n=0}^{K} (n+1)^2 G_n(r0, r0')   (numpy cumsum over n)
    G_matrix_partial_sums_theta0 = (np.cumsum((n_plus_1**2)[:, None, None] * G_n_matrix_at_r0_pair,
                                              axis=0) / (2.0 * np.pi**2))

    out = (f'greensfct_off_coincident_vs_theta_v2_{args.tag}'
           f'_s2{s2_filetag(args.s2)}.npz')
    save_greensfct_npz(f'{args.data_dir}/{out}', bounce_npz, background,
                theta_grid=theta_grid, G_matrix_theta=G_matrix_theta,
                G_n_matrix_at_r0_pair=G_n_matrix_at_r0_pair,
                G_matrix_partial_sums_theta0=G_matrix_partial_sums_theta0, r0=r0,
                r0_prime=r0_prime, r_w=r_w, s2=args.s2, n_max=n_max,
                last_wave_magnitude=last_wave_magnitude)


if __name__ == '__main__':
    main()
