#!/usr/bin/env python3
"""hessian_components_wall_vgeneral_phi_v2.py -- the entries of the Hessian in
the primed field space frame along the bounce, and the radius of the steepest
slope of every bounce profile (an aside: no stage of the driver; lnD_ren and
G_ren do not use it):

    [H'(phi_b(r))]_ij = [L^T H(phi_fv + L phi_b(r)) L]_ij
                      = m_i^2 delta_ij + [U_int(r)]_ij ,
    r_w,i             = the radius of the largest |dphi^b_i/dr| .

Deep in the false vacuum region every diagonal entry relaxes onto its m_i^2
and every off-diagonal entry onto zero, H'(0) = diag(m_i^2).  The bounce
profile phi^b_i(r) is the bounce along the false vacuum eigenvector e^(i),
column i of the rotationmatrix L (component 1 the heaviest), not in general
the field i of --fields.

READS   the bounce file (--bounce-npz) through load_background: R, phi_b,
        m_i^2, U_int.
WRITES  hessian_components_wall_<tag>.npz in --data-dir: R,
        H_b_matrix (nR, N, N), r_w_per_field = r_w,i (NaN for a profile the bounce
        does not move), wall_slope = |dphi^b_i/dr| at r_w,i, r_w (the bubble
        wall radius: the steepest slope of the whole bounce), m2, N and the
        provenance stamp (bounce_sha, potential_id, code_version).
"""
import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.join(os.path.dirname(_HERE), 'computation')
for _p in (_COMP, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_helpers_vgeneral_phi_v2 import (ROUNDOFF_REL,
                                              add_standard_cli,
                                              atomic_savez,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp,
                                              require_finite,
                                              wall_radius)


def hessian_matrix_along_bounce(background):
    """H_b_matrix = [H'(phi_b(r))]_ij = m_i^2 delta_ij + [U_int(r)]_ij on the radial
    grid R, shape (nR, N, N), from the m_i^2 and U_int of load_background."""
    H_b_matrix = background['U_int_matrix'] + np.diag(background['m2'])
    require_finite(H_b_matrix, '[ABORT] primed Hessian along the bounce')
    return H_b_matrix


def profile_slopes(R, phi_b):
    """dphi^b_i/dr on the radial grid R, shape (nR, N): numpy's gradient,
    second-order differences on the unequally spaced grid (first-order,
    one-sided at its two ends)."""
    dphi_b_dr = np.gradient(phi_b, R, axis=0)
    require_finite(dphi_b_dr,
                   '[ABORT] radial derivative of the bounce profile')
    return dphi_b_dr


def wall_radius_per_field(R, dphi_b_dr):
    """r_w,i = the radius of the largest |dphi^b_i/dr| of every bounce profile,
    shape (N,), and that slope, wall_slope.  A profile whose largest slope is
    at most ROUNDOFF_REL of the largest slope of all profiles is round-off:
    the bounce does not move it, and its r_w,i is NaN."""
    steepness = np.abs(dphi_b_dr)               # (nR, N)
    i_wall = np.argmax(steepness, axis=0)       # one grid index per profile
    r_w_per_field = R[i_wall]
    wall_slope = steepness[i_wall, np.arange(steepness.shape[1])]
    r_w_per_field[wall_slope <= ROUNDOFF_REL * wall_slope.max()] = np.nan
    return r_w_per_field, wall_slope


def main():
    ap = argparse.ArgumentParser(
        description='aside: the entries of the primed Hessian along the '
                    'bounce and the radius r_w,i of the steepest slope of '
                    'every bounce profile')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    background = load_background(args.bounce_npz)
    R = background['R']
    phi_b = background['phi_b']
    fields = background['fields']
    N = background['N']
    m2 = background['m2']

    H_b_matrix = hessian_matrix_along_bounce(background)
    dphi_b_dr = profile_slopes(R, phi_b)
    r_w_per_field, wall_slope = wall_radius_per_field(R, dphi_b_dr)
    r_w = wall_radius(R, phi_b)

    out = os.path.join(args.data_dir,
                       f'hessian_components_wall_{args.tag}.npz')
    atomic_savez(out,
                 R=R,
                 H_b_matrix=H_b_matrix,
                 r_w_per_field=r_w_per_field,
                 wall_slope=wall_slope,
                 r_w=r_w, m2=m2,
                 N=N,
                 **provenance_stamp(args.bounce_npz, m2,
                                    background['params'], background['fields']))

    # ---- summary -----------------------------------------------------------
    print(f'[HESSIAN-WALL] N = {N} fields {tuple(fields)},  {len(R)} grid '
          f'points,  r in [{R[0]:.4f}, {R[-1]:.4f}]')
    print('[HESSIAN-WALL] radius r_w,i of the steepest slope of every bounce '
          'profile phi^b_i (component i along e^(i), 1 the heaviest):')
    print('    component |    m_i^2    |   r_w,i    |  |dphi^b_i/dr| there')
    print('    ----------+-------------+------------+--------------------')
    for i in range(N):
        print(f"    {i + 1:>9} | {m2[i]:+11.6f} | {r_w_per_field[i]:10.4f} | "
              f"{wall_slope[i]:16.6f}")
    print(f'    bubble wall radius (steepest slope of the whole bounce): '
          f'r_w = {r_w:.4f}')
    # entries i <= j (H_b_matrix is symmetric): the false vacuum value m_i^2 delta_ij,
    # the value at r_max, and the largest departure from m_i^2 delta_ij with
    # its radius
    print('[HESSIAN-WALL] entries of H_b_matrix along the bounce:')
    print('        entry    |  FV value  |  at r_max  |   extremum   |  at r')
    print('    -------------+------------+------------+--------------+------')
    for i in range(N):
        for j in range(i, N):
            entry = H_b_matrix[:, i, j]
            fv_value = m2[i] if i == j else 0.0
            i_max_departure = int(np.argmax(np.abs(entry - fv_value)))
            label = f"H'_{i + 1}{j + 1}"
            print(f'    {label:>12} | {fv_value:+10.6f} | {entry[-1]:+10.6f} | '
                  f'{entry[i_max_departure]:+12.6f} | {R[i_max_departure]:7.4f}')
    print(f'[OK] wrote {out}')


if __name__ == '__main__':
    main()
