#!/usr/bin/env python3
"""hessian_eigenproblem_vgeneral_phi_v2.py -- the eigenvalues lambda'^(a)(r)
and eigenvectors e'^(a)(r) of the Hessian in the primed field space frame
along the bounce (an aside: no stage of the driver; lnD_ren and G_ren do not
use it).  At every radius r_k of the radial grid R:

    [H'(phi_b(r_k))]_ij e'^(a)_j(r_k) = lambda'^(a)(r_k) e'^(a)_i(r_k),
    a = 1..N,   [H'(phi_b(r))]_ij = m_i^2 delta_ij + [U_int(r)]_ij .

Deep in the false vacuum region H' -> diag(m_i^2): eigenvalue curve a settles
on m_a^2 and, for distinct masses, e'^(a) on the primed axis a.  The lowest
eigenvalue curve goes negative somewhere along the bounce: with every
lambda'^(a)(r) >= 0 the fluctuation operator M = -Laplacian + H'(phi_b(r))
would have no negative mode.  The rotation of every eigenvector away from its
own primed axis, for any N, is its tilt angle

    tilt_a(r) = arccos |e'^(a)_a(r)|   in [0, pi/2];

for two fields with m_1 > m_2 both tilts equal |theta'(r)|, the rotation
angle of the eigenvectors against the primed axes, as long as the two
eigenvalues do not cross.

READS   the bounce file (--bounce-npz) through load_background: R, phi_b,
        m_i^2, U_int.
WRITES  hessian_eigenproblem_<tag>.npz in --data-dir: R, H_b_matrix
        (nR, N, N), eigenvalues (nR, N), eigenvectors_matrix (nR, N, N; column a is
        e'^(a)), tilt_angles (nR, N), r_w, m2, N and the provenance stamp
        (bounce_sha, potential_id, code_version).
"""
import argparse
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.join(os.path.dirname(_HERE), 'computation')
for _p in (_COMP, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hessian_components_wall_vgeneral_phi_v2 import hessian_matrix_along_bounce
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli,
                                              atomic_savez,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp,
                                              wall_radius)


def follow_eigenvectors_from_false_vacuum(eigenvalues, eigenvectors_matrix):
    """The eigenvalue curves lambda'^(a)(r) and eigenvectors e'^(a)(r) followed
    continuously in r, from r_max inwards.  eigh sorts every radius on its own
    (ascending eigenvalues, each eigenvector with an arbitrary sign), so where
    two eigenvalue curves cross, their columns come back exchanged.  At every
    radius the columns are paired one to one with the eigenvectors of the
    next radius outwards, by the largest sum of |overlaps| (scipy's
    linear_sum_assignment), and a column that points against its partner is
    flipped.  The partners of r_max are the primed axes: curve a starts on the
    axis of m_a^2 (component 1 the heaviest), with e'^(a)_a > 0.  For equal
    masses m_i = m_j only the small tail of U_int fixes the eigenvectors of that
    pair at r_max: their tilt there need not vanish."""
    eigenvalues = np.array(eigenvalues, float, copy=True)
    eigenvectors_matrix = np.array(eigenvectors_matrix, float, copy=True)
    N = eigenvectors_matrix.shape[1]
    e_prev_matrix = np.eye(N)                       # the primed axes, as columns
    for k in range(len(eigenvectors_matrix) - 1, -1, -1):
        # overlap_matrix[a, b] = <e'^(a)(next radius outwards), e'^(b)(r_k)>, the
        # sum over the field component i of
        # e_prev_matrix[i, a] * eigenvectors_matrix[k][i, b]
        overlap_matrix = np.einsum('ia,ib->ab', e_prev_matrix, eigenvectors_matrix[k])
        # order[a] = the column at r_k that continues curve a: the pairing with
        # the largest sum of |overlap| (linear_sum_assignment finds the
        # smallest sum, hence the minus sign)
        _, order = linear_sum_assignment(-np.abs(overlap_matrix))
        # sign[a] = -1 where that column points against its partner e_prev_matrix[:, a]
        sign = np.where(overlap_matrix[np.arange(N), order] < 0.0, -1.0, 1.0)
        eigenvectors_matrix[k] = eigenvectors_matrix[k][:, order] * sign
        eigenvalues[k] = eigenvalues[k][order]
        e_prev_matrix = eigenvectors_matrix[k]
    return eigenvalues, eigenvectors_matrix


def check_eigenvalue_curves_are_separated(R, eigenvalues, rel_tol=1e-6):
    """Warn where two eigenvalue curves come closer than rel_tol times the
    spread of all eigenvalues (a scale-free test): there the eigenvectors of
    that pair, and the tilt angles built from them, are not unique."""
    if eigenvalues.shape[1] < 2:
        return                                       # one field: no pair
    # the smallest gap between two eigenvalues at every radius, from the
    # sorted eigenvalues (the curves themselves are labeled by continuity)
    gap_of_r = np.diff(np.sort(eigenvalues, axis=1), axis=1).min(axis=1)
    spread = float(eigenvalues.max() - eigenvalues.min())
    k = int(np.argmin(gap_of_r))
    if gap_of_r[k] < rel_tol * spread:
        print(f'[WARN DEGENERACY] two eigenvalue curves come within '
              f'{gap_of_r[k]:.3e} at r = {R[k]:.4f}, below {rel_tol:g} of the '
              f'spread {spread:.3e} of all eigenvalues: the eigenvectors, '
              f'and the tilt angles near that radius, are not unique there.')


def tilt_angles_to_primed_axes(eigenvectors_matrix):
    """tilt_a(r) = arccos |e'^(a)_a(r)|, shape (nR, N), in [0, pi/2]: the angle
    between e'^(a)(r) and its own primed axis a (|.|: e'^(a) and -e'^(a) are
    the same axis; the clip keeps a round-off |e'^(a)_a| > 1 out of arccos)."""
    overlap = np.abs(np.diagonal(eigenvectors_matrix, axis1=1, axis2=2))   # |e'^(a)_a|
    return np.arccos(np.clip(overlap, 0.0, 1.0))


def main():
    ap = argparse.ArgumentParser(
        description='aside: eigenvalue problem of the primed Hessian along '
                    'the bounce (eigenvalues, eigenvectors, tilt angles)')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    background = load_background(args.bounce_npz)
    R = background['R']
    phi_b = background['phi_b']
    fields = background['fields']
    N = background['N']
    m2 = background['m2']
    H_b_matrix = hessian_matrix_along_bounce(background)

    # the eigenvalue problem at every radius r_k (numpy's eigh for the real
    # symmetric H_b_matrix: orthonormal eigenvectors), then the eigenvalue curves
    # followed from r_max inwards: column a of eigenvectors_matrix[k] = e'^(a)(r_k)
    eigenvalues, eigenvectors_matrix = np.linalg.eigh(H_b_matrix)
    eigenvalues, eigenvectors_matrix = follow_eigenvectors_from_false_vacuum(
        eigenvalues, eigenvectors_matrix)
    check_eigenvalue_curves_are_separated(R, eigenvalues)

    tilt_angles = tilt_angles_to_primed_axes(eigenvectors_matrix)
    r_w = wall_radius(R, phi_b)

    out = os.path.join(args.data_dir, f'hessian_eigenproblem_{args.tag}.npz')
    atomic_savez(out, R=R, H_b_matrix=H_b_matrix,
                 eigenvalues=eigenvalues, eigenvectors_matrix=eigenvectors_matrix,
                 tilt_angles=tilt_angles,
                 r_w=r_w, m2=m2, N=N,
                 **provenance_stamp(args.bounce_npz, m2,
                                    background['params'], background['fields']))

    # ---- summary -----------------------------------------------------------
    print(f'[EIGENPROBLEM] N = {N} fields {tuple(fields)},  {len(R)} grid '
          f'points,  r in [{R[0]:.4f}, {R[-1]:.4f}],  bubble wall radius '
          f'r_w = {r_w:.4f}')
    print("[EIGENPROBLEM] eigenvalue curves lambda'^(a)(r), and the largest "
          "tilt of their eigenvectors:")
    for a in range(N):
        k_min = int(np.argmin(eigenvalues[:, a]))
        k_tilt = int(np.argmax(tilt_angles[:, a]))
        print(f'    a = {a + 1}:  {eigenvalues[0, a]:+.6f} at r = 0,  minimum '
              f'{eigenvalues[k_min, a]:+.6f} at r = {R[k_min]:.4f},  '
              f'{eigenvalues[-1, a]:+.6f} at r_max (m_a^2 = {m2[a]:+.6f});  '
              f'tilt up to {np.degrees(tilt_angles[k_tilt, a]):.3f} deg at '
              f'r = {R[k_tilt]:.4f}')
    if N > 1:
        # the largest gap; for two fields [H']_12 = (Delta_lambda/2) sin(2 theta')
        Delta_lambda = eigenvalues.max(axis=1) - eigenvalues.min(axis=1)
        k_peak = int(np.argmax(Delta_lambda))
        print(f'[EIGENPROBLEM] largest gap Delta_lambda between the largest '
              f'and the lowest eigenvalue: {Delta_lambda[k_peak]:.6f} at '
              f'r = {R[k_peak]:.4f}')
    print(f'[OK] wrote {out}')


if __name__ == '__main__':
    main()
