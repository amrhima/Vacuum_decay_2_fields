#!/usr/bin/env python3
"""addback_tadpole_vgeneral_phi_v2.py -- stage 5: the tadpole addback A1_fin,
the MSbar finite part (renormalization scale mu = sum_i m_i) of the tadpole,
the term of Born order 1 in the interaction Hessian U_int of ln D:

    A1_fin = (1/8) sum_i m_i^2 [ln(m_i^2/mu^2) - 1] Int_0^inf dr r^3 [U_int(r)]_ii
           = sum_i M_i tau_fin_fv(m_i^2),
    M_i             = 2 pi^2 Int_0^inf dr r^3 [U_int(r)]_ii,
    tau_fin_fv(W^2) = W^2/(16 pi^2) [ln(W^2/mu^2) - 1].

M_i is the integral of [U_int]_ii over the four-dimensional Euclidean space,
tau_fin_fv(m_i^2) the MSbar finite part of the coincident free Green's
function of field component i.  The partial traces G_partial_trace_n_geq3 of
the partial waves start at Born order 3 in U_int and do not hold the tadpole;
A1_fin adds it to lnD_ren once, with the sign +.

The radial integral is split at the radial grid endpoint r_max of the bounce:
up to r_max it is computed numerically, beyond r_max analytically (the radial
tail of the tadpole; tadpole_moment).

READS   the bounce file (--bounce-npz).  load_background gives the radial
        grid R, the bounce phi_b, U_int, the squared masses m_i^2 at the
        false vacuum, mu, and gbar_ijk, the third derivatives of the primed
        potential V' at the false vacuum.
WRITES  addback_tadpole_<tag>.npz: A1_fin and the three stamps of every
        stage file (bounce_sha, potential_id, code_version).
"""
import argparse
import os
import sys
import numpy as np
from scipy.integrate import simpson
from scipy.special import kve

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp, stage_paths)


def tadpole_moment(R, U_int_matrix, phi_b, pot_prime):
    """M_i = 2 pi^2 Int_0^inf dr r^3 [U_int(r)]_ii, shape (N,), with the radial
    integral split at the radial grid endpoint r_max = R[-1] of the bounce.
    Numerical part (on_grid), r <= r_max: Simpson's rule on the radial grid R.
    Analytical part (beyond_grid), r > r_max, the radial tail of the tadpole:
    deep in the false vacuum region every bounce component decays as
    b_j K_1(m_j r)/r, that is
        phi^b_j(r) = phi^b_j(r_max) (r_max/r) K_1(m_j r)/K_1(m_j r_max),
    and of U_int only the term of first order in the bounce is kept,
    [U_int]_ii = sum_j gbar_iij phi^b_j, with gbar_ijk the third derivatives
    of the primed potential V' at the false vacuum.  This gives
        Int_{r_max}^inf dr r^3 [U_int(r)]_ii =
            sum_j gbar_iij phi^b_j(r_max) r_max^3 K_2(m_j r_max)/(m_j K_1(m_j r_max)),
    with Int_{r_max}^inf dr r^2 K_1(m r) = r_max^2 K_2(m r_max)/m."""
    N = U_int_matrix.shape[1]
    m = np.sqrt(pot_prime.m2)
    r_max = R[-1]
    on_grid = np.array([float(simpson(R**3 * U_int_matrix[:, i, i], x=R)) for i in range(N)])
    # Int_{r_max}^inf dr r^3 phi^b_j(r) of every bounce component j.  kve(nu, z)
    # is K_nu(z) e^z: the exponentials cancel in the ratio K_2/K_1, which is
    # therefore computed without underflow
    phi_b_tail_moment = (phi_b[-1] * r_max**3 * kve(2, m * r_max)
                         / (m * kve(1, m * r_max)))
    # sum_j gbar_iij (phi_b_tail_moment)_j for every i (np.einsum with the
    # index labels of this sum)
    beyond_grid = np.einsum('iij,j->i', pot_prime.gbar_ijk, phi_b_tail_moment)
    return 2.0 * np.pi**2 * (on_grid + beyond_grid)


def tau_fin_fv(W2, mu):
    """tau_fin_fv(W^2) = W^2/(16 pi^2) [ln(W^2/mu^2) - 1]: the MSbar finite part
    of the coincident free Green's function of squared mass W^2,
    Int d^4p/(2 pi)^4 1/(p^2 + W^2).  For an array W2: one value per entry."""
    return W2 / (16.0 * np.pi**2) * (np.log(W2 / mu**2) - 1.0)


def compute_A1_fin(M_i, m2, mu):
    """A1_fin = sum_i M_i tau_fin_fv(m_i^2); the operator @ is this sum over
    the N field components."""
    return float(M_i @ tau_fin_fv(m2, mu))


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 5: the tadpole addback A1_fin = '
                    'sum_i M_i tau_fin_fv(m_i^2), the MSbar finite part of '
                    'the term of Born order 1 in U_int of ln D')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    background = load_background(args.bounce_npz)
    M_i = tadpole_moment(background['R'], background['U_int_matrix'],
                         background['phi_b'], background['pot_prime'])
    A1_fin = compute_A1_fin(M_i, background['m2'], background['mu'])

    stage_file = stage_paths(args.data_dir, args.tag)['addback_tadpole']
    atomic_savez(stage_file,
                 A1_fin=A1_fin,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[ADDBACK] SUMMARY: the tadpole addback A1_fin = sum_i M_i "
          f"tau_fin_fv(m_i^2) = {A1_fin:+.6f}   "
          f"(mu = sum_i m_i = {background['mu']:.6f}, "
          f"{len(background['m2'])} field components)")
    print(f"[OK] wrote {stage_file}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
