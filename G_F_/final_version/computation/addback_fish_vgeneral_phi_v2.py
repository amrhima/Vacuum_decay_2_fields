#!/usr/bin/env python3
"""addback_fish_vgeneral_phi_v2.py -- stage 6: the fish addback.  A2_fin is
the MSbar finite part (renormalization scale mu = sum_i m_i) of
Tr[(G^v U_int)^2], with G^v the free Green's function and U_int the
interaction Hessian.  In ln D = sum_k (-1)^(k+1)/k Tr[(G^v U_int)^k] the term
of Born order 2 in U_int, the fish, is -(1/2) Tr[(G^v U_int)^2].  The partial
traces G_partial_trace_n_geq3 of the partial waves start at Born order 3 in
U_int and do not hold it; lnD_ren receives its MSbar finite part once, as -A2_fin/2:

    -A2_fin/2 = 1/(256 pi^4) sum_ij Int_0^inf dq q^3 [Utilde(q)]_ij [Utilde(q)]_ji
                                    Int_0^1 dxi ln(Delta_ij(xi, q^2)/mu^2),
    Delta_ij  = xi (1 - xi) q^2 + (1 - xi) m_i^2 + xi m_j^2.

It is computed as
    [Utilde(q)]_ij    = 4 pi^2 Int_0^{r_max} dr r^3 J_1(q r)/(q r) [U_int(r)]_ij,
    Pi_fin_fv_ij(q^2) = -1/(16 pi^2) Int_0^1 dxi ln(Delta_ij(xi, q^2)/mu^2),
    A2_fin = 1/(8 pi^2) Int_0^inf dq q^3 sum_ij [Utilde(q)]_ij^2 Pi_fin_fv_ij(q^2):
Utilde is the Fourier transform of the interaction Hessian (Utilde_matrix),
Pi_fin_fv_ij the MSbar finite part of the loop integral of two free Green's
functions of masses m_i, m_j (Pi_fin_fv_q), xi the Feynman parameter.  The q
integral (A2_from_Utilde) is repeated on larger and finer momentum grids
until A2_fin no longer changes (compute_A2_fin).  U_int beyond the radial
grid endpoint r_max is left out: unlike in the tadpole, what it adds to the
fish is suppressed by a second exponentially small factor.

READS   the bounce file (--bounce-npz).  load_background gives the radial
        grid R, U_int, the squared masses m_i^2 at the false vacuum and mu.
WRITES  addback_fish_<tag>.npz: A2_fin; for every momentum grid tried (a
        ladder step; the last one is the converged grid, which stage 7 uses
        again for eps_bounce) its cutoff q_momentum_max_ladder_steps and its
        number of nodes n_q_momentum_ladder_steps; the three stamps of every
        stage file (bounce_sha, potential_id, code_version).
"""
import argparse
import os
import sys
import numpy as np
from scipy.integrate import quad_vec, trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import j1

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp, stage_paths)

# ---- the numerical settings of the q integral (compute_A2_fin) ------------ #
A2_TOL = 1e-6              # convergence tolerance of A2_fin from one momentum
                           # grid to the next (the test: settled)
# The momentum cutoff is set in units of the renormalization scale
# mu = sum_i m_i.  The three numbers only fix where it starts, how it grows
# and where the stage gives up (guard FISH-CONVERGED): convergence is tested.
Q_FLOOR_IN_MU = 7.0        # the first momentum cutoff
Q_STEP_IN_MU = 2.0         # growth of the cutoff per ladder step
Q_CEILING_IN_MU = 46.0     # no cutoff above this one
N_Q_MOMENTUM_START = 2000  # momentum nodes on [0, Q_FLOOR_IN_MU mu]: fixes the
                           # first spacing dq of the momentum grid
DQ_HALVINGS_MAX = 4        # dq is halved at most this many times.  Each
                           # halving doubles the momentum nodes and reduces
                           # the error of the trapezoid rule in q 16-fold or
                           # more: the integrand vanishes as q^3 or faster at
                           # q = 0 and has died out at the cutoff, so the
                           # error falls as dq^4 or faster
FEYNMAN_XI_RTOL = 1e-10    # relative accuracy asked of the Feynman-parameter
                           # integral of Pi_fin_fv_q, far below A2_TOL


def Utilde_matrix(q_grid, R, U_int_matrix, nodes_per_period=16):
    """The Fourier transform of the interaction Hessian at every momentum q of
    q_grid, shape (nq, N, N).  U_int depends on r only, and the integral over
    the angles, Int dOmega_3 exp(i q r cos(theta)) = 4 pi^2 J_1(q r)/(q r),
    leaves the radial integral
        [Utilde(q)]_ij = 4 pi^2 Int_0^{r_max} dr r^3 J_1(q r)/(q r) [U_int(r)]_ij.
    The kernel J_1(q r)/(q r) oscillates in r with the period 2 pi/q.  The
    radial grid R of the bounce is coarse where the bounce varies little and
    does not resolve this period at large q, so the integral is the trapezoid
    rule on a uniform radial grid with nodes_per_period nodes per period of
    the largest q; U_int is interpolated onto this grid by a cubic spline."""
    R = np.asarray(R, float)
    n_uniform = int(np.ceil(nodes_per_period * float(np.max(q_grid)) * R[-1]
                            / (2.0 * np.pi))) + 1
    R_uniform = np.linspace(R[0], R[-1], n_uniform)
    U_int_matrix_uniform = CubicSpline(R, U_int_matrix)(R_uniform)      # (n_uniform, N, N)
    # the trapezoid rule as a sum over the radial nodes k, with the weights
    # trapezoid_weight[k] = dr (dr/2 at the two ends):
    #     Int dr r^3 J_1(q r)/(q r) U_int(r) = sum_k J1_over_qr[k] weighted_U_int_matrix[k]
    trapezoid_weight = np.full(n_uniform, R_uniform[1] - R_uniform[0])
    trapezoid_weight[[0, -1]] *= 0.5
    weighted_U_int_matrix = (trapezoid_weight * R_uniform**3)[:, None, None] * U_int_matrix_uniform
    # one momentum q at a time, so that only the kernel on one radial grid is
    # held in memory: qr[k] = q r_k.  At q r = 0 (the nodes q = 0 and r = 0)
    # the kernel is 0/0 and its limit 1/2 is set; np.errstate switches off
    # numpy's warning about the 0/0.  np.tensordot forms the sum over k for
    # all N x N entries at once
    N = U_int_matrix.shape[1]
    Utilde_matrix_q = np.empty((len(q_grid), N, N))                # filled q by q
    for iq, q in enumerate(q_grid):
        qr = q * R_uniform
        with np.errstate(invalid='ignore'):
            J1_over_qr = np.where(qr > 1e-10, j1(qr) / qr, 0.5)
        Utilde_matrix_q[iq] = (2.0 * np.pi)**2 * np.tensordot(J1_over_qr, weighted_U_int_matrix,
                                                              axes=1)
    return Utilde_matrix_q


def Pi_fin_fv_q(q_grid, m2_i, m2_j, mu):
    """Pi_fin_fv_ij(q^2) at every q of q_grid: the MSbar finite part of the
    loop integral of two free Green's functions of squared masses m2_i, m2_j,
        Pi_fin_fv_ij(q^2) = -1/(16 pi^2) Int_0^1 dxi ln(Delta_ij(xi, q^2)/mu^2),
        Delta_ij          = xi (1 - xi) q^2 + (1 - xi) m_i^2 + xi m_j^2,
    xi the Feynman parameter.  Delta_ij > 0 because both squared masses are
    positive, and no mass difference is divided by: equal masses need no
    special case.  The xi integral is done numerically by scipy's quad_vec,
    for all q at once: it refines its xi nodes until its error estimate is
    below FEYNMAN_XI_RTOL times the largest of the integrals."""
    q2 = np.asarray(q_grid, float)**2
    feynman_xi_integral, _ = quad_vec(
        lambda xi: np.log((xi * (1.0 - xi) * q2 + (1.0 - xi) * m2_i + xi * m2_j) / mu**2),
        0.0, 1.0, epsrel=FEYNMAN_XI_RTOL, norm='max')
    return -feynman_xi_integral / (16.0 * np.pi**2)


def A2_from_Utilde(q_grid, Utilde_matrix_q, m2, mu):
    """A2_fin on one momentum grid q_grid, which runs from 0 to its cutoff,
    with Utilde = Utilde_matrix(q_grid, ...):
        A2_fin = Int d^4q/(2 pi)^4 sum_ij [Utilde(q)]_ij [Utilde(-q)]_ji Pi_fin_fv_ij(q^2)
               = 1/(8 pi^2) Int dq q^3 sum_ij [Utilde(q)]_ij^2 Pi_fin_fv_ij(q^2).
    The angles of d^4q give 2 pi^2 q^3 dq, and [Utilde(-q)]_ji = [Utilde(q)]_ij
    because U_int(r) is real, symmetric and depends on r only.  The sum runs
    over all N x N pairs (i, j); the q integral is the trapezoid rule."""
    N = Utilde_matrix_q.shape[-1]
    integrand_q = np.zeros(len(q_grid))
    for i in range(N):
        for j in range(N):
            Pi_fin_fv_ij = Pi_fin_fv_q(q_grid, m2[i], m2[j], mu)
            integrand_q += q_grid**3 * Utilde_matrix_q[:, i, j]**2 * Pi_fin_fv_ij
    return float(trapezoid(integrand_q, q_grid)) / (8.0 * np.pi**2)


def compute_A2_fin(R, U_int_matrix, m2, mu):
    """A2_fin with its q integral converged.  A2_fin is computed on a sequence
    of uniform momentum grids from 0 to the cutoff q_momentum_max with the
    spacing dq (a ladder; one grid is one ladder step), in two ladders:
      1. the cutoff q_momentum_max starts at Q_FLOOR_IN_MU mu and grows by
         Q_STEP_IN_MU mu per step, to Q_CEILING_IN_MU mu at most, at the fixed
         spacing dq = Q_FLOOR_IN_MU mu / (N_Q_MOMENTUM_START - 1);
      2. at the cutoff found, dq is halved per step, DQ_HALVINGS_MAX times at
         most.
    A ladder ends when A2_fin changes by less than A2_TOL from one step to the
    next (settled).  GUARD FISH-CONVERGED: a ladder that reaches its last
    step without this aborts the stage.  Returns A2_fin and ladder_record,
    one (q_momentum_max, n_q_momentum, A2) per step; the last step is the
    converged grid."""
    q_floor = Q_FLOOR_IN_MU * mu
    q_step = Q_STEP_IN_MU * mu
    q_ceiling = Q_CEILING_IN_MU * mu
    dq = q_floor / (N_Q_MOMENTUM_START - 1)

    ladder_record = []    # one (q_momentum_max, n_q_momentum, A2) per step

    def A2_ladder_step(q_momentum_max, dq):
        """One ladder step: A2_fin on the momentum grid from 0 to
        q_momentum_max with n_q_momentum nodes, the integer nearest to
        q_momentum_max/dq plus one; recorded and printed."""
        q_grid = np.linspace(0.0, q_momentum_max, int(round(q_momentum_max / dq)) + 1)
        Utilde_matrix_q = Utilde_matrix(q_grid, R, U_int_matrix)
        A2 = A2_from_Utilde(q_grid, Utilde_matrix_q, m2, mu)
        ladder_record.append((float(q_grid[-1]), int(len(q_grid)), A2))
        print(f"        [A2_fin ladder] q_momentum_max={q_grid[-1]:6.1f} "
              f"(={q_grid[-1] / mu:5.1f} mu)  n_q_momentum={len(q_grid):5d}  "
              f"A2={A2:+.10e}")
        return A2

    def settled(A2_new, A2_prev, direction):
        """The convergence test of both ladders: the change of A2_fin from one
        step to the next, relative to max(|A2_fin|, 1), is below A2_TOL.  For
        |A2_fin| < 1 this is the absolute change: lnD_ren receives -A2_fin/2,
        so there its absolute accuracy is what counts."""
        change = abs(A2_new - A2_prev) / max(abs(A2_new), 1.0)
        print(f"          -> {direction} change={change:.2e} "
              f"(relative; absolute when |A2| < 1; tol {A2_TOL:g})")
        return change < A2_TOL

    # ---- ladder 1: the momentum cutoff grows, at the first spacing dq --------
    q_momentum_max = q_floor
    A2_prev = A2_ladder_step(q_momentum_max, dq)
    cutoff_settled = False
    while q_momentum_max + q_step <= q_ceiling:
        q_momentum_max += q_step
        A2_new = A2_ladder_step(q_momentum_max, dq)
        cutoff_settled = settled(A2_new, A2_prev, 'q_momentum_max')
        A2_prev = A2_new
        if cutoff_settled:
            break
    if not cutoff_settled:
        raise RuntimeError(
            f"[ABORT FISH-CONVERGED] the q_momentum_max ladder did not settle "
            f"(A2_TOL={A2_TOL:g}) by the ceiling q_momentum_max={q_ceiling:g} "
            f"(= {Q_CEILING_IN_MU:g} mu, module constant Q_CEILING_IN_MU; last "
            f"value {A2_prev:+.6e}) -- raise the constant and rerun this stage.")

    # ---- ladder 2: the spacing dq is halved, at the cutoff of ladder 1 -------
    for _ in range(DQ_HALVINGS_MAX):
        dq *= 0.5
        A2_new = A2_ladder_step(q_momentum_max, dq)
        spacing_settled = settled(A2_new, A2_prev, 'dq')
        A2_prev = A2_new
        if spacing_settled:
            return A2_prev, ladder_record
    raise RuntimeError(
        f"[ABORT FISH-CONVERGED] the momentum-spacing ladder did not settle "
        f"(A2_TOL={A2_TOL:g}) within {DQ_HALVINGS_MAX} halvings of dq (module "
        f"constant DQ_HALVINGS_MAX; last value {A2_prev:+.6e}) -- raise the "
        f"constant and rerun this stage.")


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 6: the fish addback A2_fin, the '
                    'MSbar finite part of the term of Born order 2 in U_int '
                    'of ln D (lnD_ren receives -A2_fin/2), its q integral '
                    'converged in the momentum cutoff and the momentum '
                    'spacing')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    background = load_background(args.bounce_npz)
    A2_fin, ladder_record = compute_A2_fin(background['R'], background['U_int_matrix'],
                                           background['m2'], background['mu'])

    stage_file = stage_paths(args.data_dir, args.tag)['addback_fish']
    # the cutoff and the number of nodes of every ladder step, as two arrays
    # over the steps (stage 7 uses the last one again for eps_bounce)
    atomic_savez(stage_file,
                 A2_fin=A2_fin,
                 q_momentum_max_ladder_steps=np.array(
                     [step[0] for step in ladder_record]),
                 n_q_momentum_ladder_steps=np.array(
                     [step[1] for step in ladder_record]),
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[ADDBACK] SUMMARY: A2_fin = {A2_fin:+.6f}   "
          f"(mu = sum_i m_i = {background['mu']:.6f}, "
          f"q_momentum_max = {ladder_record[-1][0]:g} "
          f"= {ladder_record[-1][0] / background['mu']:.3g} mu, "
          f"{len(ladder_record)} ladder steps, both ladders converged)")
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
