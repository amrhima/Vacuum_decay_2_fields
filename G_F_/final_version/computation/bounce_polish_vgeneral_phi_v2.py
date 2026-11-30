"""bounce_polish_vgeneral_phi_v2.py -- library of stage 0
(bounce_vgeneral_phi_v2): the polished bounce phi_b(r), the solution of the
O(4) equation of motion in the primed field space frame of its false vacuum
that satisfies the Robin condition at the radial grid endpoint r_max,

    d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr = dV'/dphi'_i ,     i = 1..N,
    dphi^b_i/dr (0) = 0 ,
    dphi^b_i/dr (r_max) + beta_i phi^b_i(r_max) = 0 ,
    beta_i = m_i K_2(m_i r_max)/K_1(m_i r_max) ,

with m_i^2 the squared masses at the false vacuum, the origin of the primed
frame.  The Robin condition takes the place of phi_b(r -> inf) = 0
(_bvp_system).  scipy.integrate.solve_bvp finds the polished bounce with the
CT-bounce (the seed) as the first guess.  bvp_polish, step by step:
  (1) r_max = the bubble wall radius r_w of the seed plus
      K = POLISH_DECAY_LENGTHS_PAST_WALL decay lengths 1/m_min of the
      lightest field component the bounce acts on (fv_mass_min), and at
      least the end of the seed grid;
  (2) the first guess: the CT-bounce, extended to r_max with phi_b = 0;
  (3) the solve;
  (4) the polished bounce on the final radial grid of the solve, the grid R
      of every later stage, and its action S_E.
Stage 0 keeps this bounce (polish_profile) and solves the same problem once
more from it, at the tighter tolerances POLISH_TOL_REF and on the grid R: the
reference profile phi_b_ref of the bounce sensitivity indicator eps_bounce
(reference_profile).  The module opens no file.
"""
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_bvp, simpson
from scipy.special import kve

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from pipeline_helpers_vgeneral_phi_v2 import (coupled_pairs_matrix, interaction_hessian_matrix,
                                              m2_and_mu, wall_radius)


# --------------------------------------------------------------------------- #
#  Accuracy constants                                                          #
# --------------------------------------------------------------------------- #
# POLISH_TOL and POLISH_MAX_NODES can be set for a run by the environment
# variables VGENERAL_PHI_POLISH_TOL and VGENERAL_PHI_POLISH_MAX_NODES.
POLISH_TOL = float(os.environ.get('VGENERAL_PHI_POLISH_TOL', '1e-10'))
#   tol, the tolerance of the solve: solve_bvp brings the residual of the
#   first-order system dy/dr = f + S y / r (_bvp_system) below tol (1 + |dy/dr|)
#   on every interval of its radial grid: a tolerance relative to the size of
#   the equation where |dy/dr| is of order one or larger.  GUARD BOUNCE-UNITS
#   refuses a model written in units in which |dy/dr| is small everywhere.
POLISH_TOL_REF = (POLISH_TOL / 10, POLISH_TOL / 3)
#   the tolerances of the reference solve phi_b_ref, tightest first.  Both are
#   tighter than POLISH_TOL: a solve at POLISH_TOL started from the kept bounce
#   on its grid R, which already meets POLISH_TOL, would return it unchanged.
POLISH_DECAY_LENGTHS_PAST_WALL = 10.0
#   K: the radial grid ends K decay lengths 1/m_min past the bubble wall,
#   r_max = r_w + K/m_min (m_min: fv_mass_min; or the end of the seed grid, if
#   that is farther), where the bounce has fallen to about e^{-K} of its size
#   in the wall.  Beyond r_max the bounce enters lnD_ren at first order only
#   through the tadpole, whose radial tail addback_tadpole adds in closed
#   form.  Every other contribution from beyond r_max (to S_E, the fish, the
#   traced Green's functions of the partial waves, the dangerous mode
#   eigenvalues) is of second order in the bounce there, or comes from
#   G - G^v, which falls like e^{-2 m_i r} past the wall: at most about
#   e^{-2K} = 2e-9 of the contribution of the wall.  It is dropped.
POLISH_MAX_NODES = int(os.environ.get('VGENERAL_PHI_POLISH_MAX_NODES',
                                      '200000'))
#   the largest number of grid nodes of the solve.  When the solve of the bounce
#   reaches it, stage 0 stops with [ABORT BOUNCE-SOLVE], whose message names the
#   possible causes and what to do (a reference solve that reaches it is not
#   used).


# --------------------------------------------------------------------------- #
#  The boundary-value problem                                                  #
# --------------------------------------------------------------------------- #
def _bvp_system(pot_prime, r_max):
    """The bounce equation in the first-order form of solve_bvp, with its two
    boundary conditions; returns (fun, fun_jac, bc, bc_jac, S):
        dy/dr = f(y) + S y / r ,    y = [phi_b, dphi_b/dr] ,
        f     = [dphi_b/dr, grad' V'(phi_b)] ,
        S     = diag(0, ..., 0, -3, ..., -3)   (N zeros, then N times -3) ,
        dphi_b/dr (0) = 0 ,    dphi^b_i/dr (r_max) + beta_i phi^b_i(r_max) = 0 .
    solve_bvp treats the term S y / r itself: at r = 0 it imposes S y = 0,
    i.e. dphi_b/dr = 0, and uses the limit of the equation there,
    4 d^2phi^b_i/dr^2 = dV'/dphi'_i.
    The Robin condition: about the false vacuum, where H' = diag(m_i^2), the
    bounce equation is linear and decoupled,
        d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr = m_i^2 phi^b_i ,
    and its decaying solution b_i K_1(m_i r)/r has, for every amplitude b_i,
    dphi^b_i/dr = -beta_i phi^b_i at r_max.  The condition thus fixes the
    shape of the tail, leaves b_i to the solve, and holds past the wall up to
    terms quadratic in the bounce.
    solve_bvp holds y on all grid nodes as one array (2N, n_nodes), one
    column per node, while the potential takes one point per row: hence the
    transposes .T below."""
    N = pot_prime.N
    S_matrix = np.zeros((2 * N, 2 * N))
    S_matrix[N:, N:] = -3.0 * np.eye(N)
    m_i = np.sqrt(pot_prime.m2)
    # K_2/K_1 from kve(nu, z) = e^z K_nu(z), which does not underflow at large
    # m_i r_max
    beta_i = m_i * kve(2, m_i * r_max) / kve(1, m_i * r_max)

    def fun(r, y):
        """f = [dphi_b/dr, grad' V'(phi_b)] on every grid node."""
        phi, dphi = y[:N], y[N:]
        return np.vstack([dphi, pot_prime.dV(phi.T).T])

    def fun_jac(r, y):
        """df/dy on every grid node, shape (2N, 2N, n_nodes): the identity in
        the block d(dphi_b/dr)/d(dphi_b/dr) and the analytic Hessian H'(phi_b)
        in the block d(grad' V')/d(phi_b)."""
        n_nodes = y.shape[1]
        H_matrix = pot_prime.H_matrix(y[:N].T)                 # (n_nodes, N, N)
        J_matrix = np.zeros((2 * N, 2 * N, n_nodes))
        for i in range(N):
            J_matrix[i, N + i, :] = 1.0
        J_matrix[N:, :N, :] = np.moveaxis(H_matrix, 0, -1)     # the node axis moved last
        return J_matrix

    def bc(ya, yb):
        """Residuals of the two boundary conditions, ya = y(0), yb = y(r_max):
        dphi(0) = 0 and the Robin condition dphi + beta_i phi = 0."""
        return np.concatenate([ya[N:], yb[N:] + beta_i * yb[:N]])

    def bc_jac(ya, yb):
        dya_matrix = np.zeros((2 * N, 2 * N))
        dyb_matrix = np.zeros((2 * N, 2 * N))
        dya_matrix[:N, N:] = np.eye(N)            # d(dphi(0))/d(ya)
        dyb_matrix[N:, :N] = np.diag(beta_i)      # d(dphi + beta_i phi)(r_max)/d(yb):
        dyb_matrix[N:, N:] = np.eye(N)            #   its phi part and its dphi part
        return dya_matrix, dyb_matrix

    return fun, fun_jac, bc, bc_jac, S_matrix


# --------------------------------------------------------------------------- #
#  The radial grid endpoint, the action S_E, and the solve                     #
# --------------------------------------------------------------------------- #
def fv_mass_min(pot_prime, phi_seed):
    """m_min, the smallest mass m_i at the false vacuum among the field
    components i the bounce acts on: those whose row of the interaction
    Hessian U_int = H'(phi_seed) - diag(m_i^2) is nonzero (above round-off)
    somewhere on the seed (coupled_pairs_matrix; every component the bounce moves is
    one of them).  Past the wall the bounce falls like e^{-m_i r} and G - G^v
    like e^{-2 m_i r} in such a component, so at r_max = r_w + K/m_min both
    have fallen to e^{-K} and e^{-2K} of their size in the wall, or below.  A
    component with a zero row (a field of a decoupled potential that the
    bounce leaves at zero) has G = G^v and does not count; one that the bounce
    leaves at zero but whose mass it changes in the wall ([U_int]_ii != 0)
    counts.  So m_min^2 can be larger than m_min2 of load_background, the
    smallest of all m_i^2.  The m_i^2 come from m2_and_mu (GUARD
    FV-MASS-POSITIVE: all m_i^2 > 0)."""
    m2, _ = m2_and_mu(pot_prime)
    # acted_on[i]: row i of U_int is nonzero somewhere on the seed
    acted_on = coupled_pairs_matrix(interaction_hessian_matrix(pot_prime, phi_seed)).any(axis=1)
    return float(np.sqrt(np.min(m2[acted_on])))


def action_O4(R, phi_b, pot_prime, dphi_b):
    """The tree-level action of the bounce on its grid R, by Simpson's rule,
        S_E = 2 pi^2 Int_0^{r_max} dr r^3 [ |dphi_b/dr|^2 / 2 + V'(phi_b) ] ,
    with V' = V - V(phi_fv): the same number as in the original frame (L is
    orthogonal).  dphi_b = dphi_b/dr is the second half of the solved y.  The
    part beyond r_max, of second order in the bounce, is left out."""
    integrand = R ** 3 * (0.5 * np.sum(dphi_b ** 2, axis=1) + pot_prime.V(phi_b))
    return float(2.0 * np.pi ** 2 * simpson(integrand, x=R))


def bvp_polish(R_seed, phi_seed, pot_prime, tol=POLISH_TOL, eval_R=None):
    """The polished bounce: solve_bvp of the bounce equation (_bvp_system) with
    the CT-bounce (R_seed, phi_seed) as the first guess, all in the primed
    frame.  A solve that does not converge is returned with success = False.
    It aborts if the seed grid does not start at r = 0 exactly (GUARD
    BOUNCE-POLISH), if an m_i^2 is not positive (GUARD FV-MASS-POSITIVE, in
    fv_mass_min), or if the model is written in units in which tol is no
    longer a relative tolerance (GUARD BOUNCE-UNITS).

    Arguments
      R_seed, phi_seed     the CT-bounce (the seed), primed frame
      pot_prime            the PrimedPotential: V', grad' V', H'
      tol                  the tolerance of the solve
      eval_R               for the reference solve: the grid R of the kept
                           bounce, which is then also the seed; the solve
                           keeps its endpoint r_max = eval_R[-1] and returns
                           the profile on eval_R, not on its own grid
    Returned keys
      R, phi_b, S_E              the polished bounce on its grid, its action
      success, status, message   solve_bvp's verdict
      niter, nodes, rms_max      the number of refinement passes of the grid,
                                 of grid nodes, the largest relative residual
                                 on a grid interval
      tol, m_min, r_w            the tolerance; m_min and the bubble wall
                                 radius r_w of the seed, computed before the
                                 solve
      r_max                      the radial grid endpoint, R[-1]
      solve_seconds              the time of the solve, seconds
    """
    R_seed = np.asarray(R_seed, float)
    phi_seed = np.asarray(phi_seed, float)
    N = pot_prime.N

    # GUARD BOUNCE-POLISH (aborts): the seed grid must start at r = 0 exactly.
    # solve_bvp puts the singular point of S y / (r - a) at the first node a;
    # a > 0 would solve the equation with 3/(r - a) in place of 3/r.  The
    # CT-bounce grid starts at r = 0.
    if R_seed[0] != 0.0:
        raise RuntimeError(
            f'[ABORT BOUNCE-POLISH] the seed grid starts at '
            f'r = {R_seed[0]:g}, not exactly 0.  scipy.integrate.solve_bvp places '
            f'its singular point at x[0], so the polish would silently solve '
            f'the O(4) equation about r = {R_seed[0]:g} instead of the origin.')

    # ---- (1) the radial grid endpoint r_max, where the Robin condition is
    #      imposed: K decay lengths 1/m_min past the bubble wall radius r_w of
    #      the seed, and at least the end of the seed grid; the reference
    #      solve (eval_R given) keeps the endpoint of the kept grid ---------
    m_min = fv_mass_min(pot_prime, phi_seed)
    r_w = wall_radius(R_seed, phi_seed)
    if eval_R is None:
        r_max = float(max(R_seed[-1], r_w + POLISH_DECAY_LENGTHS_PAST_WALL / m_min))
    else:
        r_max = float(eval_R[-1])

    # ---- (2) the first guess: the seed on its grid, extended to r_max with
    #      phi_b = 0, the false vacuum (the bounce is exponentially small
    #      there) ------------------------------------------------------------
    r_guess = R_seed
    phi_guess = phi_seed
    if r_max > R_seed[-1]:
        # n_pad radii r_pad beyond the seed grid, 4 per decay length 1/m_min
        # and at least 2; a radius that rounds onto R_seed[-1] is dropped,
        # because solve_bvp needs strictly increasing radii
        n_pad = max(2, int(np.ceil(4.0 * m_min * (r_max - R_seed[-1]))))
        r_pad = np.linspace(R_seed[-1], r_max, n_pad + 1)[1:]
        r_pad = r_pad[r_pad > R_seed[-1]]
        r_guess = np.concatenate([R_seed, r_pad])
        phi_guess = np.vstack([phi_seed, np.zeros((r_pad.size, N))])
    # the first guess of y = [phi_b, dphi_b/dr], the slope by finite differences
    guess_state = np.vstack([phi_guess.T, np.gradient(phi_guess, r_guess, axis=0).T])

    # ---- (3) the solve ------------------------------------------------------
    fun, fun_jac, bc, bc_jac, S_matrix = _bvp_system(pot_prime, r_max)

    # GUARD BOUNCE-UNITS (aborts): on the first guess the largest slope
    # |dphi_b/dr| or the largest force |grad' V'| (which sets the size of
    # d^2phi_b/dr^2) is below sqrt(tol).  In a model written in such units
    # (masses and fields far below 1) tol (1 + |dy/dr|) is an absolute
    # tolerance, loose against the size of the equation, and solve_bvp would
    # report an inaccurate bounce as converged.
    f_guess = np.abs(fun(r_guess, guess_state))
    largest_slope, largest_force = f_guess[:N].max(), f_guess[N:].max()
    if min(largest_slope, largest_force) < np.sqrt(tol):
        raise RuntimeError(
            f'[ABORT BOUNCE-UNITS] on the seed the largest slope |dphi_b/dr| '
            f"is {largest_slope:.2e} and the largest force |grad' V'| is "
            f'{largest_force:.2e}; the smaller one is below sqrt(tol) = '
            f'{np.sqrt(tol):.1e}.  solve_bvp measures its residual against '
            f'tol (1 + |dy/dr|), y = [phi_b, dphi_b/dr]: in these units tol = '
            f'{tol:g} is an absolute tolerance, loose against the size of the '
            f'equation, and the solve would barely refine the radial grid of '
            f'the seed, stop its Newton iteration early and report the '
            f'inaccurate profile as converged.  Enter the model in units of a '
            f'mass Lambda that makes its masses of order one (lnD_ren in the '
            f'original units is the computed value minus 8 ln Lambda).')

    # solve_bvp corrects the whole profile at once (Newton steps on the
    # collocation equations, with the exact Jacobians) and refines its radial
    # grid (adds nodes where the residual is large), until the residuals of
    # the equation and of the boundary conditions are below tol
    t0 = time.perf_counter()
    sol = solve_bvp(fun, bc, r_guess, guess_state, S=S_matrix, fun_jac=fun_jac, bc_jac=bc_jac,
                    tol=tol, max_nodes=POLISH_MAX_NODES)
    solve_seconds = time.perf_counter() - t0

    # ---- (4) the polished bounce on the final grid sol.x of the solve, the
    #      radial grid R of every later stage (the reference solve: on eval_R),
    #      and its action S_E; sol.sol(r) is the solution y at any radius r --
    R = np.asarray(sol.x if eval_R is None else eval_R, float)
    y = sol.sol(R)
    phi_b, dphi_b = y[:N].T, y[N:].T
    return dict(
        R=R,
        phi_b=phi_b,
        S_E=action_O4(R, phi_b, pot_prime, dphi_b),
        success=bool(sol.success),
        status=int(sol.status),
        message=str(sol.message),
        niter=int(sol.niter),
        nodes=int(sol.x.size),
        rms_max=float(np.max(sol.rms_residuals)),
        tol=float(tol),
        m_min=m_min, r_w=r_w,
        r_max=r_max,
        solve_seconds=solve_seconds,
    )
