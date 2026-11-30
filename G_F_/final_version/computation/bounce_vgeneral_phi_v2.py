#!/usr/bin/env python3
"""bounce_vgeneral_phi_v2.py -- stage 0: the vacua of the potential, and the
bounce phi_b(r) between two of them with its mode census.

The bounce solves the radial equation of motion in the primed field space
frame of its false vacuum phi_fv: phi = phi_fv + L phi',
V'(phi') = V(phi) - V(phi_fv), H(phi_fv) = L diag(m_i^2) L^T (the false
vacuum is the origin):
    d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr = dV'/dphi'_i ,   dphi^b_i/dr (0) = 0 ,
    dphi^b_i/dr (r_max) + beta_i phi^b_i(r_max) = 0 ,
    beta_i = m_i K_2(m_i r_max)/K_1(m_i r_max) ,
the Robin condition at the radial grid endpoint r_max: deep in the false
vacuum region the bounce is the decaying solution b_i K_1(m_i r)/r of the
linearized equation, known up to its amplitude b_i.

WITHOUT --pair (step 1 of the driver): the vacua (find_all_minima) are
    printed with label, height in the inverted potential -V and position,
    and stored.  TV = the true vacuum, the highest point of -V; M0, M1, ...
    the other vacua in the order of decreasing height; FV = the false
    vacuum, the lowest.  A bounce is named by its two vacua, <false>_<true>
    (FV_TV, M1_TV, FV_M0, ...).
WITH --pair <false>_<true> (step 2 of the driver): this bounce.
    1. PRIMED FRAME  PrimedPotential of the false vacuum of the pair, and
                     GUARD FALSE-VACUUM
    2. SEED          the CT-bounce: the path deformation of CosmoTransitions,
                     started on the straight line from the true to the false
                     vacuum (seed_profile).  A pair of vacua can have several
                     bounces, along different paths: stage 0 finds the one
                     this deformation reaches.
    3. SOLVE         the polished bounce: scipy's solve_bvp of the equation
                     above, started from the seed (polish_profile,
                     bounce_polish_vgeneral_phi_v2), and its guards
    4. CENSUS        the dangerous mode eigenvalues omega^2 = -s2_z of the
                     partial waves n = 0 and n = 1, det C(n, s2_z) = 0
                     (bounce_census, mode_census_vgeneral_phi_v2)
    5. REFERENCE     the same solve at a tighter tolerance, phi_b_ref, for
                     the bounce sensitivity indicator eps_bounce of
                     assemble_lnD_vgeneral_phi_v2
    6. GATE          exactly one negative eigenvalue: the computation
                     continues; otherwise the run stops with the list of the
                     dangerous mode eigenvalues found
                     (assert_one_negative_eigenvalue of
                     mode_census_vgeneral_phi_v2)

READS   --fields, --couplings (the potential), --pair, --seed-range (the box
        of the vacuum search).
WRITES  without --pair: <data-dir>/vacua_vgeneral_phi_v2.npz (fields,
        params, vacuum_labels, vacuum_positions; original field space frame,
        TV first), drawn by plot_computation/plot_vacua_vgeneral_phi_v2.
        with --pair: bounce_data_<tag>.npz, the input of every later stage,
        written before the gate, also for a bounce the gate stops (a run
        that finds the file does not solve the bounce again):
          the potential   params, fields, false_vac, true_vac, and the
                          rotationmatrix L as L_matrix
          the bounce      R, phi_b, phi_b_orig (original frame), S_E
          the census      census_*
          the reference   phi_b_ref and its tolerance bounce_ref_tol (NaN
                          when no solve converged)
          the vacua       pair_name, false_index, true_index (the places of
                          the two vacua in the vacuum list), vacuum_labels,
                          vacuum_positions
          the stamps      code_version, potential_id
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from potential_vgeneral_phi_v2 import (
    PrimedPotential,
    couplings_to_params,
    find_all_minima,
    is_decoupled,
    monomial_order,
    vacuum_degeneracy_tol,
    validate_fields,
)
from pipeline_helpers_vgeneral_phi_v2 import (
    FALSE_VAC_OFFSET_MAX,
    VGENERAL_PHI_PIPELINE_VERSION,
    add_standard_cli,
    atomic_savez,
    fv_newton_step,
    interaction_hessian_matrix,
    m2_and_mu,
    potential_id,
    stage_paths,
)
from bounce_polish_vgeneral_phi_v2 import (
    POLISH_DECAY_LENGTHS_PAST_WALL,
    POLISH_MAX_NODES,
    POLISH_TOL_REF,
    bvp_polish,
)
# step 4, the mode census on the h-ODE engine, and step 6, the gate
from greens_function_vgeneral_phi_v2 import GreensFunction
from mode_census_vgeneral_phi_v2 import (
    assert_one_negative_eigenvalue,
    dangerous_n1_mask,
    negative_mode_census,
    negative_mode_window,
    stored_census,
    zero_mode_census,
    zero_mode_levels,
)


# --------------------------------------------------------------------------- #
#  The limit of GUARD BOUNCE-EOM and the tolerance of the CT-bounce           #
# --------------------------------------------------------------------------- #
# GUARD BOUNCE-EOM: the largest residual of the bounce equation on the solved
# profile (eom_residual_rms); a converged solve lies far below it.
EOM_RESIDUAL_MAX = 0.01
# phitol, the relative tolerance of the profile of the CT-bounce (the default
# of CosmoTransitions is 1e-4; environment variable VGENERAL_PHI_SEED_PHITOL):
# the solve of step 3 converges only from a seed whose wall lies within a
# small fraction of a wall width of the true wall, and at the default a thin
# wall is misplaced by more.
SEED_PHITOL = float(os.environ.get('VGENERAL_PHI_SEED_PHITOL', '1e-8'))


# --------------------------------------------------------------------------- #
#  The vacua of the potential and the pair of vacua of the bounce             #
# --------------------------------------------------------------------------- #
# The file of the vacua in the data folder (written without --pair, read by
# plot_computation/plot_vacua_vgeneral_phi_v2).
VACUA_NPZ = 'vacua_vgeneral_phi_v2.npz'


def vacua_list(vacua, fields):
    """The list of the vacua as text, one line each: label, height in the
    inverted potential -V (original field space frame; V without its
    constant term c, as find_all_minima returns it) and position."""
    lines = [f"  {'label':<6s}{'height -V':>13s}    "
             f"position ({', '.join(fields)})"]
    for vacuum in vacua:
        position = ', '.join(f'{phi: .6f}' for phi in vacuum['point'])
        # the height -V, written 0.0 - V: a vacuum with V = 0 is then printed
        # as 0.000000, not as -0.000000
        lines.append(f"  {vacuum['label']:<6s}{0.0 - vacuum['V']:>13.6f}    "
                     f"({position})")
    return '\n'.join(lines)


def vacua_of_pair(pair, vacua, fields):
    """The places (iF, iT) in the vacuum list `vacua` of the false and of the
    true vacuum of the bounce --pair <false>_<true>.  Stops the run, with the
    list of the vacua, on a pair that is not two of their labels, that
    connects two vacua of equal height (closer in V than
    potential_vgeneral_phi_v2.vacuum_degeneracy_tol: no bounce) or that goes
    upwards (its first vacuum, the false one, must lie below the second in
    the inverted potential -V)."""
    labels = [vacuum['label'] for vacuum in vacua]
    pair_labels = pair.strip().upper().split('_')
    if (len(pair_labels) != 2 or pair_labels[0] not in labels
            or pair_labels[1] not in labels):
        raise SystemExit(
            f"[ABORT PAIR] --pair {pair!r} does not name two vacua of this "
            f"potential.  A bounce is named <false>_<true> by the labels of "
            f"its false and of its true vacuum, for example --pair "
            f"{labels[-1]}_{labels[0]}:\n{vacua_list(vacua, fields)}")
    false_label, true_label = pair_labels
    iF, iT = labels.index(false_label), labels.index(true_label)
    # V(false vacuum) - V(true vacuum): positive for a bounce
    V_gap = vacua[iF]['V'] - vacua[iT]['V']
    # two vacua whose V differ by at most vacuum_degeneracy_tol (100 eps times
    # the size of the terms of V at the vacua, a hundred times the scale of the
    # round-off of V) count as of equal height; the same rule orders the vacua
    # and gives their labels
    equal_height_tol = vacuum_degeneracy_tol(vacua)
    if abs(V_gap) <= equal_height_tol:
        raise SystemExit(
            f"[ABORT PAIR] --pair {false_label}_{true_label} connects two "
            f"vacua of the same height (their V differ by {abs(V_gap):.3e}, "
            f"within the tolerance {equal_height_tol:.3e} of equal heights; "
            f"vacua far from the origin of field space: shift the fields so "
            f"that they lie near it): no bounce.  Choose two vacua of "
            f"different height:\n{vacua_list(vacua, fields)}")
    if V_gap < 0.0:
        raise SystemExit(
            f"[ABORT PAIR] --pair {false_label}_{true_label} goes upwards: "
            f"its first vacuum, the false one, must lie below the second in "
            f"the inverted potential -V.  Write --pair "
            f"{true_label}_{false_label}:\n{vacua_list(vacua, fields)}")
    return iF, iT


# --------------------------------------------------------------------------- #
#  Step 1: PRIMED FRAME, and the guard of the false vacuum                    #
# --------------------------------------------------------------------------- #
def assert_false_vacuum(pot_prime, false_vac_orig, true_vac_orig, pair_name):
    """GUARD FALSE-VACUUM: the origin of the primed frame is a critical point
    of V, grad V = 0.  One Newton step |H'(0)^-1 grad' V'(0)| (fv_newton_step)
    must move it by at most FALSE_VAC_OFFSET_MAX times the distance of the two
    vacua."""
    false_vac = np.asarray(false_vac_orig, float)
    true_vac = np.asarray(true_vac_orig, float)
    vacuum_separation = float(np.linalg.norm(true_vac - false_vac))
    newton_step = fv_newton_step(pot_prime)
    print(f"  [FALSE-VACUUM] one Newton step moves phi_fv by {newton_step:.2e} "
          f"= {newton_step/vacuum_separation:.1e} of the vacuum separation "
          f"{vacuum_separation:.6f} (limit {FALSE_VAC_OFFSET_MAX:g})")
    if newton_step > FALSE_VAC_OFFSET_MAX * vacuum_separation:
        raise RuntimeError(
            f"[ABORT FALSE-VACUUM] bounce {pair_name}: the false vacuum "
            f"{np.round(false_vac, 8)} does not solve grad V = 0 (Newton step "
            f"{newton_step:.3e} = {newton_step/vacuum_separation:.2e} of the "
            f"separation, above {FALSE_VAC_OFFSET_MAX:g}).  The vacuum search "
            f"ends at the round-off of grad V, which grows with the distance "
            f"of the vacua from the origin of field space: shift the fields "
            f"so that the vacua lie near the origin.")


# --------------------------------------------------------------------------- #
#  Step 2: SEED, the CT-bounce of CosmoTransitions                            #
# --------------------------------------------------------------------------- #
def seed_profile(pot_prime, true_vac_orig):
    """The CT-bounce, the first guess of the polished bounce: one
    CosmoTransitions fullTunneling call on the primed potential V', for any
    number of fields, with alpha = 3 (the friction term (3/r) dphi/dr of the
    O(4) equation) and the profile tolerance phitol = SEED_PHITOL, otherwise
    at the library's defaults.  The path deformation: on a trial path Phi(x)
    (x = the arclength from the true vacuum) the tangential equation
        d^2x/dr^2 + (3/r) dx/dr = dV'(Phi(x))/dx
    is solved by the over-/undershoot method, then the path is moved along
    the normal force Nbar = (d^2Phi/dx^2)(dx/dr)^2 - grad_perp V'; the two
    steps alternate until Nbar is small against grad V' (fRatio), and the
    CT-bounce is Phi(x(r)).  The first trial path is the straight line from
    the true to the false vacuum: of the bounces of this pair of vacua (a
    pair can have several, along different paths) the one this deformation
    reaches is found.  The seed selects the bounce; the solve of step 3 sets
    its accuracy.  GUARD BOUNCE-SEED stops the run when the call fails or
    ends with an action S_seed <= 0, which no bounce has.  Returns (R_seed,
    phi_seed) in the primed frame, with R_seed[0] = 0 exactly (bvp_polish
    needs the singular point r = 0 of the equation at the start of its
    grid)."""
    # CosmoTransitions is imported here, by the one step that uses it
    from cosmoTransitions import pathDeformation as pd
    true_prime = pot_prime.to_prime(np.asarray(true_vac_orig, float))
    # the first trial path (2, N): its two ends, the true vacuum and the false
    # vacuum at the primed origin, which CosmoTransitions joins by a straight
    # line
    trial_path = np.vstack([true_prime, np.zeros(pot_prime.N)])
    t0 = time.perf_counter()
    try:
        ct_result = pd.fullTunneling(trial_path, pot_prime.V, pot_prime.dV,
                                     tunneling_init_params={"alpha": 3},   # O(4)
                                     tunneling_findProfile_params={"phitol": SEED_PHITOL})
    except Exception as e:
        # CosmoTransitions ends a failed search with errors of several kinds
        # (its root finder: the same sign at both ends of the interval, or no
        # number at one end; its shooting: a trial solution runs past the
        # largest radius), so every error of the call gets this message, with
        # the library's own words quoted
        raise RuntimeError(
            '[ABORT BOUNCE-SEED] no bounce was found for this pair of vacua: '
            'the path deformation of CosmoTransitions (fullTunneling with '
            f'alpha = 3, phitol = {SEED_PHITOL:g}, otherwise at the library '
            'defaults), started on the straight line between the two vacua, '
            f'ended without a bounce ({type(e).__name__}: {e}).  Usual cause: '
            'no direct barrier between the two vacua (the path slides into '
            'another minimum) or a wall too thin for the over-/undershoot '
            'method (the release point then lies too close to the true '
            'vacuum to be resolved).  '
            'Another pair of vacua can still have a bounce.') from e
    seed_seconds = time.perf_counter() - t0
    # ct_result.Phi = Phi(x(r)) on the radii profile1D.R (profile1D.Phi is x(r))
    R_seed = np.asarray(ct_result.profile1D.R, float)
    phi_seed = np.asarray(ct_result.Phi, float)
    # fRatio = max|Nbar| / max|grad V'| on the final path (zero for the bounce
    # path)
    print(f"  [SEED] fullTunneling (alpha = 3, phitol = {SEED_PHITOL:g}): S_seed = "
          f"{float(ct_result.action):.6f}, fRatio = {float(ct_result.fRatio):.2e}, "
          f"{len(R_seed)} pts up to r = {R_seed[-1]:.4f}, {seed_seconds:.2f} s  "
          f"(the boundary-value solve below carries the accuracy)")
    # a bounce has S_E > 0: by Derrick's scaling argument S_E is half of its
    # gradient part
    if not float(ct_result.action) > 0.0:
        raise RuntimeError(
            f'[ABORT BOUNCE-SEED] the path deformation of CosmoTransitions '
            f'ended with the action S_seed = {float(ct_result.action):.6f} <= 0, '
            f'which no bounce has (S_E is half of its gradient part): it found '
            f'no bounce of this pair of vacua (its path can slide towards '
            f'another minimum; another pair of vacua can still have a bounce).'
            + ('  This potential is decoupled: in a bounce in which several '
               'fields tunnel each has its own negative eigenvalue; choose two '
               'vacua that differ in one field only.'
               if is_decoupled(pot_prime.params_no_const, pot_prime.fields) else ''))
    return R_seed, phi_seed


# --------------------------------------------------------------------------- #
#  Step 3: SOLVE, the polished bounce, and its guards                         #
# --------------------------------------------------------------------------- #
def polish_profile(R_seed, phi_seed, pot_prime, pair_name):
    """The polished bounce: bvp_polish, scipy's solve_bvp of the bounce
    equation with the Robin condition, started from the seed; then GUARD
    BOUNCE-ENDPOINT and GUARD BOUNCE-EOM on the solved profile.  Returns
    (R, phi_b, S_E): the radial grid, the bounce in the primed frame and its
    tree-level action."""
    polish_result = bvp_polish(R_seed, phi_seed, pot_prime)
    print(f"  [SOLVE] solve_bvp: success={polish_result['success']} ({polish_result['message']}); "
          f"{polish_result['niter']} refinement passes, {polish_result['nodes']} grid nodes, "
          f"worst relative collocation residual {polish_result['rms_max']:.2e}, "
          f"{polish_result['solve_seconds']:.2f} s")
    print(f"  [SOLVE] solved and stored to r_max = {polish_result['r_max']:.4f} (m_min*r_max = "
          f"{polish_result['m_min'] * polish_result['r_max']:.1f}, wall at m_min*r_w = "
          f"{polish_result['m_min'] * polish_result['r_w']:.2f})")
    if not polish_result['success']:
        # solve_bvp's own message names the failure; the node cap (status 1)
        # is the one failure with a remedy of its own
        remedy = ''
        if polish_result['status'] == 1:
            remedy = (f"  The radial grid of the solve hit POLISH_MAX_NODES = "
                      f"{POLISH_MAX_NODES} before reaching tol = {polish_result['tol']:g} "
                      f"(m_min*r_w = {polish_result['m_min'] * polish_result['r_w']:.1f}).  "
                      f"For a very thin wall (m_min*r_w above about 50) this means "
                      f"the seed's wall lies too far from the true one for the "
                      f"solve to converge: a larger node cap does not help, a "
                      f"smaller seed tolerance does (VGENERAL_PHI_SEED_PHITOL, "
                      f"{SEED_PHITOL:g} in this run).  "
                      f"The seed can also miss the bounce as a whole, the wall "
                      f"of every field far from its true radius (it can happen "
                      f"when the fields cross their walls at well separated "
                      f"radii): then neither tolerance nor the node cap helps, "
                      f"and stage 0 cannot solve this pair from its "
                      f"CosmoTransitions seed.  "
                      f"Otherwise either the model is written in large units "
                      f"(e.g. GeV-scale fields and couplings): enter it in "
                      f"units of a mass Lambda that makes its masses of order "
                      f"one (lnD_ren in the original units is the computed "
                      f"value minus 8 ln Lambda); or tol is so tight that the "
                      f"collocation residual meets round-off: loosen "
                      f"VGENERAL_PHI_POLISH_TOL.")
        raise RuntimeError(
            f"[ABORT BOUNCE-SOLVE] bounce {pair_name}: the boundary-value "
            f"solve did not converge (solve_bvp status {polish_result['status']}: "
            f"{polish_result['message']})." + remedy)
    R = np.asarray(polish_result['R'], float)
    phi_b = np.asarray(polish_result['phi_b'], float)
    assert_bounce_endpoints(phi_b, pot_prime, pair_name)
    assert_bounce_eom(R, phi_b, pot_prime, pair_name)
    print(f"  [ACTION] S_E = {polish_result['S_E']:.6f}")
    return R, phi_b, polish_result['S_E']


def eom_residual_rms(R, phi_b, pot_prime):
    """The residual of the bounce equation on the profile phi_b: the RMS over
    the radii and the N components of
        d^2phi^b_i/dr^2 + (3/r) dphi^b_i/dr - dV'/dphi'_i ,
    divided by the RMS of dV'/dphi'_i.  The derivatives are those of a cubic
    spline through the profile, whose error dominates this number: a test
    for gross failure (GUARD BOUNCE-EOM), not a measure of the accuracy of
    the bounce."""
    # one cubic spline through the N components (axis 0 = r): phi_spline(r, k)
    # = d^k phi_b/dr^k; the node r = R[0] = 0 is left out (3/r undefined there)
    phi_spline = CubicSpline(R, phi_b)
    r = R[1:]
    dV = pot_prime.dV(phi_b[1:])
    eom_residual = phi_spline(r, 2) + 3.0 / r[:, None] * phi_spline(r, 1) - dV
    return float(np.sqrt(np.mean(np.sum(eom_residual ** 2, axis=1))
                         / np.mean(np.sum(dV ** 2, axis=1))))


def assert_bounce_eom(R, phi_b, pot_prime, pair_name):
    """GUARD BOUNCE-EOM: the residual of the bounce equation on the profile
    (eom_residual_rms) is finite and at most EOM_RESIDUAL_MAX."""
    eom_resid = eom_residual_rms(R, phi_b, pot_prime)
    print(f"  [BOUNCE-EOM] final-profile EOM residual (RMS, normalized) = "
          f"{eom_resid:.2e}  (gross-failure limit {EOM_RESIDUAL_MAX:g})")
    if not np.isfinite(eom_resid) or eom_resid > EOM_RESIDUAL_MAX:
        raise RuntimeError(
            f"[ABORT BOUNCE-EOM] bounce {pair_name}: the residual of the bounce "
            f"equation on the profile, {eom_resid:.2e}, is not finite or above "
            f"{EOM_RESIDUAL_MAX:g}: the profile does not solve the equation.")


def assert_bounce_endpoints(phi_b, pot_prime, pair_name):
    """GUARD BOUNCE-ENDPOINT: the profile is a bounce, not the trivial
    solution phi_b = 0 (the false vacuum) of the same boundary-value problem,
    and it has decayed onto its tail at r_max.
    phi_b(0) is the release point phi_0, which no boundary condition fixes
    (a thick-wall bounce releases far from the true vacuum); it lies below
    the false vacuum, V'(phi_0) < V'(0) = 0, because the Euclidean energy
    E = |dphi_b/dr|^2/2 - V' only decreases, dE/dr = -(3/r) |dphi_b/dr|^2,
    from E(0) = -V'(phi_0) to E(inf) = 0.  phi_b(r_max) is left to the solve
    (the Robin condition fixes only the ratio of slope and value of the
    tail), so it is checked here: r_max lies at least
    K = POLISH_DECAY_LENGTHS_PAST_WALL decay lengths 1/m_min past the wall
    (bvp_polish), where a converged bounce has fallen to about e^-K of its
    size; the guard demands max_i |phi^b_i(r_max)| < e^(-K/2) max |phi_b|."""
    V_release = float(pot_prime.V(phi_b[0]))      # V'(phi_0); V' = 0 at phi_fv
    if not np.isfinite(V_release) or V_release >= 0.0:
        raise RuntimeError(
            f"[ABORT BOUNCE-ENDPOINT] bounce {pair_name}: phi_b(0) = "
            f"{np.round(pot_prime.to_original(phi_b[0]), 4)} (original field "
            f"space frame) has V(phi_b(0)) - V(phi_fv) = {V_release:+.6e}, not "
            f"below the false vacuum -- not the release point of a bounce (the "
            f"trivial phi_b = 0 solves the same boundary-value problem).")
    # the size of the bounce, max |phi_b| over r and i, and its size phi_end
    # at the radial grid endpoint r_max
    amplitude = float(np.max(np.abs(phi_b)))
    phi_end = float(np.max(np.abs(phi_b[-1])))
    if not phi_end < np.exp(-0.5 * POLISH_DECAY_LENGTHS_PAST_WALL) * amplitude:
        raise RuntimeError(
            f"[ABORT BOUNCE-ENDPOINT] bounce {pair_name}: |phi_b(r_max)| = "
            f"{phi_end:.3e} = {phi_end / amplitude:.2e} of the amplitude, not "
            f"below e^(-{POLISH_DECAY_LENGTHS_PAST_WALL:g}/2) -- the profile "
            f"has not decayed onto its tail at r_max.")


# --------------------------------------------------------------------------- #
#  Step 4: CENSUS of the partial waves n = 0 and n = 1                        #
# --------------------------------------------------------------------------- #
def bounce_census(R, U_int_matrix, m2, pair_name):
    """The mode census of the bounce: every zero crossing s2_z of an
    eigenvalue of the constant Wronskian C(n, s2) in the partial waves n = 0
    and n = 1, with the number of modes on each (mode_census.modes_at_root).
    det C(n, s2) = 0 exactly where omega^2 = -s2 is an eigenvalue of the
    partial wave n, so each zero crossing is one eigenvalue: in n = 0 the
    negative ones; in n = 1 the zero mode eigenvalue and every other
    discrete eigenvalue of the scan window, positive ones included (a
    positive one between the low end of the window and the threshold of the
    continuous spectrum, omega^2 = min_i m_i^2, is not looked for).
    census_accept, the verdict of the gate
    (mode_census.assert_one_negative_eigenvalue), is True when n = 0 has one
    zero crossing and n = 1 one dangerous zero crossing, the zero mode, with
    one mode on each; the zero mode eigenvalue omega2_10 = -s2_z does not lie
    below -zero_mode_tol (the partial wave n = 1 would then hold four
    negative modes in place of its four zero modes); and the census left
    nothing unresolved (no region in which an eigenvalue of C came close to
    zero without a located zero crossing -- in n = 1 only a region reaching
    s2 >= -zero_mode_tol, where a dangerous eigenvalue could hide, counts --
    and no zero mode of n = 0).
    The bounce then has exactly one negative eigenvalue: the radial operators
    of the partial waves differ only by the term n(n+2)/r^2, which grows with
    n, so with the zero mode as the lowest eigenvalue of n = 1 no partial
    wave n >= 2 has a negative one.
    Returns the census dict under the key names of the bounce file,
    census_*."""
    engine = GreensFunction(R, U_int_matrix, m2)
    # the n = 0 scan window: s2_high = (1 + eps) |min_r lambda(r)|, lambda(r)
    # the lowest eigenvalue of H'(phi_b(r)), above which no s2_z lies, and
    # s2_low = f_0 s2_high, f_0 the accuracy floor, at s2 = 0, of the
    # eigenvalue of C nearest zero
    s2_low, s2_high = negative_mode_window(engine, U_int_matrix, m2)
    # the two zero-mode levels of this bounce: an eigenvalue with
    # |omega^2| <= zero_mode_tol is zero within the zero-mode level (n = 1: a
    # zero mode; n = 0: the zero-mode test), and |omega2_10| <= zero_mode_trust
    # counts as converged (stage 0b warns above it)
    zero_mode_tol, zero_mode_trust = zero_mode_levels(s2_high, float(np.min(m2)))

    print(f"\n[CENSUS {pair_name}] the mode census of the partial waves "
          f"n = 0 and n = 1")
    s2_roots_n0, n_modes_n0, crossing_resid_n0, n_unresolved_n0 =\
        negative_mode_census(engine, s2_low, s2_high, zero_mode_tol)
    s2_z, s2_roots_n1, n_modes_n1, crossing_resid_n1, n_unresolved_n1 =\
        zero_mode_census(engine, s2_high, zero_mode_tol)

    # the dangerous zero crossings of n = 1, s2 >= -zero_mode_tol
    # (mode_census.dangerous_n1_mask): the zero mode, a further zero mode or a
    # negative eigenvalue; a positive discrete eigenvalue is not dangerous
    n1_dangerous = dangerous_n1_mask(s2_roots_n1, s2_z, zero_mode_tol)
    n1_dangerous_modes = np.asarray(n_modes_n1, int)[n1_dangerous]
    # the accepted spectrum: one negative eigenvalue (one n = 0 zero crossing,
    # one mode on it) and, of the dangerous n = 1 zero crossings, only the
    # zero mode (one zero crossing, one mode on it), with nothing unresolved.
    # The zero mode eigenvalue omega2_10 = -s2_z must not lie below
    # -zero_mode_tol: the partial wave n = 1 would then hold four negative
    # modes in place of its four zero modes
    one_negative_mode = len(s2_roots_n0) == 1 and int(n_modes_n0[0]) == 1
    one_zero_mode = (n1_dangerous_modes.size == 1
                     and int(n1_dangerous_modes[0]) == 1
                     and s2_z <= zero_mode_tol)
    return dict(
        # the zero crossings, ascending in s2; each is an eigenvalue
        # omega^2 = -s2
        census_n0_s2=np.array(s2_roots_n0, float),
        census_n1_s2=np.array(s2_roots_n1, float),
        # the number of modes on each zero crossing
        census_n0_modes=np.array(n_modes_n0, int),
        census_n1_modes=np.array(n_modes_n1, int),
        # |det C| at the zero crossing of the negative mode (n = 0) and of the
        # zero mode (n = 1)
        census_n0_resid=float(crossing_resid_n0),
        census_n1_resid=float(crossing_resid_n1),
        # what the census could not settle (regions in which a dangerous mode
        # could hide; for n = 0 also a zero mode): one is enough for the
        # census not to be accepted
        census_n0_unresolved=int(n_unresolved_n0),
        census_n1_unresolved=int(n_unresolved_n1),
        # the zero crossing of the zero mode, omega2_10 = -census_s2_z
        census_s2_z=float(s2_z),
        census_zero_mode_tol=float(zero_mode_tol),
        census_zero_mode_trust=float(zero_mode_trust),
        census_accept=bool(one_negative_mode and one_zero_mode
                           and not (n_unresolved_n0 or n_unresolved_n1)),
    )


# --------------------------------------------------------------------------- #
#  Step 5: the REFERENCE profile of the bounce sensitivity indicator          #
# --------------------------------------------------------------------------- #
def reference_profile(R, phi_b, pot_prime, pair_name):
    """The reference profile of the bounce sensitivity indicator eps_bounce:
    the same boundary-value solve (bvp_polish), started from the bounce, at
    the tighter tolerances POLISH_TOL_REF (the tightest first), on the same
    domain and tabulated on the same radial grid R, so that the two profiles
    differ by the error of the solve only; checked by GUARD BOUNCE-ENDPOINT
    like the bounce.  assemble_lnD_vgeneral_phi_v2 compares A1_fin, A2_fin
    and A3 of the two profiles in eps_bounce.  Returns (phi_b_ref (nR, N),
    tol_ref), both NaN when no tolerance converged (eps_bounce is then
    reported as not evaluated, never as zero)."""
    for tol_ref in POLISH_TOL_REF:
        try:
            polish_result_ref = bvp_polish(R, phi_b, pot_prime, tol=tol_ref, eval_R=R)
            if not polish_result_ref['success']:
                raise RuntimeError(f"solve_bvp: {polish_result_ref['message']}")
            assert_bounce_endpoints(polish_result_ref['phi_b'], pot_prime,
                                    pair_name)
        except Exception as exc:
            print(f"  [BOUNCE-REFERENCE] {pair_name}: reference solve at "
                  f"tol={tol_ref:g} failed ({type(exc).__name__}: {exc})")
            continue
        print(f"  [BOUNCE-REFERENCE] {pair_name}: reference profile at "
              f"tol={tol_ref:g} on the radial grid R of the bounce ({len(R)} "
              f"nodes) stored as phi_b_ref")
        return np.asarray(polish_result_ref['phi_b'], float), float(tol_ref)
    tolerances = ', '.join(f'{tol:g}' for tol in POLISH_TOL_REF)
    print(f"  [BOUNCE-REFERENCE] {pair_name}: no reference profile at any "
          f"of the tolerances {tolerances} -- phi_b_ref stored NaN; "
          f"assemble_lnD_vgeneral_phi_v2 reports the bounce sensitivity "
          f"indicator as not evaluated, never zero")
    return np.full(np.shape(phi_b), np.nan), float('nan')


# --------------------------------------------------------------------------- #
#  The two files of stage 0: the vacua, and the bounce                        #
# --------------------------------------------------------------------------- #
def vacua_arrays(vacua):
    """The vacuum list as the two arrays both files of this stage store and
    the plot codes read: vacuum_labels (n_vacua,) and vacuum_positions
    (n_vacua, N), original field space frame, TV first, FV last."""
    return dict(
        vacuum_labels=np.array([vacuum['label'] for vacuum in vacua]),
        vacuum_positions=np.array([vacuum['point'] for vacuum in vacua], float))


def bounce_npz_payload(R, phi_b, phi_b_orig, params, fields,
                       false_vac, true_vac, S_E, iF, iT, pair_name,
                       L_matrix, census, phi_b_ref, bounce_ref_tol, m2,
                       vacua):
    """The content of the bounce file, written once: every later stage stamps
    its output with the checksum of this file (bounce_sha).  `pair_name` is
    the bounce name <false>_<true>, iF and iT the places of its two vacua in
    the vacuum list `vacua`, `census` the dict of bounce_census (under its
    key names census_*)."""
    return dict(
        params=np.asarray(params, float),
        fields=np.array(list(fields)),
        false_vac=np.asarray(false_vac, float),
        true_vac=np.asarray(true_vac, float),
        R=np.asarray(R, float),
        phi_b=np.asarray(phi_b, float),
        phi_b_orig=np.asarray(phi_b_orig, float),
        S_E=float(S_E),
        false_index=int(iF),
        true_index=int(iT),
        pair_name=pair_name,
        L_matrix=np.asarray(L_matrix, float),
        **vacua_arrays(vacua),
        # the mode census (bounce_census), keys census_*
        **census,
        # the reference profile of eps_bounce and its tolerance
        phi_b_ref=np.asarray(phi_b_ref, float),
        bounce_ref_tol=float(bounce_ref_tol),
        # the pipeline version and the stamp of the potential (m_i^2 and the
        # couplings) that every stage file carries
        code_version=VGENERAL_PHI_PIPELINE_VERSION,
        potential_id=potential_id(m2, params, fields),
    )


def assert_stored_bounce(bounce_npz, params, fields, false_vac, true_vac,
                         pair_name):
    """GUARD BOUNCE-FILE: a bounce file that already exists under the tag of
    the run is not solved again, so it must hold the bounce asked for: the
    same fields and couplings (compared exactly: both come from the
    --couplings text) and the same two vacua (another --seed-range can give
    the same labels to other vacua)."""
    with np.load(bounce_npz) as stored:
        stored_fields = tuple(str(f) for f in stored['fields'])
        stored_params = np.asarray(stored['params'], float)
        stored_false_vac = np.asarray(stored['false_vac'], float)
        stored_true_vac = np.asarray(stored['true_vac'], float)
    # the largest distance of a stored vacuum from the vacuum asked for
    offset_max = FALSE_VAC_OFFSET_MAX * np.linalg.norm(true_vac - false_vac)
    if not (stored_fields == tuple(fields)
            and np.array_equal(stored_params, params)
            and np.linalg.norm(stored_false_vac - false_vac) <= offset_max
            and np.linalg.norm(stored_true_vac - true_vac) <= offset_max):
        raise SystemExit(
            f"[ABORT BOUNCE-FILE] {bounce_npz} exists and holds another bounce "
            f"than {pair_name} of this potential (other fields, couplings or "
            f"vacua; another --seed-range can give the same labels to other "
            f"vacua):\n"
            f"  stored:   fields {stored_fields}, false vacuum "
            f"{np.round(stored_false_vac, 8)}, true vacuum "
            f"{np.round(stored_true_vac, 8)}\n"
            f"  this run: fields {tuple(fields)}, false vacuum "
            f"{np.round(false_vac, 8)}, true vacuum {np.round(true_vac, 8)}\n"
            f"Start again with another --tag or --data-dir.")


# --------------------------------------------------------------------------- #
#  The potential from the command line: --fields and --couplings              #
# --------------------------------------------------------------------------- #
def parse_fields(spec):
    """'x,y,z' -> validated fields tuple (distinct single lowercase letters,
    'c' reserved)."""
    return validate_fields([t.strip() for t in spec.split(',') if t.strip()])


def parse_couplings(spec):
    """'x2=-2.0,y2=-2.0,...' -> {monomial_name: float}.  Names are validated
    downstream by couplings_to_params against the declared fields."""
    couplings = {}
    for term in spec.split(','):
        term = term.strip()
        if not term:
            continue
        if '=' not in term:
            raise RuntimeError(
                f"[ABORT] --couplings term {term!r} is not 'name=value' "
                f"(e.g. 'x2=-2.0,y2=-2.0,xy2=1.0,x4=1.0,y4=1.0').")
        name, value = term.split('=', 1)
        name = name.strip()
        try:
            couplings[name] = float(value.strip())
        except ValueError:
            raise RuntimeError(
                f"[ABORT] --couplings value for {name!r} is not a number: "
                f"{value.strip()!r}.")
    return couplings


# --------------------------------------------------------------------------- #
#  The stage: the vacua, then the bounce of --pair, its census and the gate   #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 0.  Without --pair: the vacua of '
                    'the potential, printed and stored.  With --pair: the '
                    'bounce between two of them, its mode census and the '
                    'gate (exactly one negative eigenvalue).')
    add_standard_cli(ap)   # --bounce-npz is not used: this stage writes it
    # without --tag the bounce file is bounce_data_vgeneral_phi_v2.npz
    ap.set_defaults(tag='vgeneral_phi_v2')
    ap.add_argument('--fields', required=True,
                    help="comma-separated scalar field names, e.g. 'x,y,z' "
                         "(distinct single lowercase letters; 'c' reserved)")
    ap.add_argument('--couplings', required=True,
                    help="the couplings of the potential as 'name=value,...' "
                         "over the monomials of degree <= 4 of --fields "
                         "(e.g. 'x2=-2,y2=-2,xy2=1,x2y2=0.15,x4=1,y4=1'); "
                         "unlisted monomials are 0, an unknown name aborts")
    ap.add_argument('--pair', default=None, metavar='FALSE_TRUE',
                    help='the bounce, named by the labels of its false and of '
                         'its true vacuum (FV_TV, M1_TV, FV_M0, ...).  Without '
                         '--pair the vacua and their labels are printed and '
                         'stored, and nothing else is computed.')
    ap.add_argument('--pair-name', action='store_true',
                    help='check --pair against the vacua, print the bounce '
                         'name and stop; the driver names its automatic tag '
                         'with it')
    ap.add_argument('--seed-range', default=None, metavar='LO,HI',
                    help='the box [LO,HI]^N of the start points (seeds) of the '
                         'vacuum search (default: the box of the Cauchy root '
                         'bound of grad V, which contains every vacuum)')
    args = ap.parse_args()

    # the box of the vacuum search (None = derived from the couplings)
    seed_range = None
    if args.seed_range is not None:
        try:
            lo, hi = (float(v) for v in args.seed_range.split(','))
        except ValueError:
            raise SystemExit(f'[ABORT] --seed-range must be LO,HI '
                             f'(got {args.seed_range!r})')
        if not lo < hi:
            raise SystemExit(f'[ABORT] --seed-range needs LO < HI '
                             f'(got {lo}, {hi})')
        seed_range = (lo, hi)

    fields = parse_fields(args.fields)
    params = couplings_to_params(parse_couplings(args.couplings), fields)
    print("Fields:", tuple(fields))
    print("Couplings:", ', '.join(
        f'{name}={c_m:.12g}'
        for name, c_m in zip(monomial_order(fields), params)))

    # ---- the vacua of the potential (find_all_minima: the local minima of
    #      V, sorted by V ascending, each with its label) --------------------
    vacua = find_all_minima(params, fields, seed_range)
    print("\nThe vacua of the potential, in the original field space frame.  "
          "TV = the true vacuum, the highest\npoint of the inverted potential "
          "-V; M0, M1, ... the vacua below it; FV = the false vacuum, the "
          "lowest\n(equal heights: ordered by their coordinates).  The "
          "heights are given without the constant term c of V:")
    print(vacua_list(vacua, fields))
    if len(vacua) < 2:
        raise SystemExit(
            f"[ABORT VACUA] a bounce needs two vacua, and the search found "
            f"{len(vacua)}.  If the potential has more vacua, search again "
            f"over another box (--seed-range LO,HI): the seeds of the search "
            f"can miss the basin of a vacuum.")
    # all vacua of one height (vacuum_degeneracy_tol, the rule of
    # vacua_of_pair): no two of them have a bounce
    V_values = [vacuum['V'] for vacuum in vacua]
    V_spread = max(V_values) - min(V_values)
    equal_height_tol = vacuum_degeneracy_tol(vacua)
    if V_spread <= equal_height_tol:
        raise SystemExit(
            f"[ABORT VACUA] a bounce needs two vacua of different height, and "
            f"the {len(vacua)} vacua found have one height (their V differ by "
            f"at most {V_spread:.3e}, within the tolerance "
            f"{equal_height_tol:.3e} of equal heights; vacua far from the "
            f"origin of field space: shift the fields so that they lie near "
            f"it).  If the potential has more vacua, search again over "
            f"another box (--seed-range LO,HI): the seeds of the search can "
            f"miss the basin of a vacuum.")
    os.makedirs(args.data_dir, exist_ok=True)

    # ---- WITHOUT --pair: the vacua are stored for their picture, and the
    #      user chooses two of them ------------------------------------------
    if args.pair is None:
        vacua_npz = os.path.join(args.data_dir, VACUA_NPZ)
        atomic_savez(vacua_npz, fields=np.array(list(fields)), params=params,
                     **vacua_arrays(vacua))
        print(f"\n[vacua] stored in {vacua_npz}")
        return

    # ---- WITH --pair: the bounce the user chose -----------------------------
    iF, iT = vacua_of_pair(args.pair, vacua, fields)
    pair_name = f"{vacua[iF]['label']}_{vacua[iT]['label']}"
    if args.pair_name:
        print(pair_name)
        return
    false_vac, true_vac = vacua[iF]['point'], vacua[iT]['point']
    # bounce_data_<tag>.npz, the file every later stage reads
    bounce_npz = stage_paths(args.data_dir, args.tag)['bounce']

    if os.path.isfile(bounce_npz):
        assert_stored_bounce(bounce_npz, params, fields, false_vac, true_vac,
                             pair_name)
        print(f"\n[bounce] {bounce_npz} holds the bounce {pair_name} of this "
              f"potential: it is not solved again.")
    else:
        print("\n========================================================")
        print(f"Bounce {pair_name} (original field space frame)")
        print(f"  false vacuum {vacua[iF]['label']} = {false_vac}")
        print(f"  true vacuum  {vacua[iT]['label']} = {true_vac}")
        print("========================================================")
        # 1. PRIMED FRAME
        pot_prime = PrimedPotential(params, false_vac, fields)
        assert_false_vacuum(pot_prime, false_vac, true_vac, pair_name)

        # 2. SEED
        R_seed, phi_seed = seed_profile(pot_prime, true_vac)

        # 3. SOLVE, with the guards on the solved profile
        R, phi_b, S_E = polish_profile(R_seed, phi_seed, pot_prime, pair_name)

        # 4. CENSUS, on the background every later stage rebuilds from the
        # bounce file (load_background): the squared masses m_i^2 at the false
        # vacuum and the interaction Hessian U_int = H'(phi_b) - diag(m_i^2)
        m2, _ = m2_and_mu(pot_prime)
        U_int_matrix = interaction_hessian_matrix(pot_prime, phi_b)
        census = bounce_census(R, U_int_matrix, m2, pair_name)

        # 5. REFERENCE, the profile of the bounce sensitivity indicator
        phi_b_ref, bounce_ref_tol = reference_profile(R, phi_b, pot_prime,
                                                      pair_name)

        # the bounce file; phi_b_orig is the bounce in the original field
        # space frame
        phi_b_orig = pot_prime.to_original(phi_b)
        atomic_savez(bounce_npz, **bounce_npz_payload(
            R=R, phi_b=phi_b, phi_b_orig=phi_b_orig, params=params,
            fields=fields, false_vac=false_vac, true_vac=true_vac, S_E=S_E,
            iF=iF, iT=iT, pair_name=pair_name,
            L_matrix=pot_prime.L_matrix, census=census, phi_b_ref=phi_b_ref,
            bounce_ref_tol=bounce_ref_tol, m2=m2, vacua=vacua))
        print(f"\n[bounce] {pair_name}: S_E = {S_E:.6f} -> {bounce_npz}")

    # 6. GATE, on the census the bounce file stores
    with np.load(bounce_npz) as bounce_data:
        census = stored_census(bounce_data)
    if census is None:
        raise SystemExit(
            f"[ABORT BOUNCE-FILE] {bounce_npz} holds no mode census of this "
            f"pipeline version, so the gate cannot read it.  Start again with "
            f"another --tag or --data-dir.")
    assert_one_negative_eigenvalue(census, pair_name,
                                   is_decoupled(params, fields))


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
