"""mode_census_vgeneral_phi_v2.py -- the mode census of stage 0: the search for
the dangerous mode eigenvalues of the bounce, the negative mode eigenvalue
omega2_00 of the partial wave n = 0 and the zero mode eigenvalue omega2_10 of
n = 1; and the gate after it, which lets the computation continue only for a
bounce with exactly one negative eigenvalue.

At s2 = -omega^2, omega^2 an eigenvalue of the radial fluctuation operator of
the partial wave n, the basisfunctions of the - branch (regular at r = 0)
and of the + branch (decaying at r -> inf) are linearly dependent: the
constant Wronskian C(n, s2) is singular, and the radial Green's function,
which carries C^-1, has its pole,
    det C(n, s2_z) = 0   <=>   omega^2 = -s2_z is an eigenvalue of the wave n.
det C is the product of the N eigenvalues lambda_k(s2) of C.  The census
finds every zero crossing s2_z of a lambda_k in three steps:
    1. the coarse s2-grid of N_s nodes from s2_low to s2_high, geometric for
       n = 0 (negative_mode_census) and linear around s2 = 0 for n = 1
       (zero_mode_census), with the eigenvalues lambda_k of C at every node
       (census_sector);
    2. every interval with lambda_k(s2_j) lambda_k(s2_{j+1}) <= 0, or in which
       a lambda_k comes close to zero, is marked and refined on a linear grid
       of N_f nodes, where it is marked again (_locate);
    3. brentq gives s2_z in every marked interval with a sign change
       (_crossing_in_interval).
det_C_scan gives stages 0a, 0b the curves det C(n, s2) of their figure.

READS   the h-ODE engine on the bounce (greens_function.GreensFunction): C
        from the - branch, solved in one LSODA call at all nodes of a grid
        that are not solved yet (brentq asks for one s2 at a time); U_int and
        m_i^2 for s2_high; the keys census_* of a bounce file (stored_census).
WRITES  no file; stage 0 stores the census as the keys census_* of the bounce
        file.
"""
import numpy as np
from scipy.optimize import brentq

from pipeline_helpers_vgeneral_phi_v2 import require_finite


# --------------------------------------------------------------------------- #
#  The constant Wronskian C = 1 + h^-(inf), its eigenvalues and their floors  #
# --------------------------------------------------------------------------- #
def constant_wronskian_matrix(engine, n, s2_values):
    """The constant Wronskian C(n, s2) of the partial wave n at every s2 of
    s2_values, shape (len(s2_values), N, N), from one LSODA call of the -
    branch for all of them (state_minus_r_max): h^- and dh^-/dr at r_max give
        C_ab = delta_ab + h^-_{ab}(inf)
             = delta_ab + h^-_{ab}(r_max)
               + r_max I_nu(kappa_a r_max) K_nu(kappa_a r_max)
                 dh^-_{ab}/dr (r_max)."""
    states_r_max = engine.state_minus_r_max(n, np.asarray(s2_values, float))
    return np.array([np.eye(engine.N)
                     + engine.h_minus_matrix_inf(n, float(s2), state_r_max[0], state_r_max[1])
                     for s2, state_r_max in zip(s2_values, states_r_max)])


def constant_wronskian_and_floor(engine, n, s2, C_matrix=None):
    """(C_matrix, lam_C, floor) at one (n, s2): the constant Wronskian C, its
    N eigenvalues lam_C (the lambda_k) and the accuracy floor of each.  Without
    a given C_matrix, constant_wronskian_matrix builds it at this one s2; a
    given C_matrix (from constant_wronskian_matrix for all nodes of a grid, or
    built by GreensFunction.branch_objects) is used as it is.
    det C and the lambda_k do not change when C is transposed, so the order
    of its two indices does not matter here.

    floor[k] is how far lambda_k can move within the accuracy of the solve,
    to first order.  LSODA keeps the local error of each step within its
    tolerances, so the error of an entry of C is estimated (not bounded) by
        |delta C| = rtol |h^-(inf)| + atol     (the 1 in C is exact).
    An error delta C moves lambda_k by (X^-1 delta C X)_kk, X the
    eigenvectors of C as columns, so
        floor[k] = (|X^-1| |delta C| |X|)_kk ,
    but at least 4 eps max_k |lambda_k| (eps = 2.2e-16 of float64: numpy's
    eigenvalues carry a round-off of about eps times the largest one).  Each
    lambda_k has a floor of its own: where a heavy field component feeds a
    lighter one through the bubble wall, the entries of C differ by many
    orders of magnitude, and the lambda_k that crosses zero is known far
    better than rtol times the largest entry.  The floor decides when a
    refinement stops, when |Im lambda_k| is round-off, the lower end s2_low
    of the n = 0 grid (negative_mode_window), whether lambda_k vanishes at a
    located s2_z (_crossing_in_interval) and how many modes share it
    (modes_at_root)."""
    if C_matrix is None:
        C_matrix = constant_wronskian_matrix(engine, n, [s2])[0]
    h_minus_matrix_inf = C_matrix - np.eye(C_matrix.shape[0])
    lam_C, X_matrix = np.linalg.eig(C_matrix)
    delta_C_matrix = engine.rtol * np.abs(h_minus_matrix_inf) + engine.atol
    floor = np.diag(np.abs(np.linalg.inv(X_matrix)) @ delta_C_matrix @ np.abs(X_matrix))
    # at least the round-off of the eigenvalues themselves
    floor = np.maximum(floor, 4.0 * np.finfo(float).eps * np.max(np.abs(lam_C)))
    return C_matrix, lam_C, floor


# The nodes of the curve det C(n, s2) that stages 0a, 0b store (keys
# s2_scan, det_scan; the figure of the dangerous mode eigenvalues draws it):
# a plot density; the census and lnD_ren do not use it.
DET_SCAN_PTS = 129


def det_C_scan(engine, n, scan):
    """det C(n, s2) at every node of `scan` -> det_scan (P,), the curve that
    stages 0a, 0b store and the figure of the dangerous mode eigenvalues
    draws: the product of the N eigenvalues lambda_k of C (two of them can
    form a complex pair: C is not symmetric)."""
    _, _, _, det = _lam_on_grid(engine, n, scan, {})
    return det


# --------------------------------------------------------------------------- #
#  The three steps of the census: the zero crossings s2_z of the lambda_k     #
# --------------------------------------------------------------------------- #
# The census follows the eigenvalues lambda_k of C, not det C: at every node
# the N eigenvalues are sorted by their real parts, so that lambda_k, the k-th
# of them, is a continuous function of s2 (which eigenvalue is which is lost;
# the sign test and brentq need only the continuity).  Every zero crossing
# s2_z of a lambda_k is one mode, omega^2 = -s2_z.  Beyond the sign test the
# census
#   * also marks an interval in which a lambda_k comes close to zero without
#     a sign change (DIP_FRAC): two zero crossings of opposite slope inside
#     one interval leave the same sign at its two ends (also when they belong
#     to two eigenvalues: their sorted curves exchange their roles there); the
#     refinement separates them into intervals with a sign change each.  Such
#     a pair that leaves no dip at the nodes of its interval is not found;
#   * follows the real parts of a complex pair (C is not symmetric): the pair
#     keeps two neighboring places with one real part, and a real part that
#     passes through zero while |Im lambda_k| is above its accuracy floor is
#     no mode (a zero of C needs Im lambda_k = 0);
#   * reports a region it cannot settle (a lambda_k within its accuracy floor
#     on a whole refined grid, a located s2 at which lambda_k has not
#     collapsed, or REFINE_MAX_ROUNDS refinements without settling) as
#     unresolved: never a mode, and the census is not accepted when a
#     dangerous mode could hide there (n = 0: every region; n = 1: a region
#     reaching s2 >= -zero_mode_tol).
# The constants of the census are dimensionless: none is a level in s2 or in
# lambda_k.
REFINE_PTS = 33         # N_f, the nodes of a refined grid; the s2 step
                        # shrinks by N_f - 1 = 32 per refinement
DIP_FRAC = 0.5          # a local minimum of |lambda_k| at most DIP_FRAC of the
                        # larger of its two neighboring values is an approach
                        # to zero and is refined: a lambda_k heading for zero
                        # halves again at every refinement and is followed
                        # down, an ordinary minimum stops halving after a
                        # round or two and the refinement ends there
VERIFY_FRAC = 1e-6      # at a located s2_z, |lambda_k| must be at its floor or
                        # below VERIFY_FRAC times its larger value at the ends
                        # of the marked interval; an interval without a zero
                        # leaves the ratio near 1
REFINE_MAX_ROUNDS = 12  # the most refinements of one marked interval: 12
                        # shrink the s2 step by 32^12 = 1e18, far past the
                        # resolution of the accuracy floor, which ends a
                        # genuine refinement first
SOLVE_BUDGET = 20000    # the most s2 nodes at which the census of one wave
                        # computes C: beyond them it stops (a census that
                        # settles needs a few hundred)

# The known cause of a census that cannot settle, printed by GUARD CENSUS,
# GUARD EIG-WINDOW, GUARD COLEMAN-N0 and GUARD COLEMAN-N1: the basisfunction
# of a heavy field component grows like exp(m_max r); through the coupling
# [U_int]_ij in the bubble wall it enters a lighter field component, where
# h^- is measured in units of that component's free modefunction
# ~ exp(m_min r), so the entries of C grow like exp[(m_max - m_min) r_w].
MASS_HIERARCHY_MSG = (
    "A known cause is a limit of float64 (16 digits): field components of "
    "very different masses coupled on a large bubble.  The entries of C grow "
    "like exp[(m_max - m_min) r_w] (m_max, m_min the masses of two field "
    "components the bounce couples, r_w the bubble wall radius); the "
    "eigenvalue of C that crosses zero is then lost in the round-off of the "
    "large ones.  Use a potential whose coupled fields have closer masses or "
    "whose bounce has a smaller bubble.")


def modes_at_root(real_eigenvalues, accuracy_floor):
    """How many modes share one located zero crossing s2_z: how many real
    lambda_k are at their accuracy floor there (both arrays in the same sorted
    order, a complex lambda_k passed as NaN), at least 1.  At s2_z the located
    lambda_k sits at its floor and every other lambda_k at its own finite
    size, unless it vanishes at the same s2_z: two modes at one s2_z (a
    symmetric potential) are counted from the eigenvalues, without relying on
    two located zero crossings that land near each other."""
    return max(1, int(np.count_nonzero(
        np.abs(real_eigenvalues) <= accuracy_floor)))


def _lam_at_node(engine, n, s2, lam_by_s2, C_matrix=None):
    """The eigenvalues of C at one node s2 -> (lam, floor, imag, det C): the
    real parts of the N eigenvalues lambda_k in ascending order, their
    accuracy floors (constant_wronskian_and_floor) and |Im lambda_k| in the
    same order, and det C, the product of all N eigenvalues (reported as
    |det C| at a located s2_z).  lam_by_s2 = {s2: (lam, floor, imag, det C)}
    is the table of one census: every node is solved once and kept, so the
    end nodes that a refined grid shares with the grid above cost no solve.
    A node that is not in the table yet is solved here, unless its C_matrix
    is handed over (_lam_on_grid)."""
    s2 = float(s2)
    if s2 not in lam_by_s2:
        if len(lam_by_s2) >= SOLVE_BUDGET:
            raise RuntimeError(
                f'[ABORT CENSUS] the census of the partial wave n = {n} needed '
                f'C at more than {SOLVE_BUDGET} s2 nodes without settling (one '
                f'that settles needs a few hundred): no mode count can be read '
                f'from it.  ' + MASS_HIERARCHY_MSG)
        _, lam_C, floor = constant_wronskian_and_floor(engine, n, s2, C_matrix)
        require_finite(lam_C, f'[ABORT CENSUS] non-finite eigenvalue of the '
                              f'n={n} constant Wronskian at s2={s2:.6e}')
        order = np.argsort(lam_C.real)      # ascending real parts
        lam_by_s2[s2] = (lam_C.real[order], floor[order],
                         np.abs(lam_C.imag[order]), float(np.prod(lam_C).real))
    return lam_by_s2[s2]


def _lam_on_grid(engine, n, grid, lam_by_s2):
    """_lam_at_node over a grid -> (lam, floor, imag), each (P, N), and
    det C, (P,).  The nodes of the grid that are not in lam_by_s2 yet are
    solved together, in one LSODA call (constant_wronskian_matrix)."""
    new_s2 = [float(s2) for s2 in grid if float(s2) not in lam_by_s2]
    if new_s2:
        for s2, C_matrix in zip(new_s2, constant_wronskian_matrix(engine, n, new_s2)):
            _lam_at_node(engine, n, s2, lam_by_s2, C_matrix)
    pts = [_lam_at_node(engine, n, s2, lam_by_s2) for s2 in grid]
    return tuple(np.array([p[j] for p in pts]) for j in range(4))


def _sign_changes_and_dips(lam):
    """The marks of step 2 on one grid -> (sign_changes, dips).
    sign_changes: [(i, k)], every interval (s2_i, s2_{i+1}) with
        lambda_k(s2_i) lambda_k(s2_{i+1}) <= 0; both values must be finite (a
        lambda_k masked as round-off, NaN, carries no information).
    dips: {i}, the intervals next to a node j at which |lambda_k| is a local
        minimum and at most DIP_FRAC of the larger of its two neighboring
        values (the larger one: two zero crossings inside one interval leave
        two small values side by side, so the smaller neighbor shows no
        descent).  The interval that carries the sign change of that lambda_k
        is not marked as a dip (the zero crossing explains the small value);
        the interval on the other side is: three zero crossings close
        together show one sign change in one interval and two more,
        invisible, in the next.
    The two end nodes of the grid are never dips: refining next to an end
    shows nothing of what lies beyond it (_descending_at_low_end)."""
    n_scan, N = lam.shape
    sign_changes, dips = [], set()
    for k in range(N):
        lam_k = lam[:, k]
        unmasked = np.isfinite(lam_k)
        sign_change_at = set()
        for i in range(n_scan - 1):
            if unmasked[i] and unmasked[i + 1] and lam_k[i] * lam_k[i + 1] <= 0.0:
                sign_changes.append((i, k))
                sign_change_at.add(i)
        abs_lam_k = np.abs(lam_k)
        for j in range(1, n_scan - 1):
            if not (unmasked[j] and unmasked[j - 1] and unmasked[j + 1]):
                continue
            smaller_neighbor, larger_neighbor = sorted(
                (abs_lam_k[j - 1], abs_lam_k[j + 1]))
            if abs_lam_k[j] > smaller_neighbor:
                continue                      # not a local minimum
            if abs_lam_k[j] > DIP_FRAC * larger_neighbor:
                continue                      # a flat bend, not a descent
            dips |= {j - 1, j} - sign_change_at
    return sign_changes, dips


def _descending_at_low_end(lam):
    """True if a real lambda_k heads for zero as it leaves the coarse grid at
    its lower end s2_low (|lambda_k| at the lowest node at most DIP_FRAC of
    its value at the next node): a zero crossing may lie below s2_low.  For
    n = 1 it does not count: such a zero crossing lies far below
    -zero_mode_tol, a positive discrete eigenvalue (zero_mode_census).  For
    n = 0, whose s2_low is the s2 below which a zero crossing is no longer
    resolved from s2 = 0, it counts as unresolved (negative_mode_census).  It
    never moves or adds a zero crossing."""
    for k in range(lam.shape[1]):
        lowest_two = np.abs(lam[:2, k])   # |lambda_k| at the two lowest nodes
        if np.all(np.isfinite(lowest_two)) and lowest_two[0] <= DIP_FRAC * lowest_two[1]:
            return True
    return False


def _crossing_in_interval(engine, n, k, lo, hi, lam_by_s2):
    """Step 3: brentq on the sorted lambda_k in the marked interval [lo, hi],
    whose ends have opposite signs -> (s2_z, None) for a mode, (None, None)
    for a complex lambda_k, (None, why) for a lambda_k that does not vanish at
    the located s2.  The located s2 is checked: lambda_k must be real there
    (|Im lambda_k| within its floor: the real part of a complex pair can pass
    through zero, but a complex eigenvalue is never zero) and must have
    collapsed, to its accuracy floor or to VERIFY_FRAC of its larger value at
    the ends of the interval (brentq stops when the interval is narrower than
    xtol, where a steep lambda_k is still slope x xtol).  s2_z is pinned no
    better than floor/|dlambda_k/ds2|."""
    def lam_k_at(s):
        """lambda_k at s2 = s (one solve, kept in lam_by_s2)."""
        return _lam_at_node(engine, n, s, lam_by_s2)[0][k]

    # the larger |lambda_k| at the two ends of the marked interval
    shoulder = max(abs(lam_k_at(lo)), abs(lam_k_at(hi)))
    # brentq stops at an interval 4 eps (float64) wide relative to s2: no level
    # in s2 units
    root_rtol = 4.0 * np.finfo(float).eps
    s2 = float(brentq(lam_k_at, lo, hi,
                      xtol=root_rtol * max(abs(lo), abs(hi)), rtol=root_rtol))
    lam, floor, imag, _ = _lam_at_node(engine, n, s2, lam_by_s2)
    if imag[k] > floor[k]:
        return None, None       # lambda_k is complex here: never zero, no mode
    if abs(lam[k]) <= max(floor[k], VERIFY_FRAC * shoulder):
        return s2, None
    return None, (f'a sign change of lambda_{k} in an interval around s2 = {s2:.6e}, but '
                  f'it did not collapse there (|lambda| = '
                  f'{abs(lam[k]):.2e}, against its accuracy floor '
                  f'{floor[k]:.2e} and {VERIFY_FRAC:g} x {shoulder:.2e} at '
                  f'the interval ends)')


def _locate(engine, n, a, b, expect, depth, lam_by_s2):
    """Steps 2 and 3 in the marked interval [a, b] -> (roots [(s2_z, k)],
    unresolved [(a, b, why)]), on its refined linear grid of N_f nodes,
        s2_m = a + m (b - a)/(N_f - 1),   m = 0, ..., N_f - 1.
    `expect` is the number of sign changes the grid above saw in [a, b], and
    `depth` counts the refinements.  The picture has settled when the refined
    grid shows as many sign changes and no approach to zero away from them:
    each interval with a sign change then holds one zero crossing, and brentq locates it.
    Otherwise (more sign changes, or an approach to zero without one) every
    marked interval is refined again, at most REFINE_MAX_ROUNDS times.  An
    approach to zero next to a sign change does not keep the picture from
    settling (a zero crossing always leaves its neighbor small), but that
    interval gets one refined look of its own, where a further pair can hide;
    a sign change inside it is located there, so every zero crossing is
    located once.  A lambda_k within its accuracy floor on the whole grid
    carries no information: it is masked and reported as unresolved (refining
    into round-off would find spurious zero crossings near a double zero)."""
    grid = np.linspace(float(a), float(b), REFINE_PTS)
    lam, floor, imag, _ = _lam_on_grid(engine, n, grid, lam_by_s2)
    unresolved, live = [], np.zeros(lam.shape[1], bool)
    for k in range(lam.shape[1]):
        if np.any(np.hypot(lam[:, k], imag[:, k]) > floor[:, k]):   # |lambda| above its floor
            live[k] = True
        else:
            unresolved.append((float(a), float(b), (
                f'eigenvalue lambda_{k} of C is at its accuracy floor '
                f'(<= {np.nanmax(floor[:, k]):.2e}) across this whole window: it '
                f'is zero to within the accuracy of C, with no sign change to '
                f'locate')))
    if not live.any():
        return [], unresolved
    lam = np.where(live, lam, np.nan)           # round-off lambda_k masked out
    sign_changes, dips = _sign_changes_and_dips(lam)
    sign_change_at = set(i for i, _ in sign_changes)
    next_to_sign_change = {j for j in dips if {j - 1, j + 1} & sign_change_at}
    roots = []
    if len(sign_changes) == expect and not (dips - next_to_sign_change):
        # settled: step 3 in every sign change
        for i, k in sign_changes:
            if i in next_to_sign_change:
                continue                        # located by the finer look below
            s2, why = _crossing_in_interval(engine, n, k, float(grid[i]),
                                           float(grid[i + 1]), lam_by_s2)
            if s2 is not None:
                roots.append((s2, k))
            elif why is not None:
                unresolved.append((float(grid[i]), float(grid[i + 1]), why))
        look_at = sorted(next_to_sign_change)    # one look beside a sign change
    elif depth >= REFINE_MAX_ROUNDS:
        return [], unresolved + [(float(a), float(b), (
            f'{REFINE_MAX_ROUNDS} rounds of refinement did not settle: '
            f'{len(sign_changes)} sign change(s) where the level above saw '
            f'{expect}, and {len(dips)} approach(es) to zero without one'))]
    else:
        look_at = sorted(sign_change_at | dips)  # the picture is still changing
    for i in look_at:
        r, u = _locate(engine, n, grid[i], grid[i + 1],
                       sum(1 for j, _ in sign_changes if j == i), depth + 1, lam_by_s2)
        roots += r
        unresolved += u
    return roots, unresolved


def census_sector(engine, n, grid):
    """The census of the partial wave n on its coarse s2-grid `grid` (step 1):
    every zero crossing s2_z of an eigenvalue lambda_k of C(n, s2), each one
    mode with omega^2 = -s2_z.  The lambda_k are followed one by one, so two
    of them vanishing at the same s2 give two entries with the same s2_z (two
    modes); modes_at_root counts the modes at each s2_z on its own.
    GUARD CENSUS: a non-finite lambda_k, or C needed at more than SOLVE_BUDGET
    s2 nodes.
    Returns (s2_roots, census_report): s2_roots the located s2_z in ascending
    order; census_report the dict
      'n_scan', 'N'           N_s and the number N of eigenvalues (printed)
      'max_abs_imag'          the largest |Im lambda_k| on the coarse grid
      'n_complex'             the number of (node, k) pairs, over all solved
                              nodes, at which lambda_k is complex
      'n_modes_at_root'       the number of modes at each s2_z
      'abs_det_C_at_root'     |det C| at each s2_z
      'unresolved'            (a, b, why) of every unresolved region
      'near_zero_at_low_end'  True when a lambda_k heads for zero at s2_low
      'n_solves'              the number of s2 nodes at which this census
                              solved C
    """
    grid = np.asarray(grid, float)
    lam_by_s2 = {}
    lam, floor, imag, _ = _lam_on_grid(engine, n, grid, lam_by_s2)
    sign_changes, dips = _sign_changes_and_dips(lam)
    roots, unresolved = [], []
    # step 2: every marked interval of the coarse grid is refined (_locate)
    for i in sorted(set(i for i, _ in sign_changes) | dips):
        r, u = _locate(engine, n, grid[i], grid[i + 1],
                       sum(1 for j, _ in sign_changes if j == i), 1, lam_by_s2)
        roots += r
        unresolved += u
    # every (s2_z, k) once (dict.fromkeys drops repeats), sorted by s2_z: a
    # lambda_k that is exactly 0.0 at a node is found from the intervals on both sides
    roots = sorted(dict.fromkeys(roots), key=lambda rk: rk[0])
    s2_roots = [s2 for s2, _ in roots]
    n_modes_at_root, abs_det_C_at_root = [], []
    for s2 in s2_roots:
        # the node s2_z is in the table already: its eigenvalues were
        # computed when the zero crossing was checked
        eigenvalue_re, accuracy_floor, eigenvalue_im, det_C = _lam_at_node(
            engine, n, s2, lam_by_s2)
        real_eigenvalues = np.where(eigenvalue_im <= accuracy_floor, eigenvalue_re, np.nan)
        n_modes_at_root.append(modes_at_root(real_eigenvalues, accuracy_floor))
        abs_det_C_at_root.append(abs(det_C))
    return s2_roots, dict(
        n_scan=len(grid), N=int(lam.shape[1]), max_abs_imag=float(np.max(imag)),
        n_modes_at_root=n_modes_at_root,
        abs_det_C_at_root=abs_det_C_at_root,
        unresolved=unresolved,
        near_zero_at_low_end=_descending_at_low_end(np.where(imag <= floor, lam, np.nan)),
        n_solves=len(lam_by_s2),
        n_complex=int(sum(np.count_nonzero(imag_node > floor_node)
                          for _, floor_node, imag_node, _ in lam_by_s2.values())))


# --------------------------------------------------------------------------- #
#  The stored census: the keys census_* of the bounce file                    #
# --------------------------------------------------------------------------- #
def stored_census(npz):
    """The census an open bounce npz (or its dict) holds, as census_from_stored
    returns it, or None when one of its keys census_* is missing (a bounce
    file without a mode census)."""
    try:
        return census_from_stored(npz)
    except KeyError:
        return None


def census_from_stored(b):
    """The keys census_* of a bounce file (an open npz or its dict) as the
    census dict that bounce_census returns, under the same key names and
    types.  A missing key raises KeyError."""
    return dict(
        census_accept=bool(np.asarray(b['census_accept'])),
        census_n0_s2=np.atleast_1d(np.asarray(b['census_n0_s2'], float)),
        census_n1_s2=np.atleast_1d(np.asarray(b['census_n1_s2'], float)),
        census_n0_modes=np.atleast_1d(np.asarray(b['census_n0_modes'], int)),
        census_n1_modes=np.atleast_1d(np.asarray(b['census_n1_modes'], int)),
        census_n0_resid=float(b['census_n0_resid']),
        census_n1_resid=float(b['census_n1_resid']),
        census_n0_unresolved=int(np.asarray(b['census_n0_unresolved'])),
        census_n1_unresolved=int(np.asarray(b['census_n1_unresolved'])),
        census_s2_z=float(b['census_s2_z']),
        census_zero_mode_tol=float(b['census_zero_mode_tol']),
        census_zero_mode_trust=float(b['census_zero_mode_trust']),
    )


# --------------------------------------------------------------------------- #
#  Reporting: the lines of the dangerous modes, and the gate after the census #
# --------------------------------------------------------------------------- #
def _shared_note(n_modes):
    """The note for a zero crossing shared by n_modes > 1 modes."""
    if int(n_modes) <= 1:
        return ''
    return f"  [one of {int(n_modes)} modes at this same s2, degenerate]"


def dangerous_n1_mask(s2_roots, s2_z, zero_mode_tol):
    """Which zero crossings of the partial wave n = 1 are dangerous, the rule
    of census_accept and of the gate's report:
      s2 >= -zero_mode_tol (omega^2 <= zero_mode_tol): the zero mode, a
          further zero mode or a negative eigenvalue; its contribution
          4/(omega^2 + s2) has its pole on the s2 integration path
          0 <= s2 <= s2_max, or within zero_mode_tol of its end s2 = 0:
          dangerous;
      s2 < -zero_mode_tol: a positive discrete eigenvalue below the threshold
          of the continuous spectrum, 0 < omega^2 < m_min^2; its pole lies at
          s2 = -omega^2 < 0, off the path, and needs no subtraction: not
          dangerous.
    The zero mode s2_z (the zero crossing nearest s2 = 0) is always
    dangerous, wherever the bounce error has moved it."""
    roots = np.asarray(s2_roots, float)
    return (roots >= -float(zero_mode_tol)) | (roots == float(s2_z))


def n1_crossing_labels(s2_roots, s2_z, zero_mode_tol):
    """The label of every zero crossing of n = 1 in the lines of the census,
    in the words of the gate's report and by the rule of dangerous_n1_mask:
    the zero mode (one entry, the zero crossing nearest s2 = 0, chosen by its
    place in the list, so that a second zero crossing at the same s2 is
    labeled as the further mode it is), a negative eigenvalue, a further zero
    mode, or a positive discrete eigenvalue (not dangerous)."""
    roots = np.atleast_1d(np.asarray(s2_roots, float))
    dangerous = dangerous_n1_mask(roots, s2_z, zero_mode_tol)
    i_zero_mode = int(np.argmin(np.abs(roots)))
    labels = []
    for i, s2v in enumerate(roots):
        if i == i_zero_mode:
            labels.append('the zero mode (omega^2 = 0 for the exact bounce, '
                          'moved by the bounce error)')
        elif not dangerous[i]:
            labels.append('a positive discrete eigenvalue (not dangerous)')
        elif s2v > zero_mode_tol:
            labels.append('a negative eigenvalue (degeneracy (n+1)^2 = 4)')
        else:
            labels.append('a further zero mode')
    return labels


def dangerous_mode_lines(census):
    """The dangerous mode eigenvalues omega^2 = -s2_z of a census dict
    (bounce_census, stored_census), one text line each -> (negative, other).
    negative: every negative eigenvalue -- each zero crossing of the partial
    wave n = 0 (its coarse s2-grid lies at s2 > 0) and each further zero
    crossing of n = 1 above the zero-mode level (s2_z > zero_mode_tol), one
    line with the degeneracy (n+1)^2 = 4.  other: the zero mode eigenvalue of
    n = 1 (the zero crossing nearest s2 = 0, also when |s2_z| >
    zero_mode_tol), a further zero crossing of n = 1 within the zero-mode
    level, and the regions in which an eigenvalue of C came close to zero and
    no zero crossing could be located.  A positive discrete eigenvalue of
    n = 1 is not dangerous and not listed (dangerous_n1_mask)."""
    negative = [f"    n = 0: negative eigenvalue omega^2 = {-s2_z:+.6e}"
                + _shared_note(n_modes)
                for s2_z, n_modes in zip(census['census_n0_s2'],
                                         census['census_n0_modes'])]
    other = []
    n1_s2, zero_mode_tol = census['census_n1_s2'], census['census_zero_mode_tol']
    n1_dangerous = dangerous_n1_mask(n1_s2, census['census_s2_z'], zero_mode_tol)
    # the zero mode is named by its index, so a second zero crossing at the
    # same s2 is listed as the further zero mode it is
    i_zero_mode = int(np.argmin(np.abs(n1_s2)))
    for i, (s2_z, n_modes) in enumerate(zip(n1_s2, census['census_n1_modes'])):
        if not n1_dangerous[i]:
            continue
        shared = _shared_note(n_modes)
        if i == i_zero_mode:
            other.append(f"    n = 1: zero mode eigenvalue omega^2 = "
                         f"{-s2_z:+.6e}" + shared
                         + ("" if abs(s2_z) <= zero_mode_tol else
                            f"  (not zero within the zero-mode level "
                            f"{zero_mode_tol:.1e}: the exact value is 0, so "
                            f"the offset is numerical, most likely from the "
                            f"bounce; compare a run with a tighter tolerance "
                            f"of its boundary-value solve, "
                            f"VGENERAL_PHI_POLISH_TOL, in a new --data-dir)"))
        elif s2_z > zero_mode_tol:
            negative.append(f"    n = 1: negative eigenvalue omega^2 = "
                            f"{-s2_z:+.6e}  (degeneracy (n+1)^2 = 4)" + shared)
        else:
            other.append(f"    n = 1: a further zero mode eigenvalue omega^2 = "
                         f"{-s2_z:+.6e}" + shared)
    for n in (0, 1):
        n_unresolved = int(census[f'census_n{n}_unresolved'])
        if n_unresolved:
            other.append(f"    n = {n}: {n_unresolved} region(s) in which an "
                         f"eigenvalue of C came close to zero and no zero "
                         f"crossing could be located: a further mode may be "
                         f"hidden there")
    return negative, other


def assert_one_negative_eigenvalue(census, pair_name, decoupled):
    """The gate after the mode census of the bounce `pair_name`, on its census
    dict (stored_census of the bounce file).  The computation continues only
    with the accepted census (census_accept, the rule of
    bounce_vgeneral_phi_v2.bounce_census): exactly one negative eigenvalue,
    in the partial wave n = 0, and in n = 1 the zero mode eigenvalue alone,
    not below -zero_mode_tol.
    Every other census stops the run.  With more than one negative eigenvalue
    found, the message gives their number and each omega^2 with its partial
    wave n; otherwise it lists what kept the census from confirming the one
    negative eigenvalue (a zero crossing shared by two modes, a further zero
    mode, a zero mode eigenvalue below -zero_mode_tol, an unresolved
    region).  `decoupled` (potential.is_decoupled) adds,
    when the census holds more than one negative eigenvalue of n = 0 (each
    zero crossing counted with its modes), the hint for a potential without a
    monomial of two different fields."""
    if census['census_accept']:
        print(f"[CENSUS {pair_name}] exactly one negative eigenvalue, omega^2 = "
              f"{-census['census_n0_s2'][0]:+.6e} (partial wave n = 0), and "
              f"the zero mode eigenvalue omega^2 = {-census['census_s2_z']:+.3e} "
              f"(n = 1): the computation continues.")
        return
    negative, other = dangerous_mode_lines(census)
    if len(negative) > 1:
        headline = (f"the bounce {pair_name} has more than one negative "
                    f"eigenvalue: {len(negative)} found")
    else:
        headline = (f"the mode census of the bounce {pair_name} could not "
                    f"confirm exactly one negative eigenvalue and one zero "
                    f"mode eigenvalue")
    raise SystemExit(
        f"[ABORT NEGATIVE-EIGENVALUES {pair_name}] {headline} in the partial "
        f"waves n = 0 and n = 1 (n >= 2 is not searched):\n"
        + '\n'.join(negative + other) + "\n"
        "The computation of lnD_ren is written for a bounce with exactly one "
        "negative eigenvalue\nomega^2_{0,0} (partial wave n = 0) and the zero "
        "mode eigenvalue omega^2_{1,0} (n = 1, four zero\nmodes): their "
        "contributions 1/(omega^2_{0,0} + s2) and 4/(omega^2_{1,0} + s2) are "
        "subtracted from\nthe traced Green's function under the s2 integral.  "
        "Every further eigenvalue omega^2 <= 0 is one\nmore pole at "
        "s2 = -omega^2 on the integration path 0 <= s2 <= s2_max, which is "
        "not subtracted;\nand a bounce with more than one negative eigenvalue "
        "is not a tunneling event.  Stage 0 computes\nfor a pair of vacua only "
        "the bounce that the path deformation reaches from the straight line\n"
        "between them; the same pair can have another bounce, along another "
        "path, with one negative\neigenvalue.  Choose another pair of vacua."
        + ("\nThis potential is decoupled (no monomial holds two different "
           "fields): a bounce in which\nseveral fields tunnel has one "
           "negative eigenvalue for each of them.  Choose two vacua that\n"
           "differ in one field only."
           if decoupled and int(np.sum(census['census_n0_modes'])) > 1 else ""))


# --------------------------------------------------------------------------- #
#  The coarse s2-grids and the census of the waves n = 0 and n = 1            #
# --------------------------------------------------------------------------- #
CENSUS_SCAN_PTS = 65        # N_s, the nodes of the coarse s2-grid
S2_CEILING_MARGIN = 1.1     # 1 + eps in s2_high: the minimum over r of
                            # lambda_min(H'(phi_b(r))) is taken on the radial
                            # grid only
CONTINUUM_MARGIN = 0.9      # c in the lower end of the n = 1 grid,
                            # s2_low = -min(s2_high, c m_min^2)
# the two zero-mode levels (zero_mode_levels), fractions of |s2_low| of the
# n = 1 grid: zero_mode_tol = ZERO_MODE_TOL_FRAC |s2_low|, zero_mode_trust =
# ZERO_MODE_TRUST_FRAC |s2_low|
ZERO_MODE_TOL_FRAC = 1e-3
ZERO_MODE_TRUST_FRAC = 1e-8


def variational_s2_ceiling(U_int_matrix, m2):
    """s2_high = (1 + eps) |lam_min|, the upper end of the coarse s2-grids of
    n = 0 and n = 1, with lam_min = min_r lambda_min(H'(phi_b(r))) the most
    negative eigenvalue of the Hessian along the bounce,
    H'(phi_b(r)) = U_int(r) + diag(m_i^2), over the radial grid, and
    1 + eps = S2_CEILING_MARGIN.  No zero crossing lies above it: in
        M(r, n, s2 = 0) = -d^2/dr^2 - (3/r) d/dr + n(n+2)/r^2 + H'(phi_b(r))
    the first three terms are >= 0, so every eigenvalue omega^2 of the wave n
    is >= lam_min, and s2_z = -omega^2 <= -lam_min.
    GUARD EIG-WINDOW: lam_min >= 0 (no negative eigenvalue: not a bounce)."""
    H_b_matrix = np.asarray(U_int_matrix, float) + np.diag(np.asarray(m2, float))
    lam_min = float(np.linalg.eigvalsh(H_b_matrix).min())
    if lam_min >= 0.0:
        raise RuntimeError(
            f'[ABORT EIG-WINDOW] the Hessian along this profile is positive '
            f'semidefinite at every radius (min over r of its smallest '
            f'eigenvalue = {lam_min:+.6e} >= 0), so the fluctuation operator '
            f'has no negative eigenvalue and det C no zero crossing at '
            f's2 > 0.  This profile is not a bounce.')
    return float(S2_CEILING_MARGIN * abs(lam_min))


def negative_mode_window(engine, U_int_matrix, m2):
    """The ends (s2_low, s2_high) of the coarse s2-grid of n = 0: s2_high from
    variational_s2_ceiling, and s2_low = f_0 s2_high with f_0 the accuracy
    floor of the eigenvalue of C(n = 0, s2 = 0) nearest zero: where the
    geometric grid starts (not an error estimate of s2_z).
    GUARD EIG-WINDOW: s2_low >= s2_high."""
    s2_high = variational_s2_ceiling(U_int_matrix, m2)
    _, lam_C, floor = constant_wronskian_and_floor(engine, 0, 0.0)
    s2_low = floor[np.argmin(np.abs(lam_C))] * s2_high
    if s2_low >= s2_high:
        raise RuntimeError(
            f'[ABORT EIG-WINDOW] the coarse s2-grid of n = 0 is empty: its '
            f'lower end s2_low = {s2_low:.6e} is at or above its upper end '
            f's2_high = {s2_high:.6e}.  Inspect the bounce (radial range, '
            f'grid) before reading any census from it.  ' + MASS_HIERARCHY_MSG)
    return s2_low, s2_high


def zero_mode_s2_low(s2_high, m_min2):
    """s2_low = -min(s2_high, c m_min^2) with c = CONTINUUM_MARGIN, the lower
    end of the coarse s2-grid of n = 1: short of the threshold of the
    continuous spectrum, s2 = -m_min^2 (there kappa_i = sqrt(m_i^2 + s2) of
    the lightest field component vanishes)."""
    return -min(s2_high, CONTINUUM_MARGIN * m_min2)


def zero_mode_levels(s2_high, m_min2):
    """The two zero-mode levels of a bounce, (zero_mode_tol, zero_mode_trust)
    = (ZERO_MODE_TOL_FRAC, ZERO_MODE_TRUST_FRAC) x |s2_low|, with
    s2_low = -min(s2_high, c m_min^2) the lower end of the n = 1 grid: the
    part of the range 0 < omega^2 < m_min^2 of the positive discrete
    eigenvalues that the grid covers.  An eigenvalue with |omega^2| <=
    zero_mode_tol is zero within the zero-mode level (dangerous_n1_mask, the
    zero-mode test of n = 0); below zero_mode_trust the zero mode eigenvalue
    counts as converged.  Both scale with |s2_low|, so they are the same
    fraction of that range for every potential."""
    s2_low = zero_mode_s2_low(s2_high, m_min2)             # < 0
    return ZERO_MODE_TOL_FRAC * abs(s2_low), ZERO_MODE_TRUST_FRAC * abs(s2_low)


def _print_census_lines(n, s2_roots, n_modes_at_root, census_report, s2_low,
                        labels):
    """The lines of the census of the wave n: one per located zero crossing
    (with its entry of `labels`), one per unresolved region, the low-end flag
    (s2_low = the lower end of the coarse grid) and the summary of the scan."""
    for i, (s2_root, n_modes, label) in enumerate(zip(s2_roots, n_modes_at_root,
                                                      labels)):
        print(f"    zero crossing {i+1}: s2_z = {s2_root:+.10e}  "
              f"omega^2 = {-s2_root:+.10e}  "
              + (f"(one of {n_modes} modes at this s2)" if n_modes > 1 else "(1 mode)")
              + f" -- {label}")
    for a, b, why in census_report['unresolved']:
        print(f"    [UNRESOLVED n={n}] s2 = [{a:.10g}, {b:.10g}]: {why}; "
              f"never counted as a mode, and the census is not accepted if a "
              f"negative eigenvalue or a zero mode could hide here (n = 0: "
              f"every region; n = 1: a region reaching s2 >= -zero_mode_tol)")
    if census_report['near_zero_at_low_end']:
        print(f"    [UNRESOLVED n={n}] an eigenvalue of C is still heading "
              f"for zero at the lower end s2_low = {s2_low:.6e} of the coarse "
              f"s2-grid: a zero crossing may lie below it"
              + (" (counted as unresolved)" if n == 0 else
                 " (below -zero_mode_tol: at most a positive discrete "
                 "eigenvalue, not counted)"))
    print(f"    census: {census_report['n_scan']} nodes of the coarse grid, "
          f"{census_report['N']} eigenvalues of C, "
          f"{census_report['n_solves']} s2 nodes solved, "
          f"{len(census_report['unresolved'])} unresolved region(s), "
          f"max |Im lambda| {census_report['max_abs_imag']:.2e}"
          + (f"; {census_report['n_complex']} complex eigenvalue "
             f"sample(s) (real parts followed, no zero there)"
             if census_report['n_complex'] else ""))


def negative_mode_census(engine, s2_low, s2_high, zero_mode_tol):
    """The census of the partial wave n = 0 on its geometric coarse s2-grid
        s2_j = s2_low q^j,   j = 0, ..., N_s - 1,
        q    = (s2_high/s2_low)^(1/(N_s - 1))
    (negative_mode_window): every zero crossing s2_z > 0, a negative
    eigenvalue omega^2 = -s2_z.  Returns (s2_roots, n_modes_at_root,
    crossing_resid, n_unresolved), stored by bounce_census as census_n0_*
    (crossing_resid = |det C| at the first s2_z); the gate decides.
    The grid starts at s2_low > 0 and cannot see an eigenvalue omega^2 = 0 of
    this wave: a bounce that breaks a continuous symmetry of the potential
    (its rotated copies are bounces of the same action), or a potential at
    which a second eigenvalue of n = 0 changes sign.  The zero-mode test
    after the scan looks for it: an eigenvalue of C that changes sign between
    s2 = -zero_mode_tol (the zero-mode level of zero_mode_levels) and s2_low
    is a mode with -s2_low <= omega^2 <= zero_mode_tol, counted as
    unresolved.
    GUARD COLEMAN-N0: no zero crossing on the grid (not a bounce, or a census
    left unresolved)."""
    s2_roots, census_report = census_sector(
        engine, 0, np.geomspace(s2_low, s2_high, CENSUS_SCAN_PTS))
    if not s2_roots:
        raise RuntimeError(
            f'[ABORT COLEMAN-N0] no eigenvalue of C(n = 0, s2) has a zero '
            f'crossing on the coarse s2-grid [{s2_low:.6e}, {s2_high:.6e}] '
            f'(s2_high the variational ceiling, s2_low = f_0 s2_high): '
            + ('no negative eigenvalue, so this profile is not a bounce.'
               if not census_report['unresolved'] else
               f'UNRESOLVED, not a verdict -- '
               f'{len(census_report["unresolved"])} region(s) left '
               f'unsettled.  ' + MASS_HIERARCHY_MSG))
    n_modes_at_root = census_report['n_modes_at_root']
    shared = [m for m in n_modes_at_root if m > 1]
    if len(s2_roots) == 1 and not shared:
        print(f"[COLEMAN-N0] 1 zero crossing on the coarse s2-grid "
              f"[{s2_low:.6e}, {s2_high:.6e}]: one negative eigenvalue")
    else:
        print(f"[COLEMAN-N0] {len(s2_roots)} zero crossing(s) on the coarse "
              f"s2-grid [{s2_low:.6e}, {s2_high:.6e}]"
              + (f", {len(shared)} of them at the same s2 as another mode"
                 if shared else "")
              + ": more than one negative eigenvalue")
    _print_census_lines(0, s2_roots, n_modes_at_root, census_report, s2_low,
                        ['a negative eigenvalue'] * len(s2_roots))
    # the zero-mode test: the sign test lambda_k(s2_a) lambda_k(s2_b) <= 0
    # across s2 = 0, from s2_a = -zero_mode_tol (zero_mode_levels) to
    # s2_b = s2_low; a sign change is an eigenvalue of n = 0 with
    # -s2_low <= omega^2 <= zero_mode_tol, zero within the zero-mode level
    lam_below_zero = np.sort(
        constant_wronskian_and_floor(engine, 0, -zero_mode_tol)[1].real)
    lam_low_end = np.sort(constant_wronskian_and_floor(engine, 0, s2_low)[1].real)
    n_zero_modes = int(np.count_nonzero(lam_below_zero * lam_low_end <= 0.0))
    if n_zero_modes:
        print(f"    [UNRESOLVED n=0] {n_zero_modes} eigenvalue(s) of C change "
              f"sign between s2 = {-zero_mode_tol:.4e} and s2_low = "
              f"{s2_low:.6e}: an eigenvalue omega^2 = 0 of the partial wave "
              f"n = 0 within the zero-mode level (a bounce that breaks a "
              f"continuous symmetry of the potential, or a potential at which "
              f"a second negative eigenvalue appears); counted as unresolved, "
              f"so the census is not accepted")
    n_unresolved = (len(census_report['unresolved'])
                    + int(bool(census_report['near_zero_at_low_end']))
                    + n_zero_modes)
    # |det C| at the first located s2_z, the one negative eigenvalue of an
    # accepted census (stored as census_n0_resid)
    crossing_resid = census_report['abs_det_C_at_root'][0]
    return s2_roots, n_modes_at_root, crossing_resid, n_unresolved


def zero_mode_census(engine, s2_high, zero_mode_tol):
    """The census of the partial wave n = 1 on its linear coarse s2-grid
        s2_j = s2_low + j (s2_high - s2_low)/(N_s - 1),   j = 0, ..., N_s - 1,
    s2_low = -min(s2_high, c m_min^2) (zero_mode_s2_low), s2_high from the
    caller (variational_s2_ceiling).  The grid lies around s2 = 0 because the
    zero mode (omega^2 = 0 for the exact bounce) lands numerically on either
    side; the zero mode is the zero crossing s2_z nearest s2 = 0.
    zero_mode_tol (zero_mode_levels) labels the zero crossings
    (dangerous_n1_mask) and decides which unresolved regions count.  Returns
    (s2_z, s2_roots, n_modes_at_root, crossing_resid, n_unresolved), stored
    by bounce_census as census_s2_z, census_n1_* (crossing_resid = |det C| at
    s2_z).  GUARD COLEMAN-N1: no zero crossing (no zero mode: not a bounce,
    or a census left unresolved)."""
    m_min2 = float(np.min(engine.m2))
    s2_low = zero_mode_s2_low(s2_high, m_min2)
    print(f"[EIG-WINDOW] n = 1: linear coarse s2-grid [{s2_low:.6e}, "
          f"{s2_high:.6e}] around s2 = 0 (the threshold of the continuous "
          f"spectrum is s2 = -min_i m_i^2 = {-m_min2:.6e})")
    s2_roots, census_report = census_sector(
        engine, 1, np.linspace(s2_low, s2_high, CENSUS_SCAN_PTS))
    if not s2_roots:
        raise RuntimeError(
            f'[ABORT COLEMAN-N1] no eigenvalue of C(n = 1, s2) has a zero '
            f'crossing on the coarse s2-grid [{s2_low:.6e}, {s2_high:.6e}] '
            f'around s2 = 0: '
            + ('no zero mode, so this profile is not a bounce of this '
               'potential (a bounce has four zero modes in n = 1, at '
               's2_z = 0).'
               if not census_report['unresolved'] else
               f'UNRESOLVED, not a verdict -- '
               f'{len(census_report["unresolved"])} region(s) left '
               f'unsettled.  ' + MASS_HIERARCHY_MSG))
    i_zero_mode = int(np.argmin([abs(s2_root) for s2_root in s2_roots]))
    s2_z = s2_roots[i_zero_mode]
    if len(s2_roots) == 1:
        print(f"[COLEMAN-N1] 1 zero crossing on [{s2_low:.6e}, "
              f"{s2_high:.6e}]: the zero mode, s2_z = {s2_z:.3e} (four zero "
              f"modes, (n+1)^2 = 4)")
    else:
        print(f"[COLEMAN-N1] {len(s2_roots)} zero crossings on "
              f"[{s2_low:.6e}, {s2_high:.6e}]; the zero mode is the one "
              f"nearest s2 = 0, s2_z = {s2_z:.3e}; the gate decides about the "
              f"others")
    n_modes_at_root = census_report['n_modes_at_root']

    _print_census_lines(1, s2_roots, n_modes_at_root, census_report, s2_low,
                        n1_crossing_labels(s2_roots, s2_z, zero_mode_tol))
    # an unresolved region counts only if it reaches s2 >= -zero_mode_tol,
    # where a dangerous eigenvalue could hide (dangerous_n1_mask); below that
    # it could hide only a positive discrete eigenvalue.  For the same reason
    # the low-end flag does not count: s2_low = -min(s2_high, c m_min^2) lies
    # 1/ZERO_MODE_TOL_FRAC times farther below zero than -zero_mode_tol
    # (zero_mode_levels).
    n_unresolved = sum(1 for a, b, why in census_report['unresolved']
                       if b >= -zero_mode_tol)
    n_below = len(census_report['unresolved']) - n_unresolved
    if n_below:
        print(f"    {n_below} unresolved n = 1 region(s) lie entirely below "
              f"s2 = -zero_mode_tol = {-zero_mode_tol:.4e}: they could only "
              f"hide a positive discrete eigenvalue and do not count")
    # |det C| at the zero mode s2_z (stored as census_n1_resid)
    crossing_resid = census_report['abs_det_C_at_root'][i_zero_mode]
    return s2_z, s2_roots, n_modes_at_root, crossing_resid, n_unresolved
