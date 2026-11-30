#!/usr/bin/env python3
"""greens_function_vgeneral_phi_v2.py -- the h-ODE engine.  For one partial
wave n and one spectral parameter s2 it computes, on the bounce, the
h-basisfunctions of the - and the + branch, the constant Wronskian C, the
matrix G_matrix of the coincident Green's function with its Born orders in
the interaction Hessian U_int, and the partial traces of these orders (traced
over the field components, the radius and the (n+1)^2 copies of the wave n),
among them G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2), the integrand
of the s2 integral of lnD_ren.  Run as a program it is the band worker of
stage 1 (the band: the partial waves n = 2..n_max at 0 < s2 <= s2_max); as a
library (the class GreensFunction) it serves stages 0, 0a, 0b, 2a, 2b and the
add-on.  N = the number of fields; every matrix is N x N.

THE STEPS, in the order of the code (nu = n + 1, kappa_i = sqrt(m_i^2 + s2);
arrays [field component i, basisfunction a]; a, b stand for alpha, beta)
1. _first_order_system, solve_on_grid: the two fundamental matrices of the
   partial wave n on the bounce, the solutions of M(r, n, s2) phi^pm = 0 (M
   the radial fluctuation operator),
       phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
       B^-_i(r) = I_nu(kappa_i r)/r,   B^+_i(r) = K_nu(kappa_i r)/r,
   with the free modefunctions B^pm_i.  Solved are the h-basisfunctions of
   the - branch (regular at r = 0, integrated outwards from r_start, a radius
   slightly above r = 0) and of the + branch (decaying, integrated inwards
   from r_max, the radial grid endpoint of the bounce; beyond r_max the
   engine takes U_int = 0), with their Born orders h1, h2, h_geq3 in U_int.
   For one point (n, s2) and one basisfunction a these form one linear
   first-order system dY/dr = A(r) Y + S(r) of 8 N unknowns.
   One LSODA call per branch solves the systems of all N basisfunctions a of
   many points together (the waves n of an s2 slice of the band; one wave at
   the new s2 nodes of a grid of the mode census or of a sector).  U_int
   couples only the field components i within one system, never one system
   to another: solved together they advance with common steps, as short as
   the most demanding system needs, and every unknown meets the same
   tolerance as in a solve of its point alone (solve_on_grid).  The numbers
   of a point therefore agree with those of such a solve within the accuracy
   of the solve; the gain is run time, because every step serves all points.
2. h_minus_matrix_inf: the constant Wronskian C = 1 + h^-(inf), from the
   value and the slope of the - branch at r_max.
3. branch_objects: the matrix G_matrix of the coincident Green's function,
       [G_n(r, r, s2)]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2 [G_matrix(r)]_ij,
   and its parts G_matrix_born_order_1, G_matrix_born_order_2,
   G_matrix_geq3 of Born order 1, 2 and >= 3 in U_int.
4. G_partial_traces: the partial traces of these parts,
   G_partial_trace_n_born_order_1 (the traced tadpole),
   G_partial_trace_n_born_order_2 (the traced third subtractionwave) and
   G_partial_trace_n_geq3, and det C.  Of these only G_partial_trace_n_geq3
   enters lnD_ren; the MSbar finite parts of the two subtracted Born orders,
   A1_fin and -A2_fin/2, come from stages 5 and 6.
5. state_minus_r_max: the - branch at r_max alone, from which the mode
   census builds C.

READS   as the band worker the bounce file --bounce-npz (default
        $VGENERAL_PHI_BOUNCE_NPZ, which the band driver sets for its
        workers); from it, through load_background, the radial grid R,
        U_int_matrix on it and the squared masses m2 = m_i^2 at the false
        vacuum.  A library caller passes these three arrays to
        GreensFunction(R, U_int_matrix, m2).
WRITES  as the band worker one slice per s2 of --s2-list,
        residual_band_<tag>_s2<v><suffix>.npz (<v> = band_s2_text(s2) with 'p'
        for '.', <suffix> = --file-suffix): n_values, s2 and, for the waves
        --n-min..--n-max, the partial traces G_partial_trace_n_minus_fv,
        G_partial_trace_n_born_order_1, G_partial_trace_n_born_order_2,
        G_partial_trace_n_geq3; in a slice without suffix also the partial
        traces of the waves n = 0, 1 (G_partial_trace_n0_minus_fv,
        G_partial_trace_n1_minus_fv for the figures; G_partial_trace_n0_geq3,
        G_partial_trace_n1_geq3 for the SECTOR-CUTOFF watcher of the band
        driver); and the stamps m2, rtol, atol, bounce_sha, potential_id,
        code_version, which read_band_tables compares when it reads the
        slices.

GUARDS  each stops the run with [ABORT <NAME>]; none enters lnD_ren
    BESSEL-RATIO    |ln(B_j/B_i)| of a K_ij exceeds BESSEL_LOG_RATIO_MAX at
                    r_max, close to the overflow of exp() (_first_order_system)
    RADIAL-GRID     the radial grid of the partial traces would need more than
                    RADIAL_POINTS_MAX points (_radial_grid)
    RADIAL-WINDOW   a solve on a radial grid that does not run from r_start to
                    r_max (solve_on_grid)
    H-ODE-SOLVE     LSODA reports a failed solve (solve_on_grid)
    BORN-SPLIT      h differs from h1 + h2 + h_geq3 (_check_born_split)
    MATRIX-SPLIT    float64 has lost the digits of the Born orders of G_matrix
                    (G_partial_traces)
    BAND-EIG        det C <= 0 in a wave n >= 2 of the band (_run_slice)
"""
import argparse
import os
import sys
import time
import numpy as np
from scipy.integrate import odeint
from scipy.interpolate import CubicSpline

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# the Bessel functions I_nu, K_nu of the free modefunctions
from fv_analytic_toolbox_vgeneral_phi_v2 import (IK_prod_fv,
                                                 dlogI_and_logI, dlogK_and_logK)
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              band_s2_text, bounce_fingerprint,
                                              coupled_pairs_matrix, load_background,
                                              parse_standard_cli, potential_id,
                                              radius_first, VGENERAL_PHI_ENGINE_VERSION)

# GUARD BESSEL-RATIO (_first_order_system): the largest |ln(B_j/B_i)| that the
# coupling K_ij = [U_int]_ij B_j/B_i may hold, a margin below
# ln(largest float64) = 709.78, where exp() overflows
BESSEL_LOG_RATIO_MAX = 500.0

# LSODA's tolerances of every h-ODE solve, the same in every stage: the error
# it allows per step in an entry y_k of the state is LSODA_RTOL |y_k| + LSODA_ATOL
LSODA_RTOL = 1e-11
LSODA_ATOL = 1e-13

# GUARD BORN-SPLIT (_check_born_split): the largest |h - (h1 + h2 + h_geq3)|
# allowed in an entry of h, relative to the size of that entry
BORN_SPLIT_TOL = 1e-8

# GUARD MATRIX-SPLIT (G_partial_traces): the largest difference allowed between
# G_partial_trace_n_minus_fv traced from G_matrix - 1 and the sum
#     G_partial_trace_n_born_order_1 + G_partial_trace_n_born_order_2 + G_partial_trace_n_geq3,
# relative to the sum of their absolute values
MATRIX_SPLIT_TOL = 1e-6

# LSODA's largest step in units of 1/m_max, the shortest decay length of the
# false vacuum (m_max^2 = the largest m_i^2).  Where U_int is nearly zero on
# both sides of the bubble wall (the Hessian at the true vacuum equals the one
# at the false vacuum), LSODA's error control alone lets the steps grow until
# one of them jumps over the wall.  The bounce approaches a vacuum like
# exp(-m r), so U_int rises towards the wall over lengths of 1/m: steps of at
# most this fraction of 1/m_max land on that rise.
LSODA_MAX_STEP_PER_FV_LENGTH = 0.5

# The number of steps LSODA may take between two output radii before it stops
# (the solve of the mode census has only the two output radii r_start, r_max)
LSODA_MAX_STEPS = 1000000

# The radial grid of the partial traces (_radial_grid): RADIAL_POINTS_PER_INV_KAPPA
# points per length 1/kappa_max, the shortest length of the free
# modefunctions (kappa_max = the largest kappa_i), but at least
# RADIAL_POINTS_MIN and at most RADIAL_POINTS_MAX points (GUARD RADIAL-GRID)
RADIAL_POINTS_MIN = 4000
RADIAL_POINTS_PER_INV_KAPPA = 25
RADIAL_POINTS_MAX = 60000

# The most numbers one LSODA call of G_partial_traces may return, radii x points
# x 8 N^2 (1.5e7 numbers of float64 are 120 MB), unless it solves a single
# point: a call with more points (n, s2) is split into halves, so that the
# memory of a call stays bounded however many waves or s2 nodes it is given
LSODA_OUTPUT_MAX = 1.5e7


# ---------------------------------------------------------------------------
class GreensFunction:
    """The h-ODE engine of one bounce.  R: the radial grid of the bounce,
    shape (nR,); U_int_matrix: the interaction Hessian on it, shape (nR, N, N),
        [U_int(r)]_ij = [H'(phi_b(r))]_ij - m_i^2 delta_ij;
    m2: the squared masses m_i^2 at the false vacuum, shape (N,).  Coupled and
    decoupled fields are solved by the same N x N system."""

    def __init__(self, R, U_int_matrix, m2):
        R = np.asarray(R, float)
        # r_max: the radial grid endpoint of the bounce, where the + branch starts
        self.r_max = float(R[-1])
        # r_start: the radius slightly above r = 0 where the - branch starts,
        # half the first step of the radial grid
        self.r_start = 0.5 * R[1]
        self.m2 = np.asarray(m2, float)
        self.N = int(self.m2.size)                  # the number of fields
        # LSODA's largest step
        self.max_step = LSODA_MAX_STEP_PER_FV_LENGTH / np.sqrt(self.m2.max())
        U_int_matrix = np.asarray(U_int_matrix, float)
        if not np.all(np.isfinite(U_int_matrix)):
            raise RuntimeError(
                '[ABORT] non-finite entries in U_int, the interaction Hessian '
                'along the bounce: the bounce file is corrupt.')
        N = self.N
        # same_block_matrix[i, j]: U_int couples the field components i and j, directly
        # or through other components (1-2 and 2-3 coupled put 1, 2 and 3 into
        # one block).  coupled_pairs_matrix marks the pairs whose entry of U_int is
        # above round-off; the N-th power of that table, with 1 on its
        # diagonal, is nonzero exactly for the pairs of one block.
        coupled_matrix = coupled_pairs_matrix(U_int_matrix)
        self.same_block_matrix = np.linalg.matrix_power(
            (coupled_matrix | np.eye(N, dtype=bool)).astype(float), N) > 0
        self.rtol, self.atol = LSODA_RTOL, LSODA_ATOL
        # U_int(r) between the points of the radial grid: a cubic spline
        # through each of the N^2 entries of U_int (extrapolate=False: no
        # value outside R[0] <= r <= r_max)
        self._U_int_matrix_spline = CubicSpline(R, U_int_matrix.reshape(len(R), N * N),
                                                extrapolate=False)

    def kappa(self, s2):
        """kappa_i = sqrt(m_i^2 + s2), shape (N,) for one s2 and
        (n_points, N) for an array of s2, one row per point."""
        return np.sqrt(self.m2 + np.asarray(s2, float)[..., None])

    def U_int_matrix_at(self, r):
        """[U_int(r)]_ij, shape (N, N), from the cubic spline through the
        radial grid of the bounce; R[0] <= r <= r_max."""
        return self._U_int_matrix_spline(r).reshape(self.N, self.N)

    # -- the first-order system of the h-ODE ----------------------------------
    def _first_order_system(self, branch, nu, kappa_i):
        """The first-order form dY/dr = A(r) Y + S(r) of the h-ODE of one
        branch ('-' or '+'; B_i = B^pm_i),
            d^2h_{ia}/dr^2 + P_i dh_{ia}/dr = sum_j K_ij [delta_ja + h_{ja}],
            P_i = 3/r + 2 d(ln B_i)/dr,   K_ij = [U_int(r)]_ij B_j(r)/B_i(r),
        and of its Born orders h1 = h^(1), h2 = h^(2), h_geq3 = h^(k>=3) in U_int
        (L = d^2/dr^2 + P d/dr), whose sum is h,
            L h1 = K,   L h2 = K h1,   L h_geq3 = K (h2 + h_geq3),
        for all points (n, s2) of one LSODA call: nu = n + 1, shape
        (n_points,), and kappa_i, shape (n_points, N), one row per point.
        For one point and one basisfunction a the unknowns are
            Y = (h, dh/dr, h1, dh1/dr, h2, dh2/dr, h_geq3, dh_geq3/dr),
        each block the column a with its N field components i: 8 N numbers.
        The system is linear: A(r) holds the entries 1, -P and K of the four
        equations, the same for every a, and S(r) the two sources K_{ia}
        that multiply no unknown (in the equations of h and of h1).  For h
        alone, Y = (h, dh/dr), A = [[0, 1], [K, -P]] and S = (0, K_{ia}).
        Returns f(r, y) = dy/dr, the right-hand side for the state y of the
        whole call: the vectors Y of every point and every a, one after the
        other."""
        # the Bessel function of the branch at z = kappa_i r, as the pair
        # (d ln/dz, ln): I_nu for the - branch, K_nu for the + branch
        dlog_and_log_bessel = dlogI_and_logI if branch == '-' else dlogK_and_logK
        # GUARD BESSEL-RATIO: K_ij holds the ratio B_j/B_i of the free
        # modefunctions of two field components in one block of U_int.
        # |ln(B_j/B_i)| grows with r, with the wave n and with the distance
        # between kappa_i and kappa_j; above BESSEL_LOG_RATIO_MAX at r_max the
        # ratio comes too close to the overflow of exp().  (p, i, j) is the
        # point and the pair with the largest value.
        log_bessel_r_max = dlog_and_log_bessel(nu[:, None], kappa_i * self.r_max)[1]
        log_bessel_ratio_matrix = np.where(self.same_block_matrix,
                                           np.abs(log_bessel_r_max[:, None, :]
                                                  - log_bessel_r_max[:, :, None]), 0.0)
        p, i, j = np.unravel_index(np.argmax(log_bessel_ratio_matrix), log_bessel_ratio_matrix.shape)
        if log_bessel_ratio_matrix[p, i, j] > BESSEL_LOG_RATIO_MAX:
            raise RuntimeError(
                f'[ABORT BESSEL-RATIO] nu={nu[p]:g}: the coupling K_ij = [U_int]_ij '
                f'B_j/B_i of the h-ODE would hold exp({log_bessel_ratio_matrix[p, i, j]:.0f}) '
                f'at r_max={self.r_max:.4g} for the field components {i + 1} and '
                f'{j + 1} (kappa {kappa_i[p, i]:.4g} and {kappa_i[p, j]:.4g}); the limit '
                f'is exp({BESSEL_LOG_RATIO_MAX:g}), float64 overflows at '
                f'exp(709.78).  Cause: the squared masses {self.m2[i]:g} and '
                f'{self.m2[j]:g} of these two components, which U_int couples, '
                f'are too far apart for this wave.')
        N, n_points = self.N, len(nu)
        # A_matrix[point, (equation, value or slope, i) of dY/dr, (equation,
        # value or slope, j) of Y] and S[point, a, (equation, value or slope,
        # i)]; an entry that is not set below stays 0.  The entries 1,
        # d(value)/dr = slope, do not depend on r.
        A_matrix = np.zeros((n_points, 4, 2, N, 4, 2, N))
        S = np.zeros((n_points, N, 4, 2, N))
        for equation in range(4):
            for i in range(N):
                A_matrix[:, equation, 0, i, equation, 1, i] = 1.0          # d(value)/dr = slope
        # P_i(r) and K_ij(r) depend on r only.  LSODA asks for f several times
        # at the same radius: r_of_A_and_S keeps the radius for which A_matrix
        # and S were filled last, so that they are filled once per radius.
        r_of_A_and_S = {'r': None}
        def fill_A_and_S(r):
            if r_of_A_and_S['r'] == r:
                return
            r_of_A_and_S['r'] = r
            dlog_bessel, log_bessel = dlog_and_log_bessel(nu[:, None], kappa_i * r)
            # P_i = 3/r + 2 d(ln B_i)/dr = 1/r + 2 kappa_i d(ln Bessel)/dz (kappa_i r),
            # because B_i(r) = Bessel(kappa_i r)/r; shape (n_points, N)
            P = 1.0 / r + 2.0 * kappa_i * dlog_bessel
            # K_ij = [U_int(r)]_ij B_j/B_i = [U_int(r)]_ij exp(ln Bessel_j - ln Bessel_i),
            # shape (n_points, N, N).  For a pair in different blocks of U_int
            # the entry of U_int is at most round-off and the ratio could
            # overflow: there the ratio is replaced by 1.
            K_matrix = self.U_int_matrix_at(r) * np.exp(np.where(
                self.same_block_matrix, log_bessel[:, None, :] - log_bessel[:, :, None], 0.0))
            for equation in range(4):
                for i in range(N):
                    # d(slope)/dr = -P slope + ...
                    A_matrix[:, equation, 1, i, equation, 1, i] = -P[:, i]
            A_matrix[:, 0, 1, :, 0, 0, :] = K_matrix         #   ... K h       (equation of h)
            A_matrix[:, 2, 1, :, 1, 0, :] = K_matrix         #   ... K h1      (equation of h2)
            A_matrix[:, 3, 1, :, 2, 0, :] = K_matrix         #   ... K h2      (equation of h_geq3)
            A_matrix[:, 3, 1, :, 3, 0, :] = K_matrix         #   ... K h_geq3  (equation of h_geq3)
            # S: the K * 1 of L h = K (1 + h) and the K of L h1 = K, entry K_{ia}
            S[:, :, 0, 1, :] = S[:, :, 1, 1, :] = K_matrix.transpose(0, 2, 1)
        # A_matrix as one (8 N, 8 N) matrix per point, transposed, and S as
        # one 8 N-vector per point and a.  Both are views: they show the
        # numbers that fill_A_and_S writes into A_matrix and S.
        A_matrix_transposed = A_matrix.reshape(n_points, 8 * N, 8 * N).transpose(0, 2, 1)
        S_vectors = S.reshape(n_points, N, 8 * N)
        def f(r, y):
            fill_A_and_S(r)
            # row (point, a) of Y is the vector Y of that point and
            # basisfunction a, so A Y for every row is the product Y @ A^T
            Y = y.reshape(n_points, N, 8 * N)
            return (Y @ A_matrix_transposed + S_vectors).reshape(-1)
        return f

    # -- the radial grid of the partial traces and the solve of one branch ----
    def _radial_grid(self, s2):
        """The radial grid of the partial traces at s2: equal steps from r_start to
        r_max, RADIAL_POINTS_PER_INV_KAPPA points per length 1/kappa_max
        (kappa_max = the largest kappa_i), at least RADIAL_POINTS_MIN points."""
        kappa_max = self.kappa(s2).max()
        n_points_needed = (RADIAL_POINTS_PER_INV_KAPPA * kappa_max
                           * (self.r_max - self.r_start))
        # GUARD RADIAL-GRID: the grid would need more than RADIAL_POINTS_MAX points
        if n_points_needed > RADIAL_POINTS_MAX:
            raise RuntimeError(
                f'[ABORT RADIAL-GRID] the radial grid of the partial traces at s2={s2:g} needs '
                f'{n_points_needed:.0f} points ({RADIAL_POINTS_PER_INV_KAPPA} per length '
                f'1/kappa_max; kappa_max={kappa_max:.3g}, r_max-r_start='
                f'{self.r_max - self.r_start:.3g}) but is capped at {RADIAL_POINTS_MAX}.  '
                f'For a bounce this wide or a kappa_max this large (heavy masses '
                f'or a large s2) raise the cap '
                f'RADIAL_POINTS_MAX (greens_function_vgeneral_phi_v2.py).')
        n_radial_points = int(max(RADIAL_POINTS_MIN, n_points_needed))
        return np.linspace(self.r_start, self.r_max, n_radial_points)

    def solve_on_grid(self, branch, n, s2, r_grid):
        """The state y of one branch at the points (n, s2) on the radii
        r_grid, shape (n_points, 8, N, N, npts): for every point the blocks h,
        dh/dr, h1, dh1/dr, h2, dh2/dr, h_geq3, dh_geq3/dr, each [i, a, radius].
        n and s2 are numbers or arrays of one length, one entry per point.
        One LSODA call integrates dY/dr = A(r) Y + S(r) of all points from
        y = 0: the - branch outwards from r_start, the + branch inwards from
        r_max."""
        # GUARD RADIAL-WINDOW: the start value y = 0 belongs to r_start (the
        # - branch) and to r_max (the + branch), and C is read off the - branch
        # at r_max: r_grid must run from r_start to r_max.
        if r_grid[0] != self.r_start or r_grid[-1] != self.r_max:
            raise RuntimeError(
                f'[ABORT RADIAL-WINDOW] the radial grid runs from {r_grid[0]:.6g} '
                f'to {r_grid[-1]:.6g}; a branch solve must be sampled on the whole '
                f'window r_start = {self.r_start:.6g} ... r_max = {self.r_max:.6g} '
                f'(pick the radii of interest out of that grid afterwards).')
        N = self.N
        n, s2 = np.broadcast_arrays(np.atleast_1d(n), s2)   # one entry per point
        n_points = len(n)
        f = self._first_order_system(branch, n + 1.0, self.kappa(s2))
        # r_out: the output radii in the order in which the branch is integrated
        r_out = r_grid[::-1] if branch == '+' else r_grid
        # scipy's odeint runs LSODA once over all output radii and returns y at
        # each of them.  All points advance with common steps; the error test
        # of a step takes the largest error of all unknowns, each measured
        # against LSODA_RTOL |y_k| + LSODA_ATOL as in the solve of one point
        # (it does not average over the points).  Where the h-ODE is stiff
        # (high waves, large P) LSODA's implicit steps need the matrix A,
        # which it measures by calls of f: in the order [point, a, equation,
        # value or slope, i] of y an equation holds only unknowns at most
        # ml = 4N - 1 places before and mu = N places after its own (scipy's
        # names), so 5 N calls of f measure A however many points are solved.
        # hmax is the largest step, mxstep the number of steps allowed between
        # two output radii.  tcrit is a radius LSODA must not step beyond:
        # there is no U_int beyond r_max, and r = 0 is a singular point.  tcrit
        # acts only on an increasing variable, so the + branch is integrated
        # in x = -r, where d/dx = -d/dr (sign = -1).  tfirst=True: f takes the
        # radius first; full_output=True: LSODA's report is returned.
        sign = -1.0 if branch == '+' else 1.0
        with np.errstate(all='ignore'):        # no numpy warnings during the solve
            y, lsoda_report = odeint(lambda x, y: sign * f(sign * x, y),
                                     np.zeros(n_points * 8 * N * N), sign * r_out,
                                     ml=4 * N - 1, mu=N,
                                     tfirst=True, rtol=self.rtol, atol=self.atol,
                                     hmax=self.max_step, tcrit=[sign * r_out[-1]],
                                     mxstep=LSODA_MAX_STEPS, full_output=True)
        # GUARD H-ODE-SOLVE: LSODA reports that the solve failed
        if lsoda_report['message'] != 'Integration successful.':
            raise RuntimeError(f'[ABORT H-ODE-SOLVE] n={n[0]}..{n[-1]}, '
                               f's2={s2[0]:g}..{s2[-1]:g}, branch {branch}: LSODA '
                               f'failed on the h-ODE solve: {lsoda_report["message"]}')
        # y: one row per radius of r_out, the columns in the order [point, a,
        # equation, value or slope, i] -> [point, block, i, a, radius]
        y = y.reshape(len(r_grid), n_points, N, 4, 2, N).transpose(1, 3, 4, 5, 2, 0)
        y = y.reshape(n_points, 8, N, N, len(r_grid))
        return y[..., ::-1] if branch == '+' else y        # back to increasing r

    @staticmethod
    def _check_born_split(state, n, s2, branch):
        """GUARD BORN-SPLIT: the solved h must equal h1 + h2 + h_geq3 at every
        radius (the equations of the three Born orders add up to the h-ODE, with
        the same start values).  Every entry h_{ia} is compared with its own
        size, max(1, max over r of |h_{ia}|), because the entries of h differ
        by the ratio B_a/B_i.  LSODA advances the four equations with the
        same steps, so the sum holds far better than the accuracy of the
        solve: the guard finds a state whose blocks do not belong together or
        are not finite; it does not measure the accuracy of the solve."""
        h_matrix, h1_matrix, h2_matrix, h_geq3_matrix = state[0], state[2], state[4], state[6]
        # (N, N): the largest deviation over r and the size of each entry
        dev_matrix = np.max(np.abs(h_matrix - (h1_matrix + h2_matrix + h_geq3_matrix)), axis=-1)
        scale_matrix = np.maximum(1.0, np.max(np.abs(h_matrix), axis=-1))
        if not np.all(dev_matrix <= BORN_SPLIT_TOL * scale_matrix):        # a NaN aborts too
            i, a = np.unravel_index(np.argmax(dev_matrix / scale_matrix), dev_matrix.shape)
            raise RuntimeError(
                f'[ABORT BORN-SPLIT] n={n}, s2={s2:g}, branch {branch}: the '
                f'solved h differs from h1 + h2 + h_geq3 in the entry '
                f'[{i + 1}, {a + 1}] by {dev_matrix[i, a]:.3e} (size of the entry '
                f'{scale_matrix[i, a]:.3e}, relative '
                f'{dev_matrix[i, a] / scale_matrix[i, a]:.3e}, limit '
                f'{BORN_SPLIT_TOL:g}).  The Born orders of h in U_int do not add up to '
                f'h: this solve is corrupt, and G_partial_trace_n_geq3, which is built '
                f'from h1, h2 and h_geq3, cannot be trusted.')

    # -- the constant Wronskian: h^- carried from r_max to r = inf ------------
    def h_minus_matrix_inf(self, n, s2, h_minus_matrix_r_max,
                           dh_minus_matrix_r_max):
        """h^-(r = inf) from the value and the slope of the - branch at r_max,
            h^-_{ia}(inf) = h^-_{ia}(r_max)
                            + r_max I_nu(kappa_i r_max) K_nu(kappa_i r_max)
                              dh^-_{ia}/dr (r_max),
        which gives the constant Wronskian C_ab = delta_ab + h^-_{ab}(inf).
        Beyond r_max U_int = 0: there r I_nu(kappa_i r)^2 dh^-_{ia}/dr is
        constant, and Int_{r_max}^inf dr/(r I_nu(kappa_i r)^2) =
        K_nu(kappa_i r_max)/I_nu(kappa_i r_max).  C in this form is r^3 times
        the Wronskian of the two fundamental matrices at r_max, where
        h^+ = dh^+/dr = 0.  The map is linear in h^-, so it holds for every
        Born order of h^- in U_int as well: the two arguments may carry further
        indices in front of their (N, N) matrices."""
        # w_fv_r_max[i] = r_max I_nu(kappa_i r_max) K_nu(kappa_i r_max), for the row i
        w_fv_r_max = self.r_max * IK_prod_fv(float(n) + 1.0,
                                             self.kappa(s2) * self.r_max)
        return h_minus_matrix_r_max + w_fv_r_max[:, None] * dh_minus_matrix_r_max

    # -- both branches, C and the matrix G_matrix of the coincident Green's function
    def branch_objects(self, n, s2, state_minus, state_plus):
        """Builds from the two solved branches of one point (n, s2) the
        constant Wronskian and the matrix G_matrix of the coincident Green's
        function with its Born orders in U_int.  state_minus, state_plus: the
        states y of the - and the + branch of this point from solve_on_grid,
        shape (8, N, N, npts), on npts radii from r_start to r_max.  Arrays
        are stored [radius, field component i, basisfunction a].  Returns a
        dict with

          h_minus_matrix, h_plus_matrix
                                  (npts, N, N)  the h-fundamental matrices h^-(r), h^+(r)
          one_plus_h_minus_matrix (npts, N, N)  delta_ia + h^-_{ia}(r)
          one_plus_h_plus_matrix  (npts, N, N)  delta_ia + h^+_{ia}(r)
          C_matrix                (N, N)        the constant Wronskian,
                                                C_ab = delta_ab + h^-_{ab}(inf)
          C_inv_matrix            (N, N)        C^-1
          kappa_i                 (N,)          sqrt(m_i^2 + s2)
          nu                      ()            n + 1
          G_matrix                (npts, N, N)  the matrix of the coincident
                                                Green's function,
            [G_n(r, r, s2)]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2 [G_matrix(r)]_ij
          G_matrix_born_order_1   (npts, N, N)  its part of Born order 1 in U_int,
            [G_matrix_born_order_1]_ij = h^{+,(1)}_{ij}(r) + h^{-,(1)}_{ji}(r) - h^{-,(1)}_{ji}(inf)
          G_matrix_born_order_2   (npts, N, N)  its part of Born order 2
          G_matrix_geq3           (npts, N, N)  the sum of its Born orders >= 3, so that
            G_matrix = 1 + G_matrix_born_order_1 + G_matrix_born_order_2 + G_matrix_geq3."""
        I_N_matrix = np.eye(self.N)
        nu = float(n) + 1.0
        kappa_i = self.kappa(s2)
        # the two solved branches, each checked by GUARD BORN-SPLIT
        self._check_born_split(state_minus, n, s2, '-')
        self._check_born_split(state_plus, n, s2, '+')
        # h and its Born orders h1, h2, h_geq3 in U_int as arrays (npts, N, N)
        # (radius_first moves the radius index to the front)
        h_minus_matrix = radius_first(state_minus[0])
        h1_minus_matrix = radius_first(state_minus[2])
        h2_minus_matrix = radius_first(state_minus[4])
        h_geq3_minus_matrix = radius_first(state_minus[6])
        h_plus_matrix = radius_first(state_plus[0])
        h1_plus_matrix = radius_first(state_plus[2])
        h2_plus_matrix = radius_first(state_plus[4])
        h_geq3_plus_matrix = radius_first(state_plus[6])
        # the Born orders of the constant Wronskian,
        #     C = 1 + C_matrix_born_order_1 + C_matrix_born_order_2 + C_matrix_geq3
        # (= 1 + h^-(inf), because h = h1 + h2 + h_geq3): h1, h2, h_geq3 of the
        # - branch at r = inf, from their values (blocks 2, 4, 6) and slopes
        # (blocks 3, 5, 7) at r_max
        state_minus_r_max = state_minus[..., -1]                # (8, N, N)
        C_matrix_born_order_1, C_matrix_born_order_2, C_matrix_geq3 = self.h_minus_matrix_inf(
            n, s2, state_minus_r_max[[2, 4, 6]], state_minus_r_max[[3, 5, 7]])
        C_matrix = I_N_matrix + C_matrix_born_order_1 + C_matrix_born_order_2 + C_matrix_geq3
        C_inv_matrix = np.linalg.inv(C_matrix)
        # delta + h^pm as the sum of the three Born orders, not with the solved
        # h: G_matrix is then built from the same h1, h2, h_geq3 as its Born
        # orders below, so that G_matrix - 1 and their sum differ only by
        # round-off, which GUARD MATRIX-SPLIT tests in the partial trace
        one_plus_h_plus_matrix = (I_N_matrix + h1_plus_matrix + h2_plus_matrix
                                  + h_geq3_plus_matrix)
        one_plus_h_minus_matrix = (I_N_matrix + h1_minus_matrix + h2_minus_matrix
                                   + h_geq3_minus_matrix)
        # the matrix of the coincident Green's function,
        #     [G_matrix]_ij = sum_ab [delta_ia + h^+_{ia}] [C^-1]_ba [delta_jb + h^-_{jb}]
        # (np.einsum sums over the letters that do not stand after '->': r is
        # the radius, i, j the field components, a, b the basisfunctions)
        G_matrix = np.einsum('ria,ba,rjb->rij', one_plus_h_plus_matrix, C_inv_matrix,
                             one_plus_h_minus_matrix)
        # the Born orders of C^-1 in U_int,
        #     C^-1 = 1 + C_inv_matrix_born_order_1 + C_inv_matrix_born_order_2
        #            + C_inv_matrix_geq3:
        #     C_inv_matrix_born_order_1 = -C_matrix_born_order_1,
        #     C_inv_matrix_born_order_2 = C_matrix_born_order_1 C_matrix_born_order_1
        #                                 - C_matrix_born_order_2,
        #     C_inv_matrix_geq3 = C^-1 - (1 + C_inv_matrix_born_order_1
        #                                 + C_inv_matrix_born_order_2)
        #                       = -C^-1 [C (1 + C_inv_matrix_born_order_1
        #                                   + C_inv_matrix_born_order_2) - 1],
        # where C (...) - 1 is multiplied out below, so that it holds only
        # terms of Born order >= 3
        C_inv_matrix_born_order_1 = -C_matrix_born_order_1
        C_inv_matrix_born_order_2 = (C_matrix_born_order_1 @ C_matrix_born_order_1
                                     - C_matrix_born_order_2)
        C_inv_matrix_geq3 = -C_inv_matrix @ (
            C_matrix_geq3
            - (C_matrix_born_order_2 + C_matrix_geq3) @ C_matrix_born_order_1
            + (C_matrix - I_N_matrix) @ C_inv_matrix_born_order_2)
        # the redefined - branch, whose constant Wronskian is 1,
        #     delta_ia + h~^-_{ia} = sum_b [delta_ib + h^-_{ib}] [C^-1]_ba,
        # and its Born orders in U_int
        one_plus_h_tilde_minus_matrix = one_plus_h_minus_matrix @ C_inv_matrix
        h1_tilde_minus_matrix = h1_minus_matrix + C_inv_matrix_born_order_1
        h2_tilde_minus_matrix = (h2_minus_matrix + C_inv_matrix_born_order_2
                                 + h1_minus_matrix @ C_inv_matrix_born_order_1)
        h_geq3_tilde_minus_matrix = (
            h_geq3_minus_matrix @ C_inv_matrix
            + (I_N_matrix + h1_minus_matrix + h2_minus_matrix) @ C_inv_matrix_geq3
            + h1_minus_matrix @ C_inv_matrix_born_order_2
            + h2_minus_matrix @ (C_inv_matrix_born_order_1 + C_inv_matrix_born_order_2))
        # the Born orders of G_matrix.  With h~^- the matrix is
        #     [G_matrix]_ij = delta_ij + h~^-_{ji} + h^+_{ij} + sum_b h^+_{ib} h~^-_{jb},
        # and each Born order collects the products of that order;
        # G_matrix_geq3 is built from its own products, never as G_matrix
        # minus its two lowest Born orders (.swapaxes(-1, -2) transposes the
        # N x N matrix at every radius)
        G_matrix_born_order_1 = (h1_plus_matrix                    # Born order 1 in U_int
                                 + h1_tilde_minus_matrix.swapaxes(-1, -2))
        G_matrix_born_order_2 = (h2_plus_matrix                    # Born order 2
                                 + h2_tilde_minus_matrix.swapaxes(-1, -2)
                                 + h1_plus_matrix @ h1_tilde_minus_matrix.swapaxes(-1, -2))
        G_matrix_geq3 = (                          # all Born orders >= 3
            h_geq3_plus_matrix @ one_plus_h_tilde_minus_matrix.swapaxes(-1, -2)
            + (I_N_matrix + h1_plus_matrix + h2_plus_matrix)
            @ h_geq3_tilde_minus_matrix.swapaxes(-1, -2)
            + h1_plus_matrix @ h2_tilde_minus_matrix.swapaxes(-1, -2)
            + h2_plus_matrix @ (h1_tilde_minus_matrix
                                + h2_tilde_minus_matrix).swapaxes(-1, -2))
        return dict(h_minus_matrix=h_minus_matrix, h_plus_matrix=h_plus_matrix,
                    one_plus_h_minus_matrix=one_plus_h_minus_matrix,
                    one_plus_h_plus_matrix=one_plus_h_plus_matrix,
                    kappa_i=kappa_i, nu=nu,
                    C_matrix=C_matrix, C_inv_matrix=C_inv_matrix, G_matrix=G_matrix,
                    G_matrix_born_order_1=G_matrix_born_order_1,
                    G_matrix_born_order_2=G_matrix_born_order_2,
                    G_matrix_geq3=G_matrix_geq3)

    # -- the partial traces ---------------------------------------------------
    def _fv_weight(self, nu, s2, r):
        """w_fv_i(r) = r I_nu(kappa_i r) K_nu(kappa_i r) of every point, for
        the arrays nu and s2 of the points, shape (n_points, N, npts): the
        weight of the radial integral of every partial trace,
            sum_i Int dr r^3 [G_n(r, r, s2)]_ii
                = sum_i Int dr w_fv_i(r) [G_matrix(r)]_ii."""
        return r * IK_prod_fv(nu[:, None, None], self.kappa(s2)[:, :, None] * r)

    @staticmethod
    def _G_partial_trace_n_integrand(w_fv, G_matrix_part):
        """sum_i w_fv_i(r) [X(r)]_ii at every radius, shape (npts,): the
        integrand of the partial trace of one part X = G_matrix_part, shape
        (npts, N, N), of G_matrix."""
        return np.einsum('ir,rii->r', w_fv, G_matrix_part)

    def G_partial_traces(self, n, s2):
        """The partial traces of the points (n, s2): n and s2 are numbers or
        arrays of one length, one entry per point (all waves of an s2 slice,
        or one wave at several s2), and every partial trace is returned as an
        array with one entry per point.  The two branches of all points are
        solved together, one LSODA call per branch (solve_on_grid), on the
        radial grid of the largest s2 of the call (_radial_grid); a call whose
        output would exceed LSODA_OUTPUT_MAX numbers is split into halves.
        G_matrix and the partial traces are then built point by point.
        Each partial trace is the radial integral (trapezoid rule)
            (n+1)^2 sum_i Int_{r_start}^{r_max} dr w_fv_i(r) [X(r)]_ii,
            w_fv_i(r) = r I_nu(kappa_i r) K_nu(kappa_i r),
        of one part X of the matrix G_matrix of the coincident Green's function:
            G_partial_trace_n_born_order_1
                X = G_matrix_born_order_1: Gbar^(1)_n(s2), the traced tadpole
                (Born order 1 in U_int); its sum over n diverges
            G_partial_trace_n_born_order_2
                X = G_matrix_born_order_2: Gbar^(2)_n(s2), the traced third
                subtractionwave (Born order 2 in U_int); the sum over n of its
                s2 integral diverges
            G_partial_trace_n_geq3
                X = G_matrix_geq3: Gbar^(k>=3)_n(s2), all Born orders >= 3,
                the integrand of I_n(s2_max)
            G_partial_trace_n_minus_fv
                the sum of these three, the partial trace of X = G_matrix - 1:
                Gbar_n(s2) - Gbar^v_n(s2)
            G_partial_trace_n_fv
                X = 1: Gbar^v_n(s2), the partial trace of the free Green's
                function over r_start <= r <= r_max
        and det_C = det C(n, s2), which is zero where omega^2 = -s2 is an
        eigenvalue of the partial wave n.
        The radial integral ends at r_max.  For r > r_max (U_int = 0, h^+ = 0)
            [G_matrix(r) - 1]_ij = -sum_b [h^-_{jb}(inf) - h^-_{jb}(r)] [C^-1]_bi,
        which is proportional to dh^-/dr (r_max); this part of every partial
        trace is left out."""
        n, s2 = np.broadcast_arrays(np.atleast_1d(n), s2)   # one entry per point
        r = self._radial_grid(np.max(s2))
        # a call that would return more than LSODA_OUTPUT_MAX numbers is split:
        # the two halves of its points are computed one after the other, each
        # by this same function (which splits it again if it is still too large)
        if len(n) > 1 and len(n) * 8 * self.N**2 * len(r) > LSODA_OUTPUT_MAX:
            half = len(n) // 2
            partial_traces_first_half = self.G_partial_traces(n[:half], s2[:half])
            partial_traces_second_half = self.G_partial_traces(n[half:], s2[half:])
            return {key: np.concatenate([partial_traces_first_half[key],
                                         partial_traces_second_half[key]])
                    for key in partial_traces_first_half}
        state_minus = self.solve_on_grid('-', n, s2, r)   # (n_points, 8, N, N, npts)
        state_plus = self.solve_on_grid('+', n, s2, r)
        # r I_nu(kappa_i r) K_nu(kappa_i r) of every point, (n_points, N, npts)
        w_fv_of_points = self._fv_weight(n + 1.0, s2, r)
        partial_traces_of_points = []
        for p in range(len(n)):         # G_matrix and the partial traces, point by point
            deg = (n[p] + 1.0)**2               # the degeneracy (n+1)^2
            branch_objects = self.branch_objects(n[p], s2[p], state_minus[p], state_plus[p])
            w_fv = w_fv_of_points[p]
            integrand_G_partial_trace_n_born_order_1 = self._G_partial_trace_n_integrand(
                w_fv, branch_objects['G_matrix_born_order_1'])
            integrand_G_partial_trace_n_born_order_2 = self._G_partial_trace_n_integrand(
                w_fv, branch_objects['G_matrix_born_order_2'])
            integrand_G_partial_trace_n_geq3 = self._G_partial_trace_n_integrand(
                w_fv, branch_objects['G_matrix_geq3'])
            integrand_G_partial_trace_n_minus_fv = (integrand_G_partial_trace_n_born_order_1
                                                    + integrand_G_partial_trace_n_born_order_2
                                                    + integrand_G_partial_trace_n_geq3)
            integrand_G_partial_trace_n_fv = w_fv.sum(axis=0)      # X = 1
            partial_traces = {
                'G_partial_trace_n_minus_fv':
                    deg * np.trapezoid(integrand_G_partial_trace_n_minus_fv, r),
                'G_partial_trace_n_born_order_1':
                    deg * np.trapezoid(integrand_G_partial_trace_n_born_order_1, r),
                'G_partial_trace_n_born_order_2':
                    deg * np.trapezoid(integrand_G_partial_trace_n_born_order_2, r),
                'G_partial_trace_n_geq3': deg * np.trapezoid(integrand_G_partial_trace_n_geq3, r),
                'G_partial_trace_n_fv': deg * np.trapezoid(integrand_G_partial_trace_n_fv, r),
                'det_C': float(np.linalg.det(branch_objects['C_matrix'])),
            }
            # GUARD MATRIX-SPLIT: G_partial_trace_n_minus_fv is traced a second
            # time, from X = G_matrix - 1 itself, and must agree with the sum
            #     G_partial_trace_n_born_order_1 + G_partial_trace_n_born_order_2
            #     + G_partial_trace_n_geq3
            # within MATRIX_SPLIT_TOL of the sum of their absolute values.  Where
            # delta + h^pm and C grow far away from 1 (a large bubble whose
            # masses inside differ from the masses at the false vacuum, or
            # coupled field components of very different masses), the Born
            # orders of G_matrix are far larger than their sum and float64
            # loses the digits of G_partial_trace_n_geq3: the two evaluations then
            # differ.  Both use the same two branch solves, so the guard does not
            # measure the accuracy of the solve.
            G_partial_trace_n_minus_fv_from_G_matrix = deg * np.trapezoid(
                self._G_partial_trace_n_integrand(
                    w_fv, branch_objects['G_matrix'] - np.eye(self.N)), r)
            dev = abs(G_partial_trace_n_minus_fv_from_G_matrix
                      - partial_traces['G_partial_trace_n_minus_fv'])
            scale = (abs(partial_traces['G_partial_trace_n_born_order_1'])
                     + abs(partial_traces['G_partial_trace_n_born_order_2'])
                     + abs(partial_traces['G_partial_trace_n_geq3']))
            if not dev <= MATRIX_SPLIT_TOL * scale:               # a NaN aborts too
                raise RuntimeError(
                    f'[ABORT MATRIX-SPLIT] n={n[p]}, s2={s2[p]:g}: '
                    f'G_partial_trace_n_minus_fv traced from G_matrix - 1, '
                    f'{G_partial_trace_n_minus_fv_from_G_matrix:.10e}, differs from '
                    f'G_partial_trace_n_born_order_1 + G_partial_trace_n_born_order_2 '
                    f'+ G_partial_trace_n_geq3 = '
                    f'{partial_traces["G_partial_trace_n_minus_fv"]:.10e} by '
                    f'{dev / scale:.3e} of the sum of their absolute values '
                    f'(limit {MATRIX_SPLIT_TOL:g}): float64 has lost the digits of '
                    f'the Born orders of G_matrix in U_int, and '
                    f'G_partial_trace_n_geq3 cannot be trusted.  Cause: the fundamental '
                    f'matrices run exponentially '
                    f'away from the free modefunctions (a large bubble whose masses '
                    f'inside differ from the masses at the false vacuum, or coupled '
                    f'field components of very different masses).')
            partial_traces_of_points.append(partial_traces)
        # every partial trace as one array over the points
        return {key: np.array([partial_traces[key] for partial_traces in partial_traces_of_points])
                for key in partial_traces_of_points[0]}

    # -- the - branch at r_max alone: the solve of the mode census ------------
    def state_minus_r_max(self, n, s2):
        """The state y of the - branch at r_max of the points (n, s2), shape
        (n_points, 8, N, N) (blocks h, dh/dr, h1, dh1/dr, h2, dh2/dr, h_geq3,
        dh_geq3/dr), from one solve with the two output radii r_start and
        r_max.  The mode census (the search for the dangerous mode
        eigenvalues, the zero crossings of the eigenvalues of C) builds
        C = 1 + h_minus_matrix_inf(h, dh/dr) from the blocks 0 and 1."""
        return self.solve_on_grid(
            '-', n, s2, np.array([self.r_start, self.r_max]))[..., -1]

# ---------------------------------------------------------------------------
def _run_slice(engine, args, provenance, s2):
    """The band worker's slice at one s2: the partial traces of the waves
    n = --n-min..--n-max, solved together, written to one npz.  `provenance`
    holds the stamps of the slice (m2, rtol, atol, bounce_sha, potential_id,
    code_version), by which read_band_tables refuses a slice of another
    bounce, potential, engine version or tolerance."""
    n_values = np.arange(args.n_min, args.n_max + 1)
    time_start = time.time()
    # all waves of the slice, solved together
    partial_traces = engine.G_partial_traces(n_values, s2)
    # GUARD BAND-EIG: a partial wave n >= 2 of a bounce with exactly one
    # negative mode has no eigenvalue omega^2 < 0, so det C(n, s2) > 0 for
    # every s2 > 0.  det C <= 0 means an eigenvalue omega^2 <= -s2 of this
    # wave: G_partial_trace_n_geq3 then has a pole (n+1)^2/(omega^2 + s2)
    # inside the s2 integral, which the band does not subtract.  (det C > 0
    # does not exclude an even number of such eigenvalues.)
    for n, G_partial_trace_n_geq3, det_C in zip(n_values, partial_traces['G_partial_trace_n_geq3'],
                                                partial_traces['det_C']):
        if not (np.isfinite(G_partial_trace_n_geq3) and det_C > 0.0):
            raise RuntimeError(
                f'[ABORT BAND-EIG] wave n={n}, s2={s2:g}: '
                f'G_partial_trace_n_geq3={G_partial_trace_n_geq3}, det C={det_C:.6g}; '
                f'G_partial_trace_n_geq3 must be finite and det C > 0.  '
                f'det C <= 0 means that this partial wave has an eigenvalue '
                f'omega^2 <= -s2: the bounce has more than one negative mode, '
                f'and the s2 integral of the band would run over a pole.')
        print(f'  n={n:4d} G_partial_trace_n_geq3={G_partial_trace_n_geq3:+.6e}', flush=True)
    # the partial traces of the two dangerous partial waves ntilde = 0, 1 at
    # this s2, in a slice without suffix only: G_partial_trace_n_minus_fv for
    # the figures (the plot codes do not solve the h-ODE) and
    # G_partial_trace_n_geq3 for the SECTOR-CUTOFF watcher of the band driver.
    # The negative mode contribution 1/(omega2_00 + s2) and the zero mode
    # contribution 4/(omega2_10 + s2) are not subtracted here (stages 2a, 2b do
    # that): next to s2 = -omega2_00 or -omega2_10 the stored value is large,
    # and exactly there, where C cannot be inverted, NaN is stored for both
    # waves (they are solved together).
    partial_traces_n0_n1 = {}
    if args.file_suffix == '':
        try:
            partial_traces_ntilde = engine.G_partial_traces([0, 1], s2)
        except np.linalg.LinAlgError:            # det C = 0: C has no inverse
            partial_traces_ntilde = dict(G_partial_trace_n_minus_fv=[np.nan, np.nan],
                                         G_partial_trace_n_geq3=[np.nan, np.nan])
        for ntilde in (0, 1):
            partial_traces_n0_n1[f'G_partial_trace_n{ntilde}_minus_fv'] = float(
                partial_traces_ntilde['G_partial_trace_n_minus_fv'][ntilde])
            partial_traces_n0_n1[f'G_partial_trace_n{ntilde}_geq3'] = float(
                partial_traces_ntilde['G_partial_trace_n_geq3'][ntilde])
        print(f'  [n = 0, 1] G_partial_trace_n0_minus_fv='
              f'{partial_traces_n0_n1["G_partial_trace_n0_minus_fv"]:+.6e} '
              f'G_partial_trace_n1_minus_fv='
              f'{partial_traces_n0_n1["G_partial_trace_n1_minus_fv"]:+.6e}', flush=True)
    # the file name holds s2 as band_s2_text writes it (7 significant digits),
    # with 'p' for '.'
    s2_tag = band_s2_text(s2).replace('.', 'p')
    slice_npz = os.path.join(args.data_dir,
                             f'residual_band_{args.tag}_s2{s2_tag}{args.file_suffix}.npz')
    # one array per partial trace, one value per wave
    partial_traces_per_wave = {key: partial_traces[key] for key in (
        'G_partial_trace_n_minus_fv', 'G_partial_trace_n_born_order_1',
        'G_partial_trace_n_born_order_2', 'G_partial_trace_n_geq3')}
    atomic_savez(slice_npz, n_values=n_values, s2=s2,
                 **partial_traces_per_wave, **partial_traces_n0_n1, **provenance)
    print(f'[OK] wrote {slice_npz} [{time.time() - time_start:.0f}s]')


def main():
    ap = argparse.ArgumentParser(description='the h-ODE engine as the band worker of '
                                             'stage 1: the partial traces of the waves '
                                             '--n-min..--n-max at every s2 of --s2-list')
    add_standard_cli(ap)
    ap.add_argument('--s2-list', required=True,
                    help='comma-separated values of s2; one slice (npz) per value')
    ap.add_argument('--n-min', type=int, required=True,
                    help='lowest partial wave n of the slices')
    ap.add_argument('--n-max', type=int, required=True,
                    help='highest partial wave n of the slices')
    ap.add_argument('--file-suffix', default='',
                    help='appended to the slice file name before .npz: the band '
                         'driver passes _n<lo>to<hi> when it adds the waves '
                         'lo..hi to existing slices (default: none)')
    args = parse_standard_cli(ap)
    s2_values = [float(x) for x in args.s2_list.split(',') if x.strip()]
    if not s2_values:
        ap.error('--s2-list holds no s2 value')
    # the bounce file: the band driver sets the environment variable
    # VGENERAL_PHI_BOUNCE_NPZ, the default of --bounce-npz, for every worker
    background = load_background(args.bounce_npz)
    engine = GreensFunction(background['R'], background['U_int_matrix'], background['m2'])
    print(f'[engine] N = {engine.N} fields: the h-ODE with its Born orders in U_int, '
          f'{8 * engine.N * engine.N} equations per branch and wave, the waves '
          f'of a slice solved together')
    # the stamps of every slice of this process: the stored keys that
    # read_band_tables compares
    provenance = dict(
        m2=background['m2'],
        rtol=float(engine.rtol), atol=float(engine.atol),
        bounce_sha=bounce_fingerprint(args.bounce_npz),
        potential_id=potential_id(background['m2'], background['params'],
                                  background['fields']),
        code_version=VGENERAL_PHI_ENGINE_VERSION)
    for s2 in s2_values:
        _run_slice(engine, args, provenance, s2)


if __name__ == '__main__':
    main()
