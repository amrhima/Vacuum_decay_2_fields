"""pipeline_quadrature_vgeneral_phi_v2.py -- library of stages 1, 2a, 2b, 3
and 4 and of the figures: the s2 integrals of the partial traces
    G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2)
(the traced Green's function of the partial wave n without its terms of
Born order 0, 1 and 2 in U_int, the degeneracy (n+1)^2 included) and their two
analytical tails.

The band, the partial waves n = 2..n_max:
    I_n(s2_max) = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2),
    T_n(s2_max) = -Int_{s2_max}^inf ds2 G_partial_trace_n_geq3(n, s2)
                = -G_partial_trace_n_geq3(n, s2_max) R_n     (the high-s2 tail),
    I_n(inf)    = I_n(s2_max) + T_n(s2_max),
    Zcal        = sum_{n > n_max} I_n(inf)                (the high-n tail)
                = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2),
    with a, b, c from the fit function, fitted on the fit window
    n = fit_n_start..n_max,
    I_n(inf)    = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7.
The sectors, the two dangerous partial waves n = 0, 1:
    Delta_n     = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3(n, s2)
                                       - (n+1)^2/(omega2_n0 + s2)],
    omega2_n0   = the eigenvalue of the dangerous mode: omega2_00, omega2_10.
Functions: I_n_from_G_partial_trace_n (the s2 integral of a partial trace),
high_s2_tail (T_n), band_candidate_sums (I_n, T_n, I_n(inf) and the band sums
at the candidate cutoffs), high_n_fit (a, b, c, Zcal), adaptive_sector_integral
(Delta_n).

The module opens no file: the stages hand in G_partial_trace_n_geq3 (the band
slices; for a sector the engine itself), R, U_int3_trace and m_min2
(load_background) and omega2_n0, and store what the functions return.
"""
import time
import numpy as np
from scipy.integrate import simpson
from scipy.special import zeta

from pipeline_helpers_vgeneral_phi_v2 import require_finite


# --------------------------------------------------------------------------- #
#  The s2 integral of a partial trace                                         #
# --------------------------------------------------------------------------- #
def I_n_from_G_partial_trace_n(s2, G_partial_trace_n):
    """-Int_0^{s2[-1]} ds2 G_partial_trace_n(s2) on the grid s2 (ascending,
    s2[0] > 0; the last axis of G_partial_trace_n runs over its nodes).
    G_partial_trace_n = G_partial_trace_n_geq3(n, s2) of a band wave gives
    I_n(s2_max); a sector hands in its G_partial_trace_n_geq3_sub.
    The minus sign: Jbar(s2) = ln[det M(s2) / det M^v(s2)] has dJbar/ds2 =
    Gbar(s2) - Gbar^v(s2), and its part of Born order >= 3 in U_int vanishes for
    s2 -> inf, so at s2 = 0 that part is -Int_0^inf ds2 Gbar^(k>=3)(s2).
    Over the grid the integral is done by Simpson's rule in u = ln s2,
        Int ds2 G_partial_trace_n(s2) = Int du s2 G_partial_trace_n(s2),
    because s2 G_partial_trace_n(s2) varies smoothly in u over the many
    decades of s2 that the grid spans (the nodes need not be equally spaced
    in u); the part [0, s2[0]] below the grid is added by low_s2_strip."""
    s2 = np.asarray(s2, float)
    G_partial_trace_n = np.asarray(G_partial_trace_n, float)
    if (s2.ndim != 1 or s2.size < 3 or not np.all(np.isfinite(s2))
            or s2[0] <= 0.0 or np.any(np.diff(s2) <= 0.0)):
        raise RuntimeError('[ABORT] I_n_from_G_partial_trace_n needs an ascending 1-D s2 '
                           'grid of finite values > 0 with >= 3 points.')
    integral_on_grid = simpson(G_partial_trace_n * s2, x=np.log(s2), axis=-1)
    return -(integral_on_grid + low_s2_strip(s2, G_partial_trace_n))


def low_s2_strip(s2, G_partial_trace_n, s2_to=None):
    """Int_0^{s2[0]} ds2 G_partial_trace_n(s2), the part of the s2 integral
    below the lowest node of the grid: the exact integral of the parabola
    through the three lowest nodes.  The parabola is continued below s2[0], so
    G_partial_trace_n must be smooth there: G_partial_trace_n_geq3 of a band
    wave has no pole at s2 >= 0, and a sector hands in
    G_partial_trace_n_geq3_sub, its dangerous mode contribution subtracted.
    s2_to <= s2[2] (one value, or an array of them for one partial wave)
    ends the integral at s2_to instead of at s2[0]: the part below s2_to,
    for the figures against the cutoff Lambda^2."""
    x0, x1, x2 = float(s2[0]), float(s2[1]), float(s2[2])   # the three lowest nodes
    x = x0 if s2_to is None else np.asarray(s2_to, float)   # the upper limit

    def moment(a, b):                  # Int_0^x ds2 (s2 - a)(s2 - b)
        return x**3 / 3.0 - 0.5 * (a + b) * x**2 + a * b * x

    # the parabola through the three values of G_partial_trace_n is
    # sum_k G_partial_trace_n[..., k] L_k(s2), L_k the parabola that is 1 at
    # node k and 0 at the other two nodes; w_k = Int_0^x ds2 L_k(s2)
    w0 = moment(x1, x2) / ((x0 - x1) * (x0 - x2))
    w1 = moment(x0, x2) / ((x1 - x0) * (x1 - x2))
    w2 = moment(x0, x1) / ((x2 - x0) * (x2 - x1))
    return (w0 * G_partial_trace_n[..., 0] + w1 * G_partial_trace_n[..., 1]
            + w2 * G_partial_trace_n[..., 2])


# --------------------------------------------------------------------------- #
#  The high-s2 tail T_n and the band at the candidate cutoffs                 #
# --------------------------------------------------------------------------- #
# GUARD SHAPE-RATIO: the denominator moment_r7 of R_n counts as cancelled when
# |moment_r7| is less than this fraction of moment_r7_abs, the same integral
# over |tr[U_int^3]| (tr[U_int^3] can change sign inside the bubble wall).
MOMENT_R7_REL_TOL = 0.05


def _R_n_moments(nu_values, s2, m_min2, R, U_int3_trace):
    """The radial integrals of R_n at the spectral parameter s2, one entry per
    wave nu = n + 1 of nu_values:
        moment_r5     = Int dr tr[U_int^3] q^-5 = Int dr r^5 tr[U_int^3] chi^-5,
        moment_r7     = Int dr tr[U_int^3] q^-7 = Int dr r^7 tr[U_int^3] chi^-7,
        moment_r7_abs = Int dr |tr[U_int^3]| q^-7,
        q(r) = sqrt(nu^2/r^2 + m_min2 + s2),   chi(r) = r q(r).
    The code integrates the chi form, which is finite at r = 0."""
    chi = np.sqrt(np.asarray(nu_values, float)[:, None] ** 2
                  + (s2 + m_min2) * R**2)          # (waves, radii)
    integrand_r5_chi5 = R**5 * U_int3_trace * chi**-5
    integrand_r7_chi7 = R**7 * U_int3_trace * chi**-7
    return (np.trapezoid(integrand_r5_chi5, R, axis=-1),
            np.trapezoid(integrand_r7_chi7, R, axis=-1),
            np.trapezoid(np.abs(integrand_r7_chi7), R, axis=-1))


def high_s2_tail(nu_values, s2_cutoff, m_min2, R, U_int3_trace,
                 G_partial_trace_n_geq3_at_cutoff, quiet=False, s2_from=None):
    """The high-s2 tail T_n = -Int_{s2_cutoff}^inf ds2 G_partial_trace_n_geq3(n, s2)
    of every wave nu = n + 1 of nu_values.  Above the cutoff
    G_partial_trace_n_geq3 is taken to follow its Born order 3 in U_int
    (uniform expansion of the free Green's function, the smallest mass m_min2
    for every field component),
        G_partial_trace_n_born_order_3(n, s2) = -(5/32) nu^2 Int dr tr[U_int^3] q^-7,
        q(r) = sqrt(nu^2/r^2 + m_min2 + s2),
    times the constant
        A_n = G_partial_trace_n_geq3_at_cutoff / G_partial_trace_n_born_order_3(n, s2_cutoff),
    so that it starts at the computed
    G_partial_trace_n_geq3_at_cutoff = G_partial_trace_n_geq3(n, s2_cutoff).
    With Int_{s2_cutoff}^inf ds2 q^-7 = (2/5) q_max^-5, q_max = q at s2_cutoff:
        T_n = -G_partial_trace_n_geq3_at_cutoff R_n,
        R_n = (2/5) Int dr tr[U_int^3] q_max^-5 / Int dr tr[U_int^3] q_max^-7
            = (2/5) moment_r5 / moment_r7.
    R_n can be negative: tr[U_int^3] can change sign inside the bubble wall.
    GUARD SHAPE-RATIO: where the denominator moment_r7 cancels
    (MOMENT_R7_REL_TOL), G_partial_trace_n_born_order_3(n, s2_cutoff) is close
    to zero and A_n is not usable.  Such a wave takes A_n = 1, the limit of A_n
    for n -> inf,
        T_n = -Int_{s2_cutoff}^inf ds2 G_partial_trace_n_born_order_3(n, s2)
            = (nu^2/16) moment_r5,
    and is flagged in `repaired`; the run aborts when this happens for every
    wave.
    s2_from >= s2_cutoff starts the s2 integral at s2_from (moment_r5 is
    taken there): the part of the tail above s2_from, for the figures against
    the cutoff Lambda^2.  quiet=True does not print the repaired waves.
    Returns (T_n, repaired)."""
    nu_values = np.asarray(nu_values, float)
    G_partial_trace_n_geq3_at_cutoff = np.asarray(G_partial_trace_n_geq3_at_cutoff, float)
    moment_r5, moment_r7, moment_r7_abs = _R_n_moments(
        nu_values, s2_cutoff, m_min2, R, U_int3_trace)
    if s2_from is not None:           # the s2 integral starts above the cutoff
        moment_r5 = _R_n_moments(nu_values, s2_from, m_min2, R, U_int3_trace)[0]
    R_n = (2.0 / 5.0) * moment_r5 / moment_r7
    moment_r7_survival_fraction = np.abs(moment_r7) / moment_r7_abs
    repaired = ~np.isfinite(R_n) | (moment_r7_survival_fraction < MOMENT_R7_REL_TOL)
    if repaired.all():
        raise RuntimeError(
            f'[ABORT SHAPE-RATIO] at the cutoff s2 = {s2_cutoff:g} the denominator '
            f'of R_n, Int dr tr[U_int^3] q_max^-7, cancels for every one of the '
            f'{nu_values.size} waves (largest |moment_r7|/moment_r7_abs = '
            f'{moment_r7_survival_fraction.max():.2e}, limit '
            f'{MOMENT_R7_REL_TOL:g}): the Born order 3 in U_int cannot continue '
            f'G_partial_trace_n_geq3 above the cutoff for this bounce -- inspect '
            f'tr[U_int^3].')
    T_n = -G_partial_trace_n_geq3_at_cutoff * R_n
    if repaired.any():                                 # these waves: A_n = 1
        T_n[repaired] = (nu_values**2 * moment_r5 / 16.0)[repaired]
        if not quiet:
            for k in np.flatnonzero(repaired):
                print(f'[GUARD SHAPE-RATIO] cutoff s2 = {s2_cutoff:g}, wave '
                      f'n = {int(nu_values[k])-1}: the denominator of R_n '
                      f'cancels (|moment_r7|/moment_r7_abs = '
                      f'{moment_r7_survival_fraction[k]:.2e}), R_n = '
                      f'{R_n[k]:+.6g} is not used; with A_n = 1: T_n = '
                      f'{T_n[k]:+.6g}', flush=True)
    return T_n, repaired


# The number of candidate cutoffs Lambda^2 (the last nodes of the band s2
# grid) at which band_candidate_sums forms the band sums.
N_CUTOFF_CANDIDATES = 6


def band_candidate_sums(s2_values, G_partial_trace_n_geq3_table, band_n, m_min2, R,
                        U_int3_trace):
    """The band at the candidate cutoffs L2 (Lambda^2) of the s2 integrals:
    the last N_CUTOFF_CANDIDATES nodes of the band s2 grid s2_values with
    s2 >= 0.35 s2_max; the last of them is s2_max = s2_values[-1] itself.
    With G_partial_trace_n_geq3_table[j, k]
    = G_partial_trace_n_geq3(band_n[j], s2_values[k]), per wave:
        I_n(L2)  = -Int_0^{L2} ds2 G_partial_trace_n_geq3(n, s2)   (I_n_from_G_partial_trace_n),
        T_n(L2)  = -Int_{L2}^inf ds2 G_partial_trace_n_geq3(n, s2) (high_s2_tail),
        I_n(inf) = I_n(L2) + T_n(L2).
    Returns
        s2_cutoff_candidates         the cutoffs L2,
        band_sum_to_cutoff           sum_n I_n(L2) at every L2,
        band_sum_with_high_s2_tail   sum_n [I_n(L2) + T_n(L2)] at every L2
                                     (the S2-PLATEAU watcher and the
                                     S2-BAACKE guard test these two sums),
        per_wave_at_s2_max           at L2 = s2_max, one entry per wave:
                                     I_n_s2_max = I_n(s2_max), T_n_s2_max =
                                     T_n(s2_max), I_n_inf = I_n(inf) and
                                     shape_ratio_repaired, the waves that
                                     GUARD SHAPE-RATIO repaired."""
    s2_values = np.asarray(s2_values, float)
    G_partial_trace_n_geq3_table = np.asarray(G_partial_trace_n_geq3_table, float)
    nu = np.asarray(band_n, float) + 1.0
    # the candidate cutoffs; index >= 2: an s2 integral needs three nodes
    i_cutoff_candidates = [k for k in range(2, len(s2_values))
                           if s2_values[k] >= 0.35 * s2_values[-1]][-N_CUTOFF_CANDIDATES:]
    if not i_cutoff_candidates:
        raise RuntimeError('[ABORT] the band s2 grid has fewer than 3 nodes: '
                           'no s2 integral can be done on it -- extend the '
                           's2 grid.')
    band_sum_to_cutoff, band_sum_with_high_s2_tail = [], []
    n_repaired_below_s2_max = 0
    for k in i_cutoff_candidates:
        L2 = s2_values[k]                     # the candidate cutoff Lambda^2
        at_s2_max = (k == len(s2_values) - 1)
        I_n_L2 = I_n_from_G_partial_trace_n(s2_values[:k + 1],
                                            G_partial_trace_n_geq3_table[:, :k + 1])
        # the waves that GUARD SHAPE-RATIO repairs are printed one by one at
        # s2_max only; at the cutoffs below it they are counted
        T_n_L2, repaired_L2 = high_s2_tail(nu, L2, m_min2, R, U_int3_trace,
                                           G_partial_trace_n_geq3_table[:, k],
                                           quiet=not at_s2_max)
        I_n_inf_L2 = I_n_L2 + T_n_L2
        band_sum_to_cutoff.append(float(np.sum(I_n_L2)))
        band_sum_with_high_s2_tail.append(float(np.sum(I_n_inf_L2)))
        if at_s2_max:
            per_wave_at_s2_max = dict(I_n_s2_max=I_n_L2,
                                      shape_ratio_repaired=repaired_L2,
                                      T_n_s2_max=T_n_L2, I_n_inf=I_n_inf_L2)
        else:
            n_repaired_below_s2_max += int(np.count_nonzero(repaired_L2))
    if n_repaired_below_s2_max:
        print(f'[GUARD SHAPE-RATIO] at the {len(i_cutoff_candidates) - 1} '
              f'candidate cutoffs below s2_max: {n_repaired_below_s2_max} '
              f'repaired wave(s) in all (counted once per cutoff)', flush=True)
    return (s2_values[i_cutoff_candidates], np.array(band_sum_to_cutoff),
            np.array(band_sum_with_high_s2_tail), per_wave_at_s2_max)


# --------------------------------------------------------------------------- #
#  The high-n tail Zcal                                                       #
# --------------------------------------------------------------------------- #
# GUARD N-WINDOW: the fewest partial waves the fit window [fit_n_start, n_max] may
# hold (three fit coefficients are determined from them).
N_WINDOW_MIN_WAVES = 12


def high_n_fit(band_n, I_n_inf, fit_n_start, n_max):
    """The high-n tail Zcal = sum_{n > n_max} I_n(inf).  The fit function
        I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7
    is fitted by least squares to the computed I_n(inf) of the fit window
    n = fit_n_start..n_max (I_n_inf[k] belongs to the wave band_n[k]) and summed
    over all partial waves beyond n_max with the Hurwitz zeta function
    zeta(p, n_max + 2) = sum_{n > n_max} (n+1)^-p:
        Zcal = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2).
    The three powers: the term of Born order k in U_int of I_n(inf) starts at
    (n+1)^(3-2k), k = 3, 4, 5.  a has the analytical value
    A3 = (1/16) Int dr r^5 tr[U_int^3]; b and c have none.
    GUARD N-WINDOW aborts when the fit window holds fewer than
    N_WINDOW_MIN_WAVES waves, when one of its waves is missing, or when the
    three powers cannot be told apart on it.
    Returns (a, b, c, Zcal, subleading_zeta_bound), with
    subleading_zeta_bound = |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2), a
    bound on the b and c terms of Zcal."""
    band_n = np.asarray(band_n, int)
    in_window = (band_n >= fit_n_start) & (band_n <= n_max)
    window_n = band_n[in_window]
    if window_n.size < N_WINDOW_MIN_WAVES:
        raise RuntimeError(
            f"[ABORT N-WINDOW] fit window [{fit_n_start},{n_max}] holds {window_n.size} "
            f"waves < N_WINDOW_MIN_WAVES={N_WINDOW_MIN_WAVES} -- too few to "
            f"determine a, b, c; compute higher partial waves.")
    if not np.array_equal(window_n, np.arange(fit_n_start, n_max + 1)):
        raise RuntimeError(
            f"[ABORT N-WINDOW] fit window [{fit_n_start},{n_max}] is not "
            f"contiguous ({window_n.size}/{n_max - fit_n_start + 1} waves present) -- "
            f"a missing wave would bias the fit.")
    nu_values = window_n + 1.0                       # nu = n + 1
    # one column per term of the fit function, one row per wave of the window
    nu_power_columns = np.column_stack([nu_values**-3.0, nu_values**-5.0,
                                        nu_values**-7.0])
    # The columns differ by the factors nu^2 and nu^4; each is divided by its
    # first entry so that the solver weighs the three alike (unscaled it can
    # lose the nu^-7 column, and with it c, on a window of very high waves).
    # The fit is the same; the division is undone on the coefficients.
    scale = nu_power_columns[0]
    I_n_inf_window = np.asarray(I_n_inf, float)[in_window]
    # least squares: a, b, c minimize the sum over the window of
    # [I_n(inf) - a/nu^3 - b/nu^5 - c/nu^7]^2; rank = the number of columns
    # the solver could tell apart
    fit_coeffs_scaled, _, rank, _ = np.linalg.lstsq(
        nu_power_columns / scale, I_n_inf_window, rcond=None)
    if rank < 3:
        raise RuntimeError(
            f"[ABORT N-WINDOW] on the fit window [{fit_n_start},{n_max}] the three "
            f"powers (n+1)^-3, (n+1)^-5, (n+1)^-7 cannot be told apart "
            f"(rank {rank} < 3): the window is too short or lies at too high "
            f"waves -- lower fit_n_start.")
    a, b, c = fit_coeffs_scaled / scale
    z3, z5, z7 = zeta(3, n_max + 2.0), zeta(5, n_max + 2.0), zeta(7, n_max + 2.0)
    Zcal = a * z3 + b * z5 + c * z7
    subleading_zeta_bound = abs(b) * z5 + abs(c) * z7
    return (float(a), float(b), float(c), float(Zcal),
            float(subleading_zeta_bound))


# --------------------------------------------------------------------------- #
#  The sectors n = 0, 1: the s2 grid and Delta_n                              #
# --------------------------------------------------------------------------- #
def sector_s2_lo_default(s2_min, omega2_n0):
    """The default lower end sector_s2_lo of the s2 grid of a sector: s2_min,
    the lowest node of the band s2 grid, below which the partial traces of the
    band and the G_partial_trace_n_geq3_sub of a sector are smooth -- lowered to
    |omega2_n0|/10 when s2_min < |omega2_n0| < 10 s2_min, so that the scale
    |omega2_n0| of the subtracted dangerous mode contribution lies a decade
    above the lower end, on the grid and not in the part [0, sector_s2_lo]
    that low_s2_strip adds.
    The grid starts no lower: for the zero mode (omega2_10 ~ 0) the partial
    trace has its pole at s2 ~ 0, and an error dp of the h-ODE solve in the
    position of that pole leaves 4 dp/s2^2 in G_partial_trace_n_geq3_sub, two
    digits more per decade towards s2 = 0."""
    sector_s2_lo = float(s2_min)
    if abs(float(omega2_n0)) > sector_s2_lo:
        sector_s2_lo = min(sector_s2_lo, abs(float(omega2_n0)) / 10.0)
    return float(sector_s2_lo)


def sector_s2_grid(sector_s2_lo, s2_max, n_nodes, pole):
    """The s2 grid of a sector on [sector_s2_lo, s2_max].  pole = -omega2_n0
    is the s2-value s2_z of the isolated pole of the partial trace, where the
    dangerous mode contribution (n+1)^2/(omega2_n0 + s2) diverges.
    Plain grid (the pole outside the range, or closer than pole/100 to one of
    its ends): n_nodes nodes, geometric in s2.
    Pole-clustered grid (the pole inside): (n_nodes + 1)/2 nodes below and as
    many above the pole, geometric in the distance |s2 - pole|.  The
    innermost ones lie at the distance pole_clearance = pole/100: next to the
    pole G_partial_trace_n_geq3_sub is the difference of two terms that grow
    like 1/|s2 - pole|, and closer to it the difference would lose its digits.
    n_nodes is 1 mod 4 (adaptive_sector_integral): the plain grid and each
    side of the pole then hold an odd number of nodes, and the grid of every
    second node keeps the end nodes and the two innermost ones.  The last
    node is s2_max exactly: there the term -(n+1)^2 ln(omega2_n0 + s2_max) of
    Sigma_dang continues the subtracted contribution.
    Returns (s2_sector, i_above_pole): i_above_pole is the index of the first
    node above the pole, None on a plain grid."""
    s2_max = float(s2_max)
    n_nodes = int(n_nodes)
    if not 0.0 < sector_s2_lo < s2_max:
        raise RuntimeError(
            f'[ABORT SECTOR-GRID] the sector s2 grid needs 0 < sector_s2_lo < '
            f's2_max (sector_s2_lo = {sector_s2_lo:g}, s2_max = {s2_max:g}).')
    if n_nodes < 61:
        raise RuntimeError('[ABORT SECTOR-NODES] --sector-nodes must be >= 61.')
    pole_clearance = 1e-2 * pole      # distance of the innermost nodes from the pole
    plain = not (sector_s2_lo + pole_clearance < pole < s2_max - pole_clearance)
    if plain:
        s2_sector = np.geomspace(sector_s2_lo, s2_max, n_nodes)
        i_above_pole = None
    else:
        n_each = (n_nodes + 1) // 2  # nodes below the pole = nodes above it
        s2_below_pole = (pole - np.geomspace(pole_clearance, pole - sector_s2_lo, n_each))[::-1]
        s2_below_pole[0] = sector_s2_lo      # sector_s2_lo exactly (the line above rounds)
        s2_above_pole = pole + np.geomspace(pole_clearance, s2_max - pole, n_each)
        s2_above_pole[-1] = s2_max           # s2_max exactly
        s2_sector = np.concatenate([s2_below_pole, s2_above_pole])
        i_above_pole = int(len(s2_below_pole))
    return s2_sector, i_above_pole


def _sector_integral_pole_split(s2_sector, G_partial_trace_n_geq3_sub, i_above_pole, pole):
    """-Int_0^{s2_max} ds2 G_partial_trace_n_geq3_sub(s2) on a pole-clustered
    grid.  Below and above the pole the nodes are geometric in the distance to
    the pole, so each part is integrated by Simpson's rule in u = ln|s2 - pole|,
        Int ds2 G_partial_trace_n_geq3_sub = Int du (s2 - pole) G_partial_trace_n_geq3_sub;
    the interval between the two innermost nodes,
    [pole - pole_clearance, pole + pole_clearance], by the trapezoid of these
    two nodes; and [0, sector_s2_lo] by low_s2_strip."""
    s2_below_pole, s2_above_pole = s2_sector[:i_above_pole], s2_sector[i_above_pole:]
    G_partial_trace_n_geq3_sub_below, G_partial_trace_n_geq3_sub_above = (
        G_partial_trace_n_geq3_sub[:i_above_pole], G_partial_trace_n_geq3_sub[i_above_pole:])
    I_below = simpson(G_partial_trace_n_geq3_sub_below * (s2_below_pole - pole),
                      x=np.log(pole - s2_below_pole))
    I_above = simpson(G_partial_trace_n_geq3_sub_above * (s2_above_pole - pole),
                      x=np.log(s2_above_pole - pole))
    I_across_pole = (0.5 * (G_partial_trace_n_geq3_sub_below[-1]
                            + G_partial_trace_n_geq3_sub_above[0])
                     * (s2_above_pole[0] - s2_below_pole[-1]))
    return -(I_below + I_above + I_across_pole
             + low_s2_strip(s2_sector, G_partial_trace_n_geq3_sub))


def sector_partial_traces_of_wave(engine, n, s2_sector, solved_partial_traces):
    """The partial traces of the partial wave n at the nodes of the sector s2
    grid, from the engine; the nodes not solved before are solved together, in
    one G_partial_traces call:
        G_partial_trace_n_geq3  = Gbar^(k>=3)_n(s2), the partial trace from
                                  which Delta_n is integrated,
        G_partial_traces        = the arrays G_partial_trace_n_minus_fv,
                                  G_partial_trace_n_born_order_1,
                                  G_partial_trace_n_born_order_2,
                                  G_partial_trace_n_fv of the same solves (the
                                  sector stage stores them).
    solved_partial_traces = {s2: the partial traces at that node} holds every
    node solved so far for this wave: a grid with doubled node number contains
    the previous grid, and its old nodes are read from here instead of being
    solved again.
    Returns (G_partial_trace_n_geq3, G_partial_traces)."""
    n_nodes = len(s2_sector)
    G_partial_trace_n_keys = ('G_partial_trace_n_minus_fv', 'G_partial_trace_n_born_order_1',
                              'G_partial_trace_n_born_order_2', 'G_partial_trace_n_fv')
    # the five partial traces kept per node
    partial_trace_keys = ('G_partial_trace_n_geq3', *G_partial_trace_n_keys)
    G_partial_trace_n_geq3 = np.empty(n_nodes)
    G_partial_traces = {key: np.empty(n_nodes) for key in G_partial_trace_n_keys}
    t_start = time.time()
    # new_nodes: the nodes that are not in solved_partial_traces yet, solved
    # together by one G_partial_traces call (each partial trace returned as an
    # array over them)
    new_nodes = [float(s2_node) for s2_node in s2_sector
                 if float(s2_node) not in solved_partial_traces]
    if new_nodes:
        partial_traces_at_new_nodes = engine.G_partial_traces(n, new_nodes)
        for k, s2_node in enumerate(new_nodes):
            solved_partial_traces[s2_node] = {key: partial_traces_at_new_nodes[key][k]
                                              for key in partial_trace_keys}
    for k, s2_node in enumerate(s2_sector):
        partial_traces_at_node = solved_partial_traces[float(s2_node)]
        G_partial_trace_n_geq3[k] = float(partial_traces_at_node['G_partial_trace_n_geq3'])
        for key in G_partial_trace_n_keys:
            G_partial_traces[key][k] = float(partial_traces_at_node[key])
    print(f'       [SECTOR n={n}] {len(new_nodes)} new node(s) of {n_nodes} solved '
          f'[{time.time()-t_start:.0f}s]', flush=True)
    require_finite(G_partial_trace_n_geq3, f'[ABORT SECTOR-TRACE] non-finite '
                   f'G_partial_trace_n_geq3(n={n}, s2) on the sector s2 grid')
    return G_partial_trace_n_geq3, G_partial_traces


def pole_subtracted_sector_integral(n, omega2_n0, s2_sector, G_partial_trace_n_geq3,
                                    i_above_pole):
    """Delta_n of the dangerous partial wave n from its partial trace
    G_partial_trace_n_geq3 on the sector s2 grid:
        P_partial_trace_n          = (n+1)^2/(omega2_n0 + s2),
        G_partial_trace_n_geq3_sub = G_partial_trace_n_geq3 - P_partial_trace_n,
        Delta_n                    = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3_sub.
    P_partial_trace_n = Pbar_n(s2) is the dangerous mode contribution to the
    partial trace: the negative mode contribution 1/(omega2_00 + s2) for
    n = 0, the zero mode contribution 4/(omega2_10 + s2) for n = 1;
    omega2_n0 is the eigenvalue of the mode.
    A plain grid (i_above_pole = None) is integrated by
    I_n_from_G_partial_trace_n, a pole-clustered one by
    _sector_integral_pole_split.
    Returns (G_partial_trace_n_geq3_sub, Delta_n, sector_step_meter).
    sector_step_meter = |Delta_n - Delta_n_half|, with Delta_n_half the same
    integral on every second node, estimates the error of the s2 integration."""
    deg = (n + 1.0) ** 2                     # the degeneracy (n+1)^2
    P_partial_trace_n = deg / (omega2_n0 + s2_sector)
    G_partial_trace_n_geq3_sub = G_partial_trace_n_geq3 - P_partial_trace_n
    require_finite(G_partial_trace_n_geq3_sub, '[ABORT SECTOR-POLESUB] non-finite '
                   'G_partial_trace_n_geq3_sub = '
                   'G_partial_trace_n_geq3 - (n+1)^2/(omega2_n0 + s2)')
    if i_above_pole is None:                        # plain grid
        Delta_n = float(I_n_from_G_partial_trace_n(s2_sector, G_partial_trace_n_geq3_sub))
        Delta_n_half = float(I_n_from_G_partial_trace_n(s2_sector[::2],
                                                        G_partial_trace_n_geq3_sub[::2]))
    else:                                    # pole-clustered grid
        Delta_n = float(_sector_integral_pole_split(s2_sector, G_partial_trace_n_geq3_sub,
                                                    i_above_pole, -omega2_n0))
        # every second node, below and above the pole
        below_half = np.arange(0, i_above_pole, 2)
        above_half = np.arange(i_above_pole, len(s2_sector), 2)
        half_grid_idx = np.concatenate([below_half, above_half])
        Delta_n_half = float(_sector_integral_pole_split(
            s2_sector[half_grid_idx], G_partial_trace_n_geq3_sub[half_grid_idx],
            len(below_half), -omega2_n0))
    sector_step_meter = abs(Delta_n - Delta_n_half)
    return G_partial_trace_n_geq3_sub, Delta_n, sector_step_meter


# The largest node number of a sector s2 grid, the default start of 81 nodes
# doubled (N -> 2N - 1) seven times: GUARD SECTOR-STEP aborts when the
# sector_step_meter is still above its limit and one more doubling would
# exceed it.
SECTOR_NODES_CAP = 10241


def adaptive_sector_integral(engine, n, omega2_n0, sector_s2_lo, s2_max,
                             n_nodes_start, sector_step_tol):
    """Delta_n of the dangerous partial wave n, whose dangerous mode has the
    eigenvalue omega2_n0 (omega2_00 for n = 0, omega2_10 for n = 1), on a
    sector s2 grid that is refined until the s2 integration has converged.
    One pass: the grid (sector_s2_grid), the partial traces at its nodes
    (sector_partial_traces_of_wave), Delta_n and its sector_step_meter
    (pole_subtracted_sector_integral).  While the meter is above
    sector_step_tol the node number N is doubled to 2N - 1, as long as
    2N - 1 <= SECTOR_NODES_CAP: a doubled grid contains the old one, so only
    its new nodes are solved.  GUARD SECTOR-STEP aborts when the meter is
    still above sector_step_tol and 2N - 1 > SECTOR_NODES_CAP.
    Returns (s2_sector, G_partial_trace_n_geq3, G_partial_trace_n_geq3_sub, Delta_n,
    sector_step_meter, G_partial_traces)."""
    pole = -omega2_n0              # s2_z: where the partial trace has its isolated pole
    n_nodes = int(n_nodes_start)
    n_nodes += (1 - n_nodes) % 4   # rounded up to N = 1 mod 4 (sector_s2_grid);
                                   # 2N - 1 is then 1 mod 4 as well
    # s2 -> the partial traces at that node, kept through the doublings
    solved_partial_traces = {}
    while True:
        s2_sector, i_above_pole = sector_s2_grid(sector_s2_lo, s2_max, n_nodes, pole)
        G_partial_trace_n_geq3, G_partial_traces = sector_partial_traces_of_wave(
            engine, n, s2_sector, solved_partial_traces)
        G_partial_trace_n_geq3_sub, Delta_n, sector_step_meter = pole_subtracted_sector_integral(
            n, omega2_n0, s2_sector, G_partial_trace_n_geq3, i_above_pole)
        grid_kind = 'pole-clustered' if i_above_pole is not None else 'plain'
        print(f'       [SECTOR-STEP n={n}] {sector_step_meter:.3e} (limit {sector_step_tol:g}; '
              f'{grid_kind} grid {len(s2_sector)} nodes)', flush=True)
        if sector_step_meter <= sector_step_tol:
            return (s2_sector, G_partial_trace_n_geq3, G_partial_trace_n_geq3_sub, Delta_n,
                    sector_step_meter, G_partial_traces)
        if 2 * n_nodes - 1 > SECTOR_NODES_CAP:
            raise RuntimeError(
                f'[ABORT SECTOR-STEP] sector n={n}: the s2 integral Delta_n has '
                f'not converged at {len(s2_sector)} nodes (sector_step_meter '
                f'{sector_step_meter:.3e} > {sector_step_tol:g}), and a doubled '
                f'node number 2N - 1 = {2 * n_nodes - 1} would exceed '
                f'SECTOR_NODES_CAP = {SECTOR_NODES_CAP} -- check the bounce and '
                f'the eigenvalue.')
        # 2N - 1 nodes: geomspace(lo, hi, 2N - 1)[::2] = geomspace(lo, hi, N),
        # so every node of the old grid is a node of the new one
        n_nodes = 2 * n_nodes - 1
