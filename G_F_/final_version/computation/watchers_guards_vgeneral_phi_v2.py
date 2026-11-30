"""watchers_guards_vgeneral_phi_v2.py -- the watchers and guards of the
numerical cutoffs s2_max, n_max and of the first wave fit_n_start of the fit
window (library of stages 1, 3, 4 and 7).  A watcher tests the partial traces
of stage 1 and decides when a cutoff, or fit_n_start, is high enough; a guard
tests it again in a later stage and aborts the run if the test fails.  Their
numbers never enter lnD_ren.

  s2_max  S2-PLATEAU (stage 1) / S2-BAACKE (stage 3): at the candidate
          cutoffs L2 = Lambda^2 at the top of the s2 grid the band sum
          follows the Baacke law
              sum_{n=2..n_max} I_n(L2) = const + baacke_c/(L2 + m_min2),
          and its predicted error after the high-s2 tail is <= eps_s2.
  fit_n_start
          N-ONSET (stage 1): |(n+1)^3 I_n(inf)/A3 - 1| <= onset_tol for
          every wave n >= fit_n_start;  N-ASYMPTOTE (stage 4; stage 1 tests
          the same before it accepts n_max): the fit coefficient a has
          |a/A3 - 1| <= a3_tol.
  n_max   N-TAIL-BOUND (stages 1, 4): the parts of the high-n tail Zcal
          that rest on the fit, |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2)
          and |a - A3| zeta(3, n_max+2), are each <= eps_n.
  s2_max  SECTOR-CUTOFF (stages 1, 7): the part of the partial traces of
          n = 0, 1 that Sigma_dang sets to zero is <= SECTOR_REMAINDER_TOL.

The analytical side, two moments of tr[U_int^3] along the bounce
(analytic_moments):
    A3       =  (1/16) Int_0^inf dr r^5 tr[U_int^3]   (I_n(inf) -> A3/(n+1)^3),
    baacke_c = -(1/48) Int_0^inf dr r^3 tr[U_int^3]   (-baacke_c/(L2 + m_min2)
               is the high-s2 tail at Born order 3 in U_int, summed over all
               waves).
Stage 1 aborts when tr[U_int^3] vanishes at every radius or one of them
cancels (tr[U_int^3] changes sign along the bounce), so both are nonzero
here.  This module reads and writes no file.
"""
import numpy as np
from scipy.special import zeta


# --------------------------------------------------------------------------- #
#  The two moments of tr[U_int^3], the analytical side of the watchers        #
# --------------------------------------------------------------------------- #
def analytic_moments(R, U_int3_trace):
    """The moments of tr[U_int^3] that the watchers compare with,
        A3       =  (1/16) Int_0^inf dr r^5 tr[U_int^3],
        baacke_c = -(1/48) Int_0^inf dr r^3 tr[U_int^3],
    and A3_scale, baacke_c_scale, the same integrals of |tr[U_int^3]|:
    tr[U_int^3] can change sign along the bounce, and |A3|/A3_scale,
    |baacke_c|/baacke_c_scale tell a small moment from a cancelled one --
    unless tr[U_int^3] vanishes at every radius: then all four are round-off
    and the two ratios say nothing.  Trapezoidal rule on the radial grid R
    (up to r_max).  Returns dict(A3, A3_scale, baacke_c, baacke_c_scale)."""
    R = np.asarray(R, float)
    U_int3_trace = np.asarray(U_int3_trace, float)
    A3 = np.trapezoid(R**5 * U_int3_trace, R) / 16.0
    A3_scale = np.trapezoid(R**5 * np.abs(U_int3_trace), R) / 16.0
    baacke_c = -np.trapezoid(R**3 * U_int3_trace, R) / 48.0
    baacke_c_scale = np.trapezoid(R**3 * np.abs(U_int3_trace), R) / 48.0
    return dict(A3=float(A3), A3_scale=float(A3_scale), baacke_c=float(baacke_c),
                baacke_c_scale=float(baacke_c_scale))


# --------------------------------------------------------------------------- #
#  WATCHER S2-PLATEAU / GUARD S2-BAACKE  (quantity: s2_max)                   #
# --------------------------------------------------------------------------- #
def watch_s2_plateau(s2_cutoff_candidates, band_sum_with_high_s2_tail, band_sum_to_cutoff, baacke_c,
                     baacke_c_scale, m_min2):
    """WATCHER S2-PLATEAU (decides s2_max).  At the candidate cutoffs L2 =
    Lambda^2 of the s2 integrals, s2_cutoff_candidates (the last nodes of
    the s2 grid of the band, the last one s2_max), the two band sums are
        band_sum_to_cutoff(L2)         = sum_{n=2..n_max} I_n(L2),
        band_sum_with_high_s2_tail(L2) = sum_{n=2..n_max} [I_n(L2) + T_n(L2)].
    With x = 1/(L2 + m_min2) and baacke_envelope = |baacke_c| x, two
    least-squares slopes over the candidates:
        baacke_c_measured   = d band_sum_to_cutoff/dx, which the Baacke law
                              band_sum_to_cutoff = const + baacke_c x
                              predicts to be baacke_c;
        completed_sum_drift = |slope of band_sum_with_high_s2_tail against
                              baacke_envelope|, the dependence on the cutoff
                              that the high-s2 tail leaves.
    Returns dict(
        baacke_c_miss     = |baacke_c_measured - baacke_c|/baacke_c_scale,
        s2_trunc_err_pred = completed_sum_drift baacke_envelope(s2_max), the
                            predicted change of the band sum with its high-s2
                            tail if the cutoff went from s2_max to infinity,
        completed_sum_drift, baacke_envelope = baacke_envelope(s2_max)).
    band_candidate_sums gives at least 3 candidates on a grid of at least 5
    nodes (two neighboring nodes differ by a factor <= 1.25, and it takes
    the nodes s2 >= 0.35 s2_max from the third node on); with fewer the
    watcher cannot decide: miss nan, error inf (stage 1 then extends the
    grid, the guard aborts)."""
    s2_cutoff_candidates = np.asarray(s2_cutoff_candidates, float)
    band_sum_with_high_s2_tail = np.asarray(band_sum_with_high_s2_tail, float)
    band_sum_to_cutoff = np.asarray(band_sum_to_cutoff, float)
    if s2_cutoff_candidates.size < 3:
        return dict(s2_trunc_err_pred=np.inf, baacke_c_miss=np.nan, completed_sum_drift=np.inf,
                    baacke_envelope=np.inf)
    # polyfit(x, y, 1)[0] = the least-squares slope dy/dx
    x = 1.0 / (s2_cutoff_candidates + m_min2)
    baacke_envelope = abs(baacke_c) * x
    baacke_c_measured = float(np.polyfit(x, band_sum_to_cutoff, 1)[0])
    completed_sum_drift = abs(float(np.polyfit(baacke_envelope, band_sum_with_high_s2_tail, 1)[0]))
    s2_trunc_err_pred = completed_sum_drift * baacke_envelope[-1]
    # the miss is measured in units of baacke_c_scale, not of |baacke_c|: the
    # corrections to the slope from the finite band (n <= n_max, finite
    # cutoff) scale with |tr[U_int^3]|, so a partly cancelled baacke_c is not
    # judged by its own small size
    baacke_c_miss = abs(baacke_c_measured - baacke_c) / baacke_c_scale
    return dict(s2_trunc_err_pred=float(s2_trunc_err_pred), baacke_c_miss=baacke_c_miss,
                completed_sum_drift=float(completed_sum_drift), baacke_envelope=float(baacke_envelope[-1]))


# The Baacke law holds when |baacke_c_measured - baacke_c| <= BAACKE_MISS_TOL
# baacke_c_scale.  A tolerance, not a match: baacke_c/(L2 + m_min2) is the
# leading term of the sum over all waves with the one mass m_min2, while the
# band holds the waves n = 2..n_max at a finite cutoff.  For a tr[U_int^3] of
# one sign (baacke_c_scale = |baacke_c|) the test is 0.5 <=
# baacke_c_measured/baacke_c <= 1.5; for a strongly cancelled baacke_c
# (|baacke_c| < baacke_c_scale/2) a slope of the other sign also passes.
BAACKE_MISS_TOL = 0.5


def baacke_law_holds(plateau):
    """True when the band sum follows the Baacke law, baacke_c_miss <=
    BAACKE_MISS_TOL (`plateau` from watch_s2_plateau); False when the
    watcher could not decide (miss nan)."""
    return plateau['baacke_c_miss'] <= BAACKE_MISS_TOL


def guard_s2_baacke(plateau, eps_s2):
    """GUARD S2-BAACKE: aborts unless the band at its cutoff s2_max meets the
    two conditions of watcher S2-PLATEAU (`plateau` from watch_s2_plateau on
    the final band): the Baacke law holds, and s2_trunc_err_pred <= eps_s2."""
    if not baacke_law_holds(plateau):
        raise RuntimeError(
            f"[ABORT S2-BAACKE] the band sum does not follow the Baacke law "
            f"at this cutoff: |baacke_c_measured - baacke_c| / baacke_c_scale "
            f"= {plateau['baacke_c_miss']:.3f}, not within "
            f"{BAACKE_MISS_TOL:g}.  The law holds for the sum over all waves; "
            f"at s2_max it is carried by the waves up to about n + 1 = "
            f"r_w sqrt(s2_max + m_min2), where the centrifugal term "
            f"(n+1)^2/r_w^2 at the bubble wall reaches s2_max + m_min2: "
            f"raise n_max if the band ends below that wave, else "
            f"raise s2_max (the s2 grid has not reached the asymptotic "
            f"regime yet).")
    if plateau['s2_trunc_err_pred'] > eps_s2:
        raise RuntimeError(
            f"[ABORT S2-BAACKE] predicted remaining s2-truncation error "
            f"s2_trunc_err_pred = completed_sum_drift x envelope = {plateau['completed_sum_drift']:.2e} x "
            f"{plateau['baacke_envelope']:.3f} = {plateau['s2_trunc_err_pred']:.2e} > eps_s2 = "
            f"{eps_s2:g} -- s2_max is too low for this potential.")


# --------------------------------------------------------------------------- #
#  WATCHER N-ONSET / GUARD N-ASYMPTOTE  (quantity: fit_n_start, the fit window)
# --------------------------------------------------------------------------- #
def watch_n_onset(band_n, I_n_inf, A3, onset_tol):
    """WATCHER N-ONSET (decides fit_n_start, the first wave of the fit window):
    the first wave of band_n from which on every wave has
        |(n+1)^3 I_n(inf)/A3 - 1| <= onset_tol.
    The leading term A3/(n+1)^3 alone suffices for this test: the other
    terms of the fit function are smaller by 1/(n+1)^2 and more.  Returns
    fit_n_start, or None when no wave qualifies yet (the band needs higher
    waves)."""
    nu3_I_n_inf_over_A3 = (np.asarray(band_n, float) + 1.0) ** 3 * np.asarray(I_n_inf, float) / A3
    dev = np.abs(nu3_I_n_inf_over_A3 - 1.0)
    agrees = dev <= onset_tol
    # the first wave from which on all higher waves agree
    for i in range(len(band_n)):
        if agrees[i:].all():
            return int(band_n[i])
    return None


def guard_n_asymptote(fit_a, A3, a3_tol):
    """GUARD N-ASYMPTOTE: aborts unless the fit coefficient a agrees with the
    analytical coefficient A3, |a/A3 - 1| <= a3_tol (the term (n+1)^-3 of
    I_n(inf) comes from Born order 3 in U_int alone, with coefficient
    A3): the fit window must lie where I_n(inf) follows the fit function."""
    dev = abs(fit_a / A3 - 1.0)
    if dev > a3_tol:
        raise RuntimeError(
            f"[ABORT N-ASYMPTOTE] fitted a = {fit_a:.5g} deviates from the "
            f"analytic A3 = {A3:.5g} by {100*dev:.1f}% > {100*a3_tol:.0f}% -- "
            f"the fit window is not on the I_n(inf) asymptote; raise n_max "
            f"(or inspect the high-s2 tail).")


# --------------------------------------------------------------------------- #
#  WATCHER + GUARD N-TAIL-BOUND  (quantity: n_max)                            #
# --------------------------------------------------------------------------- #
def watch_n_max_needed(fit_b, fit_c, eps_n):
    """WATCHER N-TAIL-BOUND, the next n_max: the smallest n_max with
        |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2) <= eps_n
    for the fit coefficients b, c of the present fit window.  The left side
    falls monotonically to 0 as n_max grows, so the search ends for every
    eps_n > 0."""
    if not eps_n > 0.0:
        raise RuntimeError(f'[ABORT N-TAIL-BOUND] eps_n = {eps_n:g} must be > 0.')
    n_max = 0
    while abs(fit_b) * zeta(5, n_max + 2.0) + abs(fit_c) * zeta(7, n_max + 2.0) > eps_n:
        n_max += 1
    return n_max


def leading_zeta_shift(fit_a, A3, n_max):
    """|a - A3| zeta(3, n_max+2): the change of the high-n tail
        Zcal = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2)
    when the analytical coefficient A3 replaces the fit coefficient a (A3 is
    the exact coefficient of (n+1)^-3 in I_n(inf), from Born order 3 in
    U_int)."""
    return abs(fit_a - A3) * float(zeta(3, n_max + 2.0))


def guard_n_tail_bound(subleading_zeta_bound, leading_shift, eps_n):
    """GUARD N-TAIL-BOUND: aborts unless the two parts of Zcal that rest on
    the fit are each at most eps_n at the final n_max: the b and c terms,
    subleading_zeta_bound = |b| zeta(5, n_max+2) + |c| zeta(7, n_max+2), and
    leading_shift = |a - A3| zeta(3, n_max+2) (leading_zeta_shift)."""
    if subleading_zeta_bound > eps_n:
        raise RuntimeError(
            f"[ABORT N-TAIL-BOUND] the bound on the b and c terms of Zcal, "
            f"|b| zeta5 + |c| zeta7 = {subleading_zeta_bound:.2e} > eps_n = "
            f"{eps_n:g} at this n_max -- these terms of the high-n tail rest "
            f"on the fit alone and are not yet small enough; raise n_max.")
    if leading_shift > eps_n:
        raise RuntimeError(
            f"[ABORT N-TAIL-BOUND] the misfit of the leading coefficient "
            f"moves the tail by |a - A3| zeta3 = {leading_shift:.2e} > eps_n = "
            f"{eps_n:g} at this n_max -- the fitted a is not close enough to "
            f"the analytic A3 for a tail of this size; raise n_max (or start "
            f"the fit window at a higher wave).")


# --------------------------------------------------------------------------- #
#  SECTOR-CUTOFF  (quantity: s2_max of the dangerous partial waves n = 0, 1)  #
#  (its watcher runs in stage 1, its guard in stage 7)                        #
# --------------------------------------------------------------------------- #
# SECTOR-CUTOFF: the limit on the part of the partial traces of n = 0, 1 that
# Sigma_dang sets to zero,
#     sum_{n=0,1} Int_{s2_max}^inf ds2 |G_partial_trace_n_geq3(n, s2)|
# (the sum of the two estimates of sector_high_s2_remainder_bound).
SECTOR_REMAINDER_TOL = 1e-3


def sector_high_s2_remainder_bound(s2_sector, G_partial_trace_n_geq3):
    """SECTOR-CUTOFF estimate for one dangerous partial wave n = 0 or 1 of
    the part of its partial trace above the cutoff s2_max = s2_sector[-1],
    which Sigma_dang sets to zero:
        Int_{s2_max}^inf ds2 |G_partial_trace_n_geq3(n, s2)|
    (lnD_ren depends on the cutoff as d lnD_ren/d s2_max =
    -G_partial_trace_n_geq3(n, s2_max)).  Above s2_max, |G_partial_trace_n_geq3|
    is continued by the power law |G_partial_trace_n_geq3(s2_max)|
    (s2/s2_max)^p, so the estimate is
        |G_partial_trace_n_geq3(s2_max)| s2_max/(-(p+1)),   p < -1.
    p is fitted to ln|G_partial_trace_n_geq3| against ln s2 on two windows of
    nodes, s2 >= 0.1 s2_max and s2 >= 0.2 s2_max, both starting at least at
    twice the s2 of the first node after the last sign change of the partial
    trace (near a zero of the partial trace no power law holds).  A window
    counts when it holds at least 3 nodes, its fit lies within 0.5 of
    ln|G_partial_trace_n_geq3| at every node and p < -1.  Stage 1 applies
    this on the s2 grid of the band, stage 7 on the s2 grids of the sectors
    (stages 2a, 2b): the two estimates differ a little, so a run close to the
    limit can pass the watcher and fail the guard.  Returns (the larger
    estimate of the two windows, inf if none counts; its p;
    |G_partial_trace_n_geq3(s2_max)|; the largest ln-residual of the fits)."""
    s2 = np.asarray(s2_sector, float)
    G_partial_trace_n_geq3 = np.asarray(G_partial_trace_n_geq3, float)
    abs_G_partial_trace_n_geq3 = np.abs(G_partial_trace_n_geq3)
    s2_max = s2[-1]
    if not np.isfinite(G_partial_trace_n_geq3[-1]):  # no amplitude at the cutoff: no estimate
        return float('inf'), 0.0, float('nan'), float('inf')
    # the partial trace may change sign (across its pole, and where its low-s2
    # part and its Born order 3 in U_int differ in sign): next to a zero
    # ln|G_partial_trace_n_geq3| dives to -inf and no power law fits, so the
    # windows start at twice the s2 of the first node after the last sign
    # change.
    # The signs are compared on the finite nonzero nodes (a band node exactly
    # on a pole stores NaN; a node exactly at zero has no sign)
    nonzero = np.flatnonzero(np.isfinite(G_partial_trace_n_geq3)
                             & (G_partial_trace_n_geq3 != 0.0))
    sign_changes = np.flatnonzero(np.diff(np.sign(G_partial_trace_n_geq3[nonzero])) != 0.0)
    s2_fit_start = 2.0 * s2[nonzero[sign_changes[-1] + 1]] if sign_changes.size else 0.0
    usable_bounds, decay_powers, max_log_resids = [], [], []
    for frac in (0.1, 0.2):
        in_window = (s2 >= max(frac * s2_max, s2_fit_start)) & (abs_G_partial_trace_n_geq3 > 0.0)
        if in_window.sum() < 3:
            continue
        log_s2, log_abs_G_partial_trace_n_geq3 = (np.log(s2[in_window]),
                                                  np.log(abs_G_partial_trace_n_geq3[in_window]))
        decay_power, log_intercept = np.polyfit(log_s2, log_abs_G_partial_trace_n_geq3, 1)
        resid = float(np.max(np.abs(log_abs_G_partial_trace_n_geq3
                                    - (decay_power * log_s2 + log_intercept))))
        decay_powers.append(float(decay_power))
        max_log_resids.append(resid)
        if resid > 0.5 or decay_power >= -1.0:
            continue                     # misfit, or not integrable (p >= -1)
        # Int_{s2_max}^inf ds2 |G_partial_trace_n_geq3(s2_max)| (s2/s2_max)^p
        #     = |G_partial_trace_n_geq3(s2_max)| s2_max/(-(p+1))
        usable_bounds.append(
            (abs_G_partial_trace_n_geq3[-1] * s2_max / (-(decay_power + 1.0)),
             float(decay_power)))
    if not max_log_resids:               # no window holds 3 nonzero nodes
        return float('inf'), 0.0, float(abs_G_partial_trace_n_geq3[-1]), float('inf')
    if not usable_bounds:
        return (float('inf'), decay_powers[0], float(abs_G_partial_trace_n_geq3[-1]),
                max(max_log_resids))
    remainder_bound, decay_power = max(usable_bounds)   # the larger estimate
    return (float(remainder_bound), decay_power, float(abs_G_partial_trace_n_geq3[-1]),
            max(max_log_resids))
