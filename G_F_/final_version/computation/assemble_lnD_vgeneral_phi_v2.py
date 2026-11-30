#!/usr/bin/env python3
"""assemble_lnD_vgeneral_phi_v2.py -- stage 7: the end product
    lnD_ren = ln(D'_{dim-reg,MSbar}),
the logarithm of the renormalized and projected fluctuation determinant
(dimensional regularization, MSbar scheme, renormalization scale
mu = sum_i m_i).  D' = det' M / det M^v at s2 = 0, with M and M^v the
fluctuation operators on the bounce and on the false vacuum; the prime: the
four zero modes are left out and the negative mode enters as |omega2_00|.
The decay rate per unit volume is gamma = (S_E/(2 pi))^2 exp(-S_E - lnD_ren/2),
S_E the tree-level action of the bounce; the stage ends by printing lnD_ren,
ln gamma and gamma.

lnD_ren is the sum of six terms, built from the stage files:

    lnD_ren = Sigma_dang                    (T1) the dangerous partial waves n = 0, 1
            + sum_{n=2..n_max} I_n(s2_max)  (T2) the band: n = 2..n_max, s2 <= s2_max
            + sum_{n=2..n_max} T_n(s2_max)  (T3) the high-s2 tail of the band
            + Zcal                          (T4) the high-n tail, n > n_max
            + A1_fin                        (T5) the tadpole addback
            - A2_fin/2                      (T6) the fish addback

    I_n(s2_max) = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2),
    T_n(s2_max) = -Int_{s2_max}^inf ds2 G_partial_trace_n_geq3(n, s2),
    Zcal        = sum_{n > n_max} [I_n(s2_max) + T_n(s2_max)],
    Sigma_dang  = Delta_0 + Delta_1 - ln(omega2_00 + s2_max)
                  - 4 ln(omega2_10 + s2_max) + ln|omega2_00|,
    Delta_n     = -Int_0^{s2_max} ds2 [G_partial_trace_n_geq3(n, s2)
                                       - (n+1)^2/(omega^2_{n,0} + s2)].

G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2) is the traced Green's function of the
partial wave n, degeneracy (n+1)^2 included, without its terms of Born order
0, 1 and 2 in the interaction Hessian U_int.  The terms of Born order 1 and 2,
the tadpole and the fish, return as their MSbar finite parts A1_fin and
-A2_fin/2.
In the dangerous partial waves n = 0, 1 (the sectors) the negative mode
contribution 1/(omega2_00 + s2) and the zero mode contribution
4/(omega2_10 + s2) are taken out of the s2 integral (Delta_0, Delta_1), and
five fictitious modes of eigenvalue m_f^2 take their place.  The s2 integrals
of the fictitious modes and of the two contributions above s2_max, with the
constant -5 ln(m_f^2), give the two logarithms of Sigma_dang; m_f^2 cancels
(fict_block_terms).  Above s2_max the partial traces G_partial_trace_n_geq3 of
n = 0, 1 are set to zero (guard SECTOR-CUTOFF).

READS   sector_n0_<tag>.npz, sector_n1_<tag>.npz (stages 2a, 2b): Delta_n,
            omega2_00 or omega2_10, deg, s2_max, s2_sector, G_partial_trace_n_geq3
        band_integrals_<tag>.npz (stage 3): band_n, I_n_s2_max, T_n_s2_max,
            I_n_inf, n_max, s2_max
        tail_high_n_<tag>.npz (stage 4): Zcal, fit_a, fit_b, fit_c,
            fit_n_start, n_max, A3
        addback_tadpole_<tag>.npz (stage 5): A1_fin
        addback_fish_<tag>.npz (stage 6): A2_fin and its last momentum grid
        the bounce file (--bounce-npz): R, phi_b, m_i^2, mu
            (load_background), phi_b_ref, bounce_ref_tol, S_E
WRITES  lnD_ren_<tag>.npz: lnD_ren; Sigma_dang, Delta_0, Delta_1, omega2_00,
        omega2_10, deg1; band_n, I_n_s2_max, T_n_s2_max, I_n_inf;
        Zcal, fit_a, fit_b, fit_c, fit_n_start, A3; A1_fin, A2_fin; s2_max,
        n_max, mu; m2_f = min_i m_i^2 (the m_f^2 of the figures); eps_bounce;
        the three stamps of every stage file.

GUARDS (each aborts the stage)
  SECTOR-CUTOFF  the s2 integrals of G_partial_trace_n_geq3(n, s2) above
                 s2_max, n = 0, 1, which Sigma_dang sets to zero: their bound,
                 from the decay of the two partial traces, must be below
                 SECTOR_REMAINDER_TOL;
  FICT-BLOCK     omega2_00 + s2_max and omega2_10 + s2_max must be positive;
  LND-FINITE     lnD_ren must be a finite number.
The stage also aborts when a stage file was not computed from this bounce
file, or when the stage files do not share one s2_max and one n_max.

eps_bounce (printed and stored, not a part of lnD_ren) shows how strongly
lnD_ren depends on the accuracy of the bounce.  A1_fin, A2_fin and A3 are
computed again from the reference profile phi_b_ref of the bounce file (the
bounce solved to the tighter tolerance bounce_ref_tol on the same radial grid
R), and A1_fin also on the radial grid refined by its midpoints:
    eps_bounce = |dA1_fin| + |dA2_fin|/2 + |sum_n I_n(inf) dA3/A3| + |dA1_quad|.
It is an indicator, not an error bound: the change of the band sum is only
estimated through A3, and Sigma_dang and Zcal are not included.
"""
import argparse
import os
import sys
import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from scipy.interpolate import CubicSpline
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              interaction_hessian_matrix,
                                              load_background, load_stage_npz,
                                              parse_standard_cli,
                                              provenance_stamp, stage_paths,
                                              trace_U_int_cubed)

# for eps_bounce: the functions with which stages 5 and 6 compute A1_fin and
# A2_fin from a bounce
from addback_tadpole_vgeneral_phi_v2 import compute_A1_fin, tadpole_moment
from addback_fish_vgeneral_phi_v2 import A2_from_Utilde, Utilde_matrix
from watchers_guards_vgeneral_phi_v2 import (SECTOR_REMAINDER_TOL, analytic_moments,
                                             sector_high_s2_remainder_bound)


def fict_block_terms(s2_max, omega2_00, omega2_10, deg1):
    """The two logarithms of Sigma_dang,
        fict_block = -ln(omega2_00 + s2_max) - deg1 ln(omega2_10 + s2_max),
    deg1 = 4 the number of zero modes.  Five fictitious modes of eigenvalue
    m_f^2 take the place of the negative mode and the four zero modes, so
    that the s2 integral of Sigma_dang converges.  With S = s2_max,
    fict_block is the sum of
        -Int_0^S ds2 5/(m_f^2 + s2) = -5 ln((m_f^2 + S)/m_f^2),
        -Int_S^inf ds2 [5/(m_f^2 + s2) - 1/(omega2_00 + s2) - 4/(omega2_10 + s2)]
            = ln((m_f^2 + S)/(omega2_00 + S)) + 4 ln((m_f^2 + S)/(omega2_10 + S)),
        -5 ln(m_f^2),
    in which m_f^2 cancels.  GUARD FICT-BLOCK: omega2_00 + s2_max and
    omega2_10 + s2_max must be positive (s2_max above -omega2_00 and
    -omega2_10), else the run aborts."""
    for name, value in (('omega2_00 + s2_max', omega2_00 + s2_max),
                        ('omega2_10 + s2_max', omega2_10 + s2_max)):
        if not value > 0.0:
            raise RuntimeError(
                f'[ABORT FICT-BLOCK] {name} = {value:+.6e} is not positive '
                f'(s2_max = {s2_max:g}, omega2_00 = {omega2_00:+.6e}, '
                f'omega2_10 = {omega2_10:+.6e}), so its logarithm in '
                f'Sigma_dang does not exist.  s2_max must lie above '
                f'-omega2_00 and -omega2_10: rerun the driver with a larger '
                f's2_max (PIN_S2MAX, set together with PIN_NMAX).')
    return -np.log(omega2_00 + s2_max) - deg1 * np.log(omega2_10 + s2_max)


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 7: lnD_ren, the sum of the six '
                    'terms (T1)-(T6), built from the stage files')
    add_standard_cli(ap)
    args = parse_standard_cli(ap)

    # ---- the six stage files and the bounce file -----------------------------
    # load_stage_npz aborts unless the stage file was computed from this
    # bounce file (its stamp bounce_sha is the checksum of the --bounce-npz
    # file)
    paths = stage_paths(args.data_dir, args.tag)
    sector_n0_npz = load_stage_npz(paths['sector_n0'], args.bounce_npz,
                        'partial_trace_sector_vgeneral_phi_v2 --sector-n 0')
    sector_n1_npz = load_stage_npz(paths['sector_n1'], args.bounce_npz,
                        'partial_trace_sector_vgeneral_phi_v2 --sector-n 1')
    band_integrals_npz = load_stage_npz(paths['band_integrals'], args.bounce_npz,
                        'band_integrals_vgeneral_phi_v2')
    tail_high_n_npz = load_stage_npz(paths['tail_high_n'], args.bounce_npz,
                        'tail_high_n_zeta_vgeneral_phi_v2')
    addback_tadpole_npz = load_stage_npz(paths['addback_tadpole'], args.bounce_npz,
                         'addback_tadpole_vgeneral_phi_v2')
    addback_fish_npz = load_stage_npz(paths['addback_fish'], args.bounce_npz,
                         'addback_fish_vgeneral_phi_v2')
    background = load_background(args.bounce_npz)
    m2, mu, m_min2 = background['m2'], background['mu'], background['m_min2']
    with np.load(args.bounce_npz) as bounce_data:
        # the reference profile of eps_bounce: the bounce solved to the
        # tighter tolerance bounce_ref_tol on the same radial grid R (NaN
        # when stage 0 has none)
        phi_b_ref = np.asarray(bounce_data['phi_b_ref'], float)
        bounce_ref_tol = float(bounce_data['bounce_ref_tol'])
        # the tree-level action of the bounce, for ln gamma
        S_E = float(bounce_data['S_E'])

    # ---- the stage files must share one s2_max and one n_max -----------------
    s2_max = float(band_integrals_npz['s2_max'])
    n_max = int(band_integrals_npz['n_max'])
    if not (float(sector_n0_npz['s2_max']) == float(sector_n1_npz['s2_max']) == s2_max):
        raise RuntimeError('[ABORT] the two sector files and band_integrals '
                           'do not share one s2_max: Delta_0, Delta_1 and '
                           'the s2 integrals I_n of the band must end at the '
                           'same cutoff.')
    if int(tail_high_n_npz['n_max']) != n_max:
        raise RuntimeError(
            f"[ABORT] tail_high_n n_max={int(tail_high_n_npz['n_max'])} != "
            f"band_integrals n_max={n_max}: the band sum runs over "
            f"n = 2..n_max and Zcal over n > n_max, so stages 3 and 4 must "
            f"use one n_max -- rerun them.")

    # ---- the dangerous partial waves n = 0, 1 (stages 2a, 2b) ----------------
    omega2_00 = float(sector_n0_npz['omega2_00'])   # negative mode eigenvalue
    omega2_10 = float(sector_n1_npz['omega2_10'])   # zero mode eigenvalue
    deg1 = float(sector_n1_npz['deg'])              # (n+1)^2 = 4: the four zero modes
    Delta_0 = float(sector_n0_npz['Delta_n'])
    Delta_1 = float(sector_n1_npz['Delta_n'])

    # ---- GUARD SECTOR-CUTOFF -------------------------------------------------
    # Sigma_dang sets the partial traces of n = 0, 1 to zero above s2_max:
    #     Int_{s2_max}^inf ds2 G_partial_trace_n_geq3(n, s2) = 0.
    # sector_high_s2_remainder_bound bounds this integral for one wave: it
    # fits the power law |G_partial_trace_n_geq3(n, s2)| ~ s2^decay_power to
    # the stored partial trace below s2_max and integrates it, started at
    # |G_partial_trace_n_geq3(n, s2_max)|, from s2_max to infinity.  The two
    # bounds together must stay below SECTOR_REMAINDER_TOL.
    remainder_bound, decay_power = [], []          # one entry per wave n = 0, 1
    for n, sector_npz in ((0, sector_n0_npz), (1, sector_n1_npz)):
        (remainder_bound_n, decay_power_n, abs_G_partial_trace_n_geq3_at_s2_max,
         max_log_resid) = sector_high_s2_remainder_bound(
            sector_npz['s2_sector'], sector_npz['G_partial_trace_n_geq3'])
        # an infinite residual: no fit window holds 3 nodes (the partial trace
        # of a sector file is finite: stages 2a, 2b stop otherwise).  The two
        # windows start at s2_max/10 and s2_max/5, but not below twice the s2
        # of the first node after the last sign change of the partial trace
        print(f"[SECTOR-CUTOFF] n = {n}: |G_partial_trace_n_geq3({n}, s2_max)| = "
              f"{abs_G_partial_trace_n_geq3_at_s2_max:.2e}, "
              + (f"decay s2^{decay_power_n:.2f} (largest ln-residual of the fit "
                 f"{max_log_resid:.2f}), bound on its s2 integral above "
                 f"s2_max = {s2_max:g}: {remainder_bound_n:.2e}"
                 if np.isfinite(max_log_resid) else
                 "no power-law fit: fewer than 3 nodes at s2 >= max(s2_max/10, "
                 "twice the s2 of the first node after the last sign change of "
                 "the trace)"))
        remainder_bound.append(remainder_bound_n)
        decay_power.append(decay_power_n)
    sector_remainder_bound = sum(remainder_bound)
    print(f"[SECTOR-CUTOFF] sum of the two bounds: "
          f"{sector_remainder_bound:.2e} (limit {SECTOR_REMAINDER_TOL:g})")
    if sector_remainder_bound > SECTOR_REMAINDER_TOL:
        # the s2_max that would meet the limit: the bound falls as
        # s2_max^(p + 1), p the slower of the two decay powers.  A larger
        # s2_max is imposed on the band by the driver's pin PIN_S2MAX, which
        # must be set together with PIN_NMAX
        if np.isfinite(sector_remainder_bound):
            slower_decay_power = max(decay_power)
            s2_max_needed = s2_max * (sector_remainder_bound
                / SECTOR_REMAINDER_TOL) ** (-1.0 / (slower_decay_power + 1.0))
            hint = (f'Rerun the driver with PIN_S2MAX={s2_max_needed:.3g} (or '
                    f'larger, projected from the fitted decay '
                    f's2^{slower_decay_power:.2f}) and PIN_NMAX={n_max} set '
                    f'together')
        else:
            hint = (f'No power law s2^p with p < -1 fits the partial traces, so no '
                    f's2_max can be projected: rerun the driver with PIN_S2MAX='
                    f'{2.0 * s2_max:g} (twice s2_max) and PIN_NMAX={n_max} '
                    f'set together')
        raise RuntimeError(
            f'[ABORT SECTOR-CUTOFF] s2_max = {s2_max:g} is too low for the '
            f'partial waves n = 0, 1: their partial traces '
            f'G_partial_trace_n_geq3, set to zero '
            f'above s2_max, have not decayed (bound on the missing part of '
            f'lnD_ren {sector_remainder_bound:.2e} > '
            f'{SECTOR_REMAINDER_TOL:g}).  {hint}.')

    # ---- (T1) Sigma_dang -----------------------------------------------------
    # +ln|omega2_00| keeps the negative mode in D'.  The absolute value is a
    # convention of the decay rate: the negative mode contributes
    # (i/2) |omega2_00|^(-1/2) to the path integral, and the factor i/2 goes
    # into the decay rate, not into lnD_ren.
    ln_abs_omega2_00 = float(np.log(abs(omega2_00)))
    fict_block = fict_block_terms(s2_max, omega2_00, omega2_10, deg1)
    Sigma_dang = float(Delta_0 + Delta_1 + fict_block + ln_abs_omega2_00)

    # ---- (T2), (T3): the band, the partial waves n = 2..n_max (stage 3) ------
    band_n = np.asarray(band_integrals_npz['band_n'], int)
    # I_n(s2_max) = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2)
    I_n_s2_max = np.asarray(band_integrals_npz['I_n_s2_max'], float)
    # T_n(s2_max), the high-s2 tail: the same integral from s2_max to infinity
    T_n_s2_max = np.asarray(band_integrals_npz['T_n_s2_max'], float)
    # I_n(inf) = I_n(s2_max) + T_n(s2_max)
    I_n_inf = np.asarray(band_integrals_npz['I_n_inf'], float)
    band_sum_s2_max = float(I_n_s2_max.sum())    # (T2) sum_{n=2..n_max} I_n(s2_max)
    T_sum = float(T_n_s2_max.sum())              # (T3) sum_{n=2..n_max} T_n(s2_max)
    band_sum = float(I_n_inf.sum())              # (T2) + (T3) = sum_n I_n(inf)

    # ---- (T4): the high-n tail Zcal = sum_{n > n_max} I_n(inf) (stage 4) -----
    # from the fit I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7 on
    # n = fit_n_start..n_max; A3 = (1/16) Int_0^inf dr r^5 tr[U_int^3] is the
    # analytical value of a
    fit_n_start = int(tail_high_n_npz['fit_n_start'])
    fit_a, fit_b, fit_c = (float(tail_high_n_npz['fit_a']),
                           float(tail_high_n_npz['fit_b']),
                           float(tail_high_n_npz['fit_c']))
    Zcal = float(tail_high_n_npz['Zcal'])
    A3 = float(tail_high_n_npz['A3'])

    # ---- (T5), (T6): the tadpole and the fish addback (stages 5, 6) ----------
    A1_fin = float(addback_tadpole_npz['A1_fin'])
    A2_fin = float(addback_fish_npz['A2_fin'])   # enters as -A2_fin/2

    # ---- lnD_ren: the sum of the six terms -----------------------------------
    lnD_ren = (Sigma_dang                # (T1) the partial waves n = 0, 1
               + band_sum_s2_max         # (T2) sum_n I_n(s2_max), n = 2..n_max
               + T_sum                   # (T3) the high-s2 tail of these waves
               + Zcal                    # (T4) the high-n tail, n > n_max
               + A1_fin                  # (T5) the tadpole addback
               - 0.5 * A2_fin)           # (T6) the fish addback
    # GUARD LND-FINITE: nothing is printed or written for a lnD_ren that is
    # not a finite number
    if not np.isfinite(lnD_ren):
        raise RuntimeError('[ABORT LND-FINITE] non-finite lnD_ren.')

    print("=" * 72)
    print(f"  renormalization scale mu = sum_i m_i = {mu:g};  s2_max = {s2_max:g}, "
          f"n_max = {n_max}")
    print(f"  (T1) Sigma_dang               = {Sigma_dang:+12.6f}")
    print(f"       = Delta_0 {Delta_0:+.6f} + Delta_1 {Delta_1:+.6f} "
          f"+ fict_block {fict_block:+.6f} + ln|omega2_00| {ln_abs_omega2_00:+.6f}")
    print(f"       (negative mode eigenvalue omega2_00 = {omega2_00:+.10e}, "
          f"zero mode eigenvalue omega2_10 = {omega2_10:+.6e})")
    print(f"  (T2) sum_n I_n(s2_max)        = {band_sum_s2_max:+12.6f}   n = 2..{n_max}")
    print(f"  (T3) sum_n T_n(s2_max)        = {T_sum:+12.6f}   n = 2..{n_max}, "
          f"the high-s2 tail")
    print(f"  (T4) Zcal                     = {Zcal:+12.6f}   the high-n tail, "
          f"n > {n_max} (fit_a {fit_a:+.5g}, A3 {A3:+.5g})")
    print(f"  (T5) A1_fin                   = {A1_fin:+12.6f}   the tadpole addback")
    print(f"  (T6) -A2_fin/2                = {-0.5*A2_fin:+12.6f}   the fish addback")
    print(f"  lnD_ren = (T1) + ... + (T6)   = {lnD_ren:+12.6f}")
    print(f"  (T2) + (T3) = sum_n I_n(inf)  = {band_sum:+12.6f}")

    # ---- eps_bounce: how strongly lnD_ren depends on the accuracy of the
    # bounce; the sum of four terms -------------------------------------------
    R, phi_b, pot_prime = (background['R'], background['phi_b'],
                           background['pot_prime'])
    # eps_bounce_dA1_quad, the error of the radial integral of the tadpole:
    # A1_fin again on the radial grid refined by its midpoints (the bounce
    # there by a cubic spline), minus A1_fin
    R_mid = np.sort(np.concatenate([R, 0.5 * (R[:-1] + R[1:])]))
    phi_b_mid = CubicSpline(R, phi_b)(R_mid)              # (2 nR - 1, N)
    A1_mid = compute_A1_fin(
        tadpole_moment(R_mid, interaction_hessian_matrix(pot_prime, phi_b_mid),
                       phi_b_mid, pot_prime), m2, mu)
    eps_bounce_dA1_quad = abs(A1_mid - A1_fin)
    if np.all(np.isfinite(phi_b_ref)):
        # A1_fin, A2_fin and A3 of the reference profile.  Its fish is taken
        # on the last momentum grid of stage 6, so that A2_fin - A2_ref holds
        # no difference of the q integral
        U_int_matrix_ref = interaction_hessian_matrix(pot_prime, phi_b_ref)
        A1_ref = compute_A1_fin(tadpole_moment(R, U_int_matrix_ref, phi_b_ref, pot_prime),
                                m2, mu)
        q_grid = np.linspace(0.0,
                             float(addback_fish_npz['q_momentum_max_ladder_steps'][-1]),
                             int(addback_fish_npz['n_q_momentum_ladder_steps'][-1]))
        A2_ref = A2_from_Utilde(q_grid, Utilde_matrix(q_grid, R, U_int_matrix_ref), m2, mu)
        A3_ref = analytic_moments(R, trace_U_int_cubed(U_int_matrix_ref))['A3']
        eps_bounce_dA1 = abs(A1_fin - A1_ref)
        eps_bounce_dA2_half = abs(A2_fin - A2_ref) / 2.0     # lnD_ren holds -A2_fin/2
        # the band sum is taken to change by the relative change of A3
        eps_bounce_dA3_rel = abs(A3 - A3_ref) / abs(A3)
        eps_bounce_band = abs(band_sum * eps_bounce_dA3_rel)
        eps_bounce = (eps_bounce_dA1 + eps_bounce_dA2_half + eps_bounce_band
                      + eps_bounce_dA1_quad)
        print(f"bounce sensitivity indicator eps_bounce = {eps_bounce:.2e}  "
              f"(the bounce against its reference profile of tolerance "
              f"{bounce_ref_tol:g} on the same radial grid, and the tadpole "
              f"addback against its value on the radial grid refined by its "
              f"midpoints; an indicator, not an error bound)")
        print(f"   its terms: tadpole |dA1_fin| = "
              f"{eps_bounce_dA1:.3e}, fish |dA2_fin|/2 = "
              f"{eps_bounce_dA2_half:.3e}, band |sum_n I_n(inf) dA3/A3| = "
              f"{eps_bounce_band:.3e}, radial integral of the tadpole "
              f"|dA1_quad| = {eps_bounce_dA1_quad:.3e}")
    else:
        eps_bounce = float('nan')
        print(f"bounce sensitivity indicator eps_bounce: not evaluated (the "
              f"bounce file stores no reference profile, phi_b_ref is NaN); "
              f"the error of the radial integral of the tadpole alone is "
              f"|dA1_quad| = {eps_bounce_dA1_quad:.3e}")

    atomic_savez(paths['lnD_ren'],
                 lnD_ren=lnD_ren,
                 Sigma_dang=Sigma_dang,
                 Delta_0=Delta_0,
                 Delta_1=Delta_1,
                 omega2_00=omega2_00, omega2_10=omega2_10,
                 # the m_f^2 of the figures (lnD_ren does not depend on it)
                 m2_f=m_min2,
                 deg1=deg1,
                 band_n=band_n, I_n_inf=I_n_inf,
                 I_n_s2_max=I_n_s2_max, T_n_s2_max=T_n_s2_max,
                 fit_a=fit_a, fit_b=fit_b, fit_c=fit_c, Zcal=Zcal,
                 A3=A3,
                 fit_n_start=fit_n_start, n_max=n_max,
                 A1_fin=A1_fin, A2_fin=A2_fin, eps_bounce=eps_bounce,
                 mu=mu, s2_max=s2_max,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))

    # gamma, the decay rate per unit volume at one loop, a mass^4 in the mass
    # unit in which the potential is written:
    #     gamma = (S_E/(2 pi))^2 exp(-S_E) (D'_{dim-reg,MSbar})^(-1/2)
    #           = (S_E/(2 pi))^2 exp(-S_E - lnD_ren/2),
    # (S_E/(2 pi))^2 from the four zero modes (the translations of the bounce
    # center).  It is printed as mantissa x 10^exponent from ln gamma, since
    # exp(-S_E) is below the smallest positive float64 number for S_E > 745; a
    # mantissa that rounds to 10 moves the exponent up by one (shift).
    ln_gamma = 2.0 * np.log(S_E / (2.0 * np.pi)) - S_E - 0.5 * lnD_ren
    log10_gamma = ln_gamma / np.log(10.0)
    exponent = int(np.floor(log10_gamma))
    mantissa, shift = f'{10.0 ** (log10_gamma - exponent):.5e}'.split('e')
    gamma_text = f'{mantissa}e{exponent + int(shift):+03d}'
    print(f"  lnD_ren                       = {lnD_ren:+12.6f}   the logarithm "
          f"of the renormalized and projected fluctuation determinant")
    print(f"  ln gamma                      = {ln_gamma:+12.6f}   2 ln(S_E/(2 pi)) "
          f"- S_E - lnD_ren/2, S_E = {S_E:.6f}")
    print(f"  gamma                         = {gamma_text:>12s}   the decay rate "
          f"per unit volume at one loop (a mass^4)")
    print("=" * 72)
    print(f"[OK] wrote {paths['lnD_ren']}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
