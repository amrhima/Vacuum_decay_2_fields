"""lnD_ren_parts_common_vgeneral_phi_v2.py -- the numbers and the drawing of
the six figures of the renormalized and projected fluctuation determinant
(the plot codes plot_lnD_ren_<part>_part_vs_<s2|n>, which call main),

    lnD_ren = Sigma_dang + sum_{n=2..n_max} I_n(s2_max)
              + sum_{n=2..n_max} T_n(s2_max) + Zcal + ln D|_{k=1} + ln D|_{k=2},
    ln D|_{k=1} = A1_fin,   ln D|_{k=2} = -A2_fin/2,

split into its numerical and its analytical part and drawn against either
numerical cutoff: Lambda^2, the upper limit of every s2 integral, or n_c,
the upper limit of every sum over the partial waves.  sigma_dang(s2) is the
integrand of Sigma_dang, whose partial traces of n = 0, 1 are set to zero
above s2_max.
    numerical part      -Int_0^{Lambda^2} ds2 sigma_dang - 5 ln(m_f^2)
                        + ln|omega2_00| + sum_{n=2..n_max} I_n(Lambda^2)
                        + ln D|_{k=1} + ln D|_{k=2}  (blue), up to s2_max;
                        against n_c the same at Lambda^2 = s2_max with the
                        waves n <= n_c (the wave n = 0 with one of the five
                        fictitious modes, n = 1 with four), up to n_max;
    analytical part     what the cutoffs leave out, each with its complete
                        value: -Int_{s2_max}^{Lambda^2} ds2 sigma_dang
                        (violet), the high-s2 tail between s2_max and
                        Lambda^2 (green) and Zcal (orange, independent of
                        Lambda^2); against n_c the violet and the green part
                        end at n = 1 and at n_max, and the high-n tail grows
                        as sum_{m=n_max+1..n_c} I_m(inf) of the fit;
    numerical + analytical part   the numerical part and the sum of both
                        parts (black), which runs onto lnD_ren (red).
require_equal checks that the numerical part ends on the stored
sum_n I_n(s2_max), Delta_0 and Delta_1, that T_n(s2_max) recomputed from
the band tables is the stored one, and that numerical plus analytical part
is the stored lnD_ren.
"""
import os
import sys

import numpy as np
from scipy.integrate import simpson

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.normpath(os.path.join(_HERE, '..', 'computation'))
for _p in (_HERE, _COMP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_helpers_vgeneral_phi_v2 import load_background
from pipeline_quadrature_vgeneral_phi_v2 import (I_n_from_G_partial_trace_n, low_s2_strip,
                                                 high_s2_tail)
from plot_common_vgeneral_phi_v2 import (DOTTED_LINE_WIDTH, POINT_SIZE,
                                         bounce_label, load_band_tables,
                                         load_run, make_cli, save)

# one color per contribution, the same in every figure
COLOR_NUMERICAL, COLOR_T, COLOR_Z, COLOR_RESULT = ('tab:blue', 'tab:green',
                                                   'tab:orange', 'tab:red')
COLOR_DANG = 'tab:purple'      # -Int_{s2_max} ds2 sigma_dang (violet)
COLOR_TOTAL = 'black'          # the numerical part plus the analytical part

#: the curves against Lambda^2 run to LAMBDA2_TOP_FACTOR * s2_max, those
#: against n_c to N_PLOT_FACTOR * n_max
LAMBDA2_TOP_FACTOR = 1.0e4
N_PLOT_FACTOR = 5
#: require_equal allows |value - target| <= CHECK_TOL max(1, |target|)
CHECK_TOL = 1e-9

# the figure symbols, written once
D_SUB = r'D_{\underset{\overline{MS}}{\text{dim-reg}}}'
LN_D_PRIME = r'\ln\left(D^{\prime}_{\underset{\overline{MS}}{\text{dim-reg}}}\right)'
ADDBACKS = (rf'\left.\ln\left({D_SUB}\right)\right|_{{k=1}} + '
            rf'\left.\ln\left({D_SUB}\right)\right|_{{k=2}}')
#: the dangerous waves split at s2_max, in the notation
#: Sigma_dang = -Int_0^inf ds^2 sigma_dang(s^2) - 5 ln(m_f^2) + ln|omega^2_{0,0}|:
#: the part up to s2_max (in the numerical part) and the part beyond it,
#: complete (DANG_BEYOND) and up to the running cutoff Lambda^2 (the violet
#: curve against Lambda^2, DANG_BEYOND_RUNNING)
DANG_UP_TO = (r'-\int_0^{s^2_{max}} ds^2\, \sigma_{dang}(s^2) - 5\ln(m_f^2)'
              r' + \ln(|\omega^2_{0,0}|)')
DANG_BEYOND = r'-\int_{s^2_{max}}^{\infty} ds^2\, \sigma_{dang}(s^2)'
DANG_BEYOND_RUNNING = r'-\int_{s^2_{max}}^{\Lambda^2} ds^2\, \sigma_{dang}(s^2)'
#: the cutoff of every sum over the partial waves, upright (the index n of a
#: wave stays italic)
N_CUTOFF = r'\mathrm{n}_\mathrm{c}'
#: the label of the numerical part, the same in every final-result figure
#: (the panel title says which cutoff runs); on two lines, so that it fits
#: the width of the picture
NUMERICAL_PART_LABEL = (
    rf'${DANG_UP_TO}$' '\n'
    rf'$+ \sum_{{n=2}}^{{n_{{max}}}} I_n(s^2_{{max}}) + {ADDBACKS}$')
#: the analytical part, its complete values in the same notation
ANALYTICAL_PART = (rf'+ \sum_{{n=2}}^{{n_{{max}}}} T_n(s^2_{{max}}) {DANG_BEYOND}'
                   r' + \mathcal{Z}')


# --------------------------------------------------------------------------- #
#  The numbers                                                                #
# --------------------------------------------------------------------------- #
def running_sector_integral(s2, G_partial_trace_n_geq3_sub, pole):
    """Delta_n(s2_j) = -Int_0^{s2_j} ds2 G_partial_trace_n_geq3_sub at every
    node s2_j (j >= 2) of a sector grid s2, by the rule of the sector stage on
    the grid cut at s2_j: I_n_from_G_partial_trace_n on a plain grid; on a grid
    split at the pole s2 = pole, Simpson in ln|s2 - pole| on each side, the
    trapezoid across the pole and low_s2_strip below the first node.  At the
    last node this is the stored Delta_n.  Entries 0, 1 are NaN (the rules
    need three nodes)."""
    s2, G_partial_trace_n_geq3_sub = (np.asarray(s2, float),
                                      np.asarray(G_partial_trace_n_geq3_sub, float))
    out = np.full(len(s2), np.nan)
    if not (s2[0] < pole < s2[-1]):
        for j in range(2, len(s2)):
            out[j] = float(I_n_from_G_partial_trace_n(s2[:j + 1],
                                                      G_partial_trace_n_geq3_sub[:j + 1]))
        return out
    i_above = int(np.searchsorted(s2, pole))       # first node above the pole
    s2_below, G_partial_trace_n_geq3_sub_below = (s2[:i_above],
                                                  G_partial_trace_n_geq3_sub[:i_above])
    strip = low_s2_strip(s2, G_partial_trace_n_geq3_sub)
    for j in range(2, len(s2)):
        if j < i_above:
            integral = simpson(G_partial_trace_n_geq3_sub[:j + 1] * (s2[:j + 1] - pole),
                               x=np.log(pole - s2[:j + 1]))
        else:
            integral = (simpson(G_partial_trace_n_geq3_sub_below * (s2_below - pole),
                                x=np.log(pole - s2_below))
                        + 0.5 * (G_partial_trace_n_geq3_sub_below[-1]
                                 + G_partial_trace_n_geq3_sub[i_above])
                        * (s2[i_above] - s2_below[-1]))
            if j > i_above:
                s2_above, G_partial_trace_n_geq3_sub_above = (
                    s2[i_above:j + 1], G_partial_trace_n_geq3_sub[i_above:j + 1])
                integral += simpson(G_partial_trace_n_geq3_sub_above * (s2_above - pole),
                                    x=np.log(s2_above - pole))
        out[j] = -(integral + strip)
    return out


def require_equal(name, value, target):
    """Abort when value differs from target by more than
    CHECK_TOL max(1, |target|), or is not finite."""
    if not (np.isfinite(value) and abs(value - target) <= CHECK_TOL * max(1.0, abs(target))):
        raise RuntimeError(f'[ABORT] {name}: {value!r} != {target!r} '
                           f'(dev {value - target:+.3e}).')


def compute_contributions(args):
    """Every curve of the six figures, against Lambda^2 and against n, and
    the complete values of the analytical parts.  Returns them in a dict."""
    run = load_run(args.data_dir, args.tag, args.bounce_npz,
                   need=('lnD_ren', 'sector_n0', 'sector_n1'))
    lnD_ren_npz = run['lnD_ren']
    lnD_ren = float(lnD_ren_npz['lnD_ren'])
    band_n = np.asarray(lnD_ren_npz['band_n'], int)              # band waves 2..n_max
    n_max, s2_max = int(lnD_ren_npz['n_max']), float(lnD_ren_npz['s2_max'])
    I_n_s2_max = np.asarray(lnD_ren_npz['I_n_s2_max'], float)
    T_n_s2_max = np.asarray(lnD_ren_npz['T_n_s2_max'], float)
    T_sum, Zcal = float(np.sum(T_n_s2_max)), float(lnD_ren_npz['Zcal'])
    # the fit I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7 behind Zcal
    a, b, c = (float(lnD_ren_npz['fit_a']), float(lnD_ren_npz['fit_b']),
               float(lnD_ren_npz['fit_c']))
    ln_D_k1, ln_D_k2 = float(lnD_ren_npz['A1_fin']), -0.5 * float(lnD_ren_npz['A2_fin'])
    omega2_00 = float(lnD_ren_npz['omega2_00'])
    omega2_10 = float(lnD_ren_npz['omega2_10'])
    deg1, m2_f = float(lnD_ren_npz['deg1']), float(lnD_ren_npz['m2_f'])
    Delta = (float(lnD_ren_npz['Delta_0']), float(lnD_ren_npz['Delta_1']))

    # ---- the dangerous waves: Sigma_dang wave by wave, split at s2_max -------
    # up to s2_max (in the numerical part) each wave with its share of the
    # five fictitious modes, 1 and deg1 = 4; beyond s2_max (in the analytical
    # part) only the pole and fictitious terms of sigma_dang are left:
    #     -Int_{s2_max}^inf ds2 sigma_dang = (1 + deg1) ln(m_f^2 + s2_max)
    #                 - ln(omega2_00 + s2_max) - deg1 ln(omega2_10 + s2_max)
    Sigma_dang_n0 = Delta[0] - np.log(m2_f + s2_max) + np.log(abs(omega2_00))
    Sigma_dang_n1 = Delta[1] - deg1 * np.log(m2_f + s2_max)
    dang_beyond_n0 = np.log(m2_f + s2_max) - np.log(omega2_00 + s2_max)
    dang_beyond_n1 = deg1 * (np.log(m2_f + s2_max) - np.log(omega2_10 + s2_max))
    Sigma_dang_beyond = float(dang_beyond_n0 + dang_beyond_n1)

    # ---- against Lambda^2 ----------------------------------------------------
    band_tables = load_band_tables(args.data_dir, args.tag, args.bounce_npz,
                                   n_max, s2_max)
    s2, G_partial_trace_n_geq3 = band_tables['s2'], band_tables['G_partial_trace_n_geq3']
    # Lambda^2 = the band nodes from the third on (the quadrature needs three)
    Lambda2 = s2[2:]
    # sum_{n=2..n_max} I_n(Lambda^2), the quadrature of the band stage on the
    # nodes up to Lambda^2
    band_sum_to_cutoff = np.array([float(np.sum(I_n_from_G_partial_trace_n(
                                       s2[:j + 1], G_partial_trace_n_geq3[:, :j + 1])))
                                   for j in range(2, len(s2))])
    require_equal('sum_n I_n(Lambda^2) at Lambda^2 = s2_max = the stored sum_n I_n(s2_max)',
                  band_sum_to_cutoff[-1], float(np.sum(I_n_s2_max)))
    # Delta_n(Lambda^2) of the two dangerous waves on their own sector grids,
    # carried onto the band nodes (both grids end on s2_max); below the third
    # sector node, where the running integral starts, the quadratic through
    # the three lowest nodes is integrated from 0 to Lambda^2
    Delta_running = []
    for n, omega2 in ((0, omega2_00), (1, omega2_10)):
        s2_sector = np.asarray(run[f'sector_n{n}']['s2_sector'], float)
        G_partial_trace_n_geq3_sub = np.asarray(
            run[f'sector_n{n}']['G_partial_trace_n_geq3_sub'], float)
        Delta_sector = running_sector_integral(s2_sector, G_partial_trace_n_geq3_sub, -omega2)
        require_equal(f'Delta_{n}(Lambda^2) at Lambda^2 = s2_max = the stored Delta_{n}',
                      Delta_sector[-1], Delta[n])
        Delta_n = np.interp(np.log(Lambda2), np.log(s2_sector[2:]),
                            Delta_sector[2:])
        low = Lambda2 < s2_sector[2]
        Delta_n[low] = -low_s2_strip(s2_sector, G_partial_trace_n_geq3_sub, s2_to=Lambda2[low])
        Delta_running.append(Delta_n)
    # -Int_0^{Lambda^2} ds2 sigma_dang - 5 ln(m_f^2) + ln|omega2_00|
    Sigma_dang_running = (Delta_running[0] + Delta_running[1]
                          - (1.0 + deg1) * np.log(m2_f + Lambda2) + np.log(abs(omega2_00)))
    numerical_part_vs_s2 = (Sigma_dang_running + band_sum_to_cutoff
                            + ln_D_k1 + ln_D_k2)
    # the high-s2 tail between s2_max and Lambda^2, sum_n [T_n(s2_max) -
    # T_n(Lambda^2)]: T_n(Lambda^2) is the part of T_n(s2_max) above Lambda^2,
    # the s2 integral of the same continuation of G_partial_trace_n_geq3 from
    # Lambda^2 on
    background = load_background(args.bounce_npz)   # R, m_min2, U_int3_trace
    nu = band_n + 1.0
    T_n_from_tables, _ = high_s2_tail(nu, s2_max, background['m_min2'], background['R'],
                                      background['U_int3_trace'], G_partial_trace_n_geq3[:, -1],
                                      quiet=True)
    require_equal('the stored T_n(s2_max) = T_n(s2_max) of the band tables',
                  float(np.max(np.abs(T_n_s2_max - T_n_from_tables))), 0.0)
    Lambda2_tail = np.geomspace(s2_max, LAMBDA2_TOP_FACTOR * s2_max, 70)
    T_running = np.empty(len(Lambda2_tail))
    for j, L2 in enumerate(Lambda2_tail):
        T_n_above_L2, _ = high_s2_tail(nu, s2_max, background['m_min2'], background['R'],
                                       background['U_int3_trace'], G_partial_trace_n_geq3[:, -1],
                                       quiet=True, s2_from=L2)
        T_running[j] = np.sum(T_n_s2_max - T_n_above_L2)
    # -Int_{s2_max}^{Lambda^2} ds2 sigma_dang, its pole and fictitious terms
    # in closed form; it tends to Sigma_dang_beyond for Lambda^2 -> inf
    dang_running = (np.log((omega2_00 + Lambda2_tail) / (omega2_00 + s2_max))
                    + deg1 * np.log((omega2_10 + Lambda2_tail) / (omega2_10 + s2_max))
                    - (1.0 + deg1) * np.log((m2_f + Lambda2_tail) / (m2_f + s2_max)))
    # the Lambda^2 of the black curve: the band nodes, then the tail grid
    Lambda2_total = np.concatenate([Lambda2, Lambda2_tail[1:]])

    # ---- against n -----------------------------------------------------------
    n_numerical_part = np.concatenate([[0, 1], band_n])
    numerical_part_vs_n = ln_D_k1 + ln_D_k2 + np.concatenate(
        [[Sigma_dang_n0, Sigma_dang_n0 + Sigma_dang_n1],
         Sigma_dang_n0 + Sigma_dang_n1 + np.cumsum(I_n_s2_max)])
    dang_beyond_cumulative = np.array([dang_beyond_n0, dang_beyond_n0 + dang_beyond_n1])
    T_cumulative = np.cumsum(T_n_s2_max)
    # the high-n tail wave by wave, sum_{m=n_max+1..n} I_m(inf) of the fit
    n_tail = np.arange(n_max + 1, N_PLOT_FACTOR * n_max + 1)
    Z_partial = np.cumsum(a / (n_tail + 1.0)**3 + b / (n_tail + 1.0)**5
                          + c / (n_tail + 1.0)**7)

    # ---- the numerical part at the cutoffs plus the complete analytical part
    lnD_ren_from_parts = numerical_part_vs_s2[-1] + Sigma_dang_beyond + T_sum + Zcal
    require_equal('numerical part + analytical part = lnD_ren', lnD_ren_from_parts, lnD_ren)
    print(f'[lnD_ren_parts] lnD_ren = {numerical_part_vs_s2[-1]:+.6f} '
          f'(numerical part) {Sigma_dang_beyond:+.6f} (-Int_s2_max^inf '
          f'sigma_dang) {T_sum:+.6f} (sum_n T_n) {Zcal:+.6f} (Zcal) = '
          f'{lnD_ren_from_parts:+.6f}')
    return dict(lnD_ren=lnD_ren, s2_max=s2_max, n_max=n_max, Lambda2=Lambda2,
                numerical_part_vs_s2=numerical_part_vs_s2,
                Lambda2_tail=Lambda2_tail, T_running=T_running,
                dang_running=dang_running, Lambda2_total=Lambda2_total,
                Sigma_dang_beyond=Sigma_dang_beyond, T_sum=T_sum, Zcal=Zcal,
                n_numerical_part=n_numerical_part,
                numerical_part_vs_n=numerical_part_vs_n, band_n=band_n,
                T_cumulative=T_cumulative, n_tail=n_tail, Z_partial=Z_partial,
                dang_beyond_cumulative=dang_beyond_cumulative)


def total_curves(contributions):
    """The black curve: the numerical part plus the analytical part, each as
    far as it reaches at the running cutoff.  Against Lambda^2, on
    Lambda2_total: up to s2_max the numerical part plus Zcal; above s2_max the
    numerical part at s2_max plus Zcal and the running violet and green
    parts.  Against n, on n = 0..N_PLOT_FACTOR n_max: the numerical part plus
    the violet part (n = 0, 1) and the green part (up to n_max); above n_max
    their end values plus the high-n tail sum_{m=n_max+1..n} I_m(inf).
    Returns total_vs_s2, n_total, total_vs_n."""
    total_vs_s2 = np.concatenate([
        contributions['numerical_part_vs_s2'] + contributions['Zcal'],
        contributions['numerical_part_vs_s2'][-1] + contributions['Zcal']
        + contributions['T_running'][1:] + contributions['dang_running'][1:]])
    # the violet part at n = 0, and from n = 1 on
    dang_beyond_cumulative = contributions['dang_beyond_cumulative']
    n_total = np.concatenate([contributions['n_numerical_part'],
                              contributions['n_tail']]).astype(float)
    total_vs_n = np.concatenate([
        contributions['numerical_part_vs_n'][:2] + dang_beyond_cumulative,
        contributions['numerical_part_vs_n'][2:] + dang_beyond_cumulative[-1]
        + contributions['T_cumulative'],
        contributions['numerical_part_vs_n'][-1] + dang_beyond_cumulative[-1]
        + contributions['T_sum'] + contributions['Z_partial']])
    return total_vs_s2, n_total, total_vs_n


def lambda2_window(contributions):
    """The Lambda^2 axis of the numerical-part and analytical-part figures:
    the band nodes to the end of the tail grid."""
    return (contributions['Lambda2'][0] / 1.5,
            contributions['Lambda2_tail'][-1] * 1.5)


def n_window(contributions):
    """The n axis of the numerical-part and analytical-part figures, with a
    little room left of n = 0, so that its point stands clear of the axis
    line."""
    return -0.01 * contributions['n_tail'][-1], contributions['n_tail'][-1]


def analytic_window(contributions):
    """The y axis of the analytical-part figures: the three parts and zero,
    whatever their signs."""
    values = (contributions['T_sum'], contributions['Zcal'],
              contributions['Sigma_dang_beyond'], 0.0)
    lowest, highest = min(values), max(values)
    return (min(1.18 * lowest, -0.12 * highest),
            max(-0.12 * lowest, 1.5 * highest))


# --------------------------------------------------------------------------- #
#  The drawing                                                                #
# --------------------------------------------------------------------------- #
#: how a curve is drawn (sizes: plot_common): against Lambda^2, a continuous
#: cutoff, the numerical part is its data points joined by a line and every
#: other curve a line; against n_c, which counts partial waves, a value exists
#: only at the integers n_c = 0, 1, 2, ..., and every curve is points alone
LINE = dict(fmt='-')
POINTS = dict(fmt='o', ms=POINT_SIZE, mew=0)
POINTS_JOINED = dict(fmt='o-', ms=POINT_SIZE, mew=0)
#: a value reached at a cutoff: a big dot there
BIG_POINT_SIZE = 8.0


def plot_styled(ax, x, y, style, **kw):
    """ax.plot with one of the styles above."""
    style = dict(style)
    ax.plot(x, y, style.pop('fmt'), **style, **kw)


def cutoff_view(contributions, cutoff):
    """Everything the panels need against one cutoff, 's2' (Lambda^2) or 'n'
    (n_c).  <part>_reached_at is the cutoff at which an analytical part
    reaches its complete value (a big dot there), or None when the part only
    approaches it for the cutoff -> infinity (a dotted line)."""
    total_vs_s2, n_total, total_vs_n = total_curves(contributions)
    if cutoff == 's2':
        s2_max = contributions['s2_max']
        return dict(cutoff=r'$\Lambda^2$',
                    log_x=True, window=lambda2_window(contributions),
                    total_window=(s2_max / 10.0,
                                  contributions['Lambda2_total'][-1]),
                    x_numerical_part=contributions['Lambda2'],
                    numerical_part=contributions['numerical_part_vs_s2'],
                    x_total=contributions['Lambda2_total'], total=total_vs_s2,
                    numerical_style=POINTS_JOINED, total_style=LINE,
                    x_cut=s2_max,
                    cut=r'$s^2_{max}$', cut_value=rf'$s^2_{{max}} = {s2_max:g}$',
                    T=(contributions['Lambda2_tail'], contributions['T_running'],
                       LINE),
                    Z=None,            # a constant against Lambda^2: dotted alone
                    dang=(contributions['Lambda2_tail'],
                          contributions['dang_running'], LINE),
                    dang_label=rf'${DANG_BEYOND_RUNNING}$',
                    T_reached_at=None, Z_reached_at=None, dang_reached_at=None)
    n_max = contributions['n_max']
    return dict(cutoff=rf'${N_CUTOFF}$',
                log_x=False, window=n_window(contributions),
                total_window=(0.5 * n_max, n_total[-1]),
                x_numerical_part=contributions['n_numerical_part'].astype(float),
                numerical_part=contributions['numerical_part_vs_n'],
                x_total=n_total, total=total_vs_n,
                numerical_style=POINTS, total_style=POINTS, x_cut=n_max,
                cut=r'$n_{max}$', cut_value=rf'$n_{{max}} = {n_max}$',
                T=(contributions['band_n'], contributions['T_cumulative'],
                   POINTS),
                Z=(contributions['n_tail'], contributions['Z_partial'], POINTS),
                dang=(np.array([0.0, 1.0]),
                      contributions['dang_beyond_cumulative'], POINTS),
                dang_label=rf'${DANG_BEYOND}$',
                T_reached_at=n_max, Z_reached_at=None, dang_reached_at=1.0)


def x_axis(ax, view, window):
    """The cutoff axis of a panel."""
    if view['log_x']:
        ax.set_xscale('log')
    ax.set_xlim(*window)
    ax.grid(True, which='both')     # the one grid style of plot_common


def draw_numerical(ax, contributions, view):
    """Numerical part: the numerical part (blue) up to the cutoff, the cutoff
    (dotted) and the blue curve evaluated there (big dot)."""
    plot_styled(ax, view['x_numerical_part'], view['numerical_part'],
                view['numerical_style'], color=COLOR_NUMERICAL, zorder=4,
                label=NUMERICAL_PART_LABEL)
    ax.axvline(view['x_cut'], color='0.35', ls=':', lw=DOTTED_LINE_WIDTH, zorder=3,
               label=view['cut_value'])
    ax.plot(view['x_numerical_part'][-1], view['numerical_part'][-1], 'o',
            color=COLOR_NUMERICAL, ms=BIG_POINT_SIZE, zorder=5,
            label=(rf'blue curve at {view["cut"]}: '
                   rf'${view["numerical_part"][-1]:.6f}$'))
    x_axis(ax, view, view['window'])
    # 8 units above and below the curve, a tenth of its range if that is less
    numerical_part = view['numerical_part']
    pad = min(8.0, 0.1 * (numerical_part.max() - numerical_part.min()))
    ax.set_ylim(numerical_part.min() - pad, numerical_part.max() + pad)
    ax.set_ylabel(rf'Numerical contribution to ${LN_D_PRIME}$')


def draw_analytical(ax, contributions, view):
    """Analytical part: what lies beyond the cutoffs, in the order dangerous
    waves, high-s^2 tail, high-n tail, each part followed by its complete
    value (a dotted line, or a big dot at the cutoff that reaches it), then
    the cutoff (dotted) with its value, in one legend column; a part that
    does not run against this cutoff (Zcal against Lambda^2) is its dotted
    complete value alone, labeled by its name."""
    parts = (
        (view['dang'], contributions['Sigma_dang_beyond'], COLOR_DANG,
         view['dang_label'], DANG_BEYOND, view['dang_reached_at']),
        (view['T'], contributions['T_sum'], COLOR_T,
         r'the high-$s^2$ tail',
         r'\sum_{n=2}^{n_{max}} T_n(s^2_{max})', view['T_reached_at']),
        (view['Z'], contributions['Zcal'], COLOR_Z,
         r'$\mathcal{Z}$: the high-$n$ tail', r'\mathcal{Z}', view['Z_reached_at']))
    for curve, value, color, label, name, reached in parts:
        if curve is not None:
            x, y, style = curve
            plot_styled(ax, x, y, style, color=color, zorder=4, label=label)
            value_label = rf'Complete value of: ${name} = {value:+.4f}$'
        else:                       # no running curve: the constant is the part
            value_label = label
        if reached is None:
            ax.axhline(value, color=color, ls=':', lw=DOTTED_LINE_WIDTH, zorder=2,
                       label=value_label)
        else:
            ax.plot(reached, value, 'o', color=color, ms=BIG_POINT_SIZE,
                    zorder=5, label=value_label)
    # the cutoff (dotted) with its value, last
    ax.axvline(view['x_cut'], color='0.35', ls=':', lw=DOTTED_LINE_WIDTH, zorder=3,
               label=view['cut_value'])
    ax.axhline(0.0, color='0.3')
    x_axis(ax, view, view['window'])
    ax.set_ylim(*analytic_window(contributions))
    ax.set_ylabel(rf'Analytical contribution to ${LN_D_PRIME}$')


def draw_total(ax, contributions, view):
    """Numerical + analytical part: the numerical part (blue) and the
    numerical part plus the analytical part (black), running onto lnD_ren
    (red)."""
    lnD_ren = contributions['lnD_ren']
    plot_styled(ax, view['x_numerical_part'], view['numerical_part'],
                view['numerical_style'], color=COLOR_NUMERICAL, zorder=4,
                label=NUMERICAL_PART_LABEL)
    plot_styled(ax, view['x_total'], view['total'], view['total_style'],
                color=COLOR_TOTAL, zorder=5,
                label=rf'Numerical part ${ANALYTICAL_PART}$')
    ax.axvline(view['x_cut'], color='0.35', ls=':', lw=DOTTED_LINE_WIDTH, zorder=3,
               label=view['cut_value'])
    ax.axhline(lnD_ren, color=COLOR_RESULT, ls='--', zorder=3,
               label=rf'${LN_D_PRIME} = {lnD_ren:.6f}$')
    lo = view['total_window'][0]
    x_axis(ax, view, view['total_window'])
    # both curves inside the window and lnD_ren, whichever side the curves
    # approach it from
    numerical_part = view['numerical_part'][view['x_numerical_part'] >= lo]
    total = view['total'][view['x_total'] >= lo]
    bottom = min(numerical_part.min(), total.min(), lnD_ren)
    top = max(numerical_part.max(), total.max(), lnD_ren)
    span = top - bottom
    ax.set_ylim(bottom - 0.15 * span, top + 0.08 * span)
    ax.set_ylabel(rf'Total contribution to ${LN_D_PRIME}$')


#: the three parts: (title, drawer, legend columns) -- the analytical part
#: lists each curve followed by its limit in one column, the summed part the
#: curves with the lines in two
PARTS = {'numerical': ('Numerical part', draw_numerical, 1),
         'analytical': ('Analytical part', draw_analytical, 1),
         'numerical_plus_analytical': ('Numerical + analytical part', draw_total, 2)}


def part_figure(contributions, cutoff, part):
    """One part of the final result against one cutoff ('s2' or 'n'): a
    single panel titled '<part> vs. cutoff <Lambda^2 | n_c>', its legend below.
    Returns the figure."""
    view = cutoff_view(contributions, cutoff)
    title, draw, ncol = PARTS[part]
    # a picture <= 8 in wide (sizes: plot_common, the one set)
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    draw(ax, contributions, view)
    ax.set_title(f'{title} vs. cutoff {view["cutoff"]}')
    ax.set_xlabel(view['cutoff'])
    # below the panel, clear of its x label (the pad in font sizes)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 0.0), borderaxespad=3.3,
              ncol=ncol, handlelength=1.8, columnspacing=1.2)
    return fig


def main(cutoff, part):
    """The whole of the plot code plot_lnD_ren_<part>_part_vs_<cutoff>: the
    standard command line, the numbers (compute_contributions) and the one
    picture (part_figure), written as <plot code name>_<bounce>.png."""
    args = make_cli(f"vgeneral_phi_v2: the {PARTS[part][0].lower()} of the "
                    f"final result ln D' against "
                    f"{'Lambda^2' if cutoff == 's2' else 'n'}")
    fig = part_figure(compute_contributions(args), cutoff, part)
    save(fig, args.out_dir, f'plot_lnD_ren_{part}_part_vs_{cutoff}'
                            f'_vgeneral_phi_v2_{bounce_label(args)}.png')
    plt.close(fig)
