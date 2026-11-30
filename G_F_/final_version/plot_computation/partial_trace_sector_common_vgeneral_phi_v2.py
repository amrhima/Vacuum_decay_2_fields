"""partial_trace_sector_common_vgeneral_phi_v2.py -- the dangerous mode
contribution of one dangerous wave against s2, the picture of
plot_G_partial_trace_n0 (n = 0, the negative mode) and of
plot_G_partial_trace_n1 (n = 1, the four zero modes):

    Gbar_n(s2)          the traced Green's function of the partial wave n alone
                        (its radial integral cut at r_max), the partial trace
                        G_partial_trace_n = G_partial_trace_n_minus_fv
                        + G_partial_trace_n_fv of sector_n<n>_<tag>.npz,
    Pbar_n(s2)          = (n+1)^2/(omega^2_{n,0} + s2), the contribution of the
                        dangerous mode(s) (P_partial_trace_n),
    Gbar'_n(s2)         = Gbar_n - Pbar_n, the partial trace without it
                        (G_partial_trace_n_projected),

on the s2 nodes of the sector file; nothing is solved.
"""
import numpy as np

from plot_common_vgeneral_phi_v2 import POINT_SIZE, legend_outside


# one color per curve, and the gray of the pole mark
COLOR_G_PARTIAL_TRACE_N, COLOR_P_PARTIAL_TRACE_N, COLOR_G_PARTIAL_TRACE_N_PROJECTED = (
    '#2a78d6', '#eb6834', '#1baf7a')
COLOR_POLE_MARK = '#52514e'
#: the two curves without data points (Pbar_n and Gbar_n - Pbar_n) are drawn
#: a bit thicker than the data curve, so they stay readable on the grid
THICK_LINE_WIDTH = 2.2


def unrenormalized_sector_facts(sector_npz, n):
    """The curves of the dangerous wave n (0 or 1) from its sector npz, in a
    dict: s2, G_partial_trace_n (= Gbar_n), G_partial_trace_n_projected
    (= Gbar_n - Pbar_n), deg = (n+1)^2, omega2 = omega^2_{n,0}, s2_z = -omega2
    (the pole, det C = 0), nodes (the number of s2 nodes), mode (its name) and
    sym (the symbol of omega^2_{n,0} in the labels)."""
    s2 = np.asarray(sector_npz['s2_sector'], float)
    G_partial_trace_n = (np.asarray(sector_npz['G_partial_trace_n_minus_fv'], float)
                         + np.asarray(sector_npz['G_partial_trace_n_fv'], float))
    deg = float(sector_npz['deg'])
    omega2 = float(sector_npz[f'omega2_{n}0'])
    P_partial_trace_n = deg / (omega2 + s2)
    return dict(n=n, s2=s2, G_partial_trace_n=G_partial_trace_n,
                G_partial_trace_n_projected=G_partial_trace_n - P_partial_trace_n,
                deg=deg, omega2=omega2, s2_z=-omega2, nodes=int(len(s2)),
                mode=('negative mode' if n == 0 else 'zero mode'),
                # omega^2_{n,r}: the wave n first, then the radial number r = 0
                sym=r'\omega^2_{%d,0}' % n)


def _gap_at_pole(s2, y, s2_z):
    """s2 and y with a NaN inserted at the pole s2_z, so that no line joins
    the two sides of the pole (+inf on one side, -inf on the other)."""
    k = int(np.searchsorted(s2, s2_z))
    return np.insert(s2, k, s2_z), np.insert(np.asarray(y, float), k, np.nan)


def draw_sector_unren_curves(ax, sector_facts):
    """The three curves of one dangerous wave against s2 (log axis), with the
    legend below the axes: Gbar_n with its data points (the s2 nodes), Pbar_n
    on a fine s2 grid and Gbar'_n = Gbar_n - Pbar_n.  The y axis is linear,
    with the signed values, and cut at 4 max|Gbar'_n|: symmetric about zero
    when a curve has negative values (n = 0: Gbar_n and Pbar_n change sign at
    the pole s2_z = -omega2_00 > 0, where no line joins the two sides and a
    dash-dotted line marks the pole), else from just below zero (n = 1: the
    pole s2_z = -omega2_10 ~ 0 lies below the first node, and the ~ 4/s2 rise
    of Gbar_n and Pbar_n leaves the picture at the top).  The plot code sets
    the title."""
    n = sector_facts['n']
    s2, s2_z = sector_facts['s2'], sector_facts['s2_z']
    G_partial_trace_n_label = r'\overline{G}_{n=%d}(s^2)' % n
    P_partial_trace_n_label = r'\overline{P}_{n=%d}(s^2)' % n
    # the difference: the wave n without its dangerous mode contribution
    G_partial_trace_n_projected_label = r'\overline{G}^{\prime}_{n=%d}(s^2)' % n
    # Pbar_n is a formula, not data: drawn on a fine log grid, so the sparse
    # stretches of the sector grid leave no corners in it
    s2_fine = np.geomspace(s2[0], s2[-1], 2000)
    P_partial_trace_n_fine = sector_facts['deg'] / (sector_facts['omega2'] + s2_fine)
    # (s2, values, color, label, style, crosses the pole?): Gbar_n with its
    # data points, on top of the other two curves where they run together
    curves = (
        (s2, sector_facts['G_partial_trace_n'], COLOR_G_PARTIAL_TRACE_N,
         rf'${G_partial_trace_n_label}$',
         dict(marker='o', ms=POINT_SIZE, mew=0, zorder=4), True),
        (s2_fine, P_partial_trace_n_fine, COLOR_P_PARTIAL_TRACE_N,
         rf'${P_partial_trace_n_label} = '
         rf'{sector_facts["deg"]:g}/({sector_facts["sym"]} + s^2)$',
         dict(lw=THICK_LINE_WIDTH, zorder=3), True),
        (s2, sector_facts['G_partial_trace_n_projected'], COLOR_G_PARTIAL_TRACE_N_PROJECTED,
         rf'${G_partial_trace_n_projected_label} = '
         rf'{G_partial_trace_n_label} - {P_partial_trace_n_label}$',
         dict(lw=THICK_LINE_WIDTH, zorder=3), False))
    pole_on_axis = s2_z > float(s2[0])
    for x, y, color, label, style, crosses_pole in curves:
        x_plot, y_plot = (_gap_at_pole(x, y, s2_z) if crosses_pole and pole_on_axis
                          else (x, y))
        ax.plot(x_plot, y_plot, color=color, label=label, **style)
    if pole_on_axis:
        ax.axvline(s2_z, color=COLOR_POLE_MARK, ls='-.', zorder=2,
                   label=(f'{sector_facts["mode"]} pole at $s^2_z = '
                          f'-{sector_facts["sym"]}$'))
    lim = 4.0 * float(np.max(np.abs(sector_facts['G_partial_trace_n_projected'])))
    negative = any(float(np.min(y)) < 0.0 for _, y, *_ in curves)
    ax.set_ylim(-lim if negative else -0.05 * lim, lim)
    ax.set_xscale('log')
    ax.grid(True, which='both')     # the one grid style of plot_common
    ax.set_xlabel(r'$s^2$')
    legend_outside(ax, 'below')
