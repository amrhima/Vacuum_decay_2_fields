#!/usr/bin/env python3
"""plot_lnD_ren_high_n_fit_vgeneral_phi_v2.py -- the fit function behind the
high-n tail Zcal: (n+1)^3 I_n(s2 = inf) of the computed waves against n
(points), the fit function times (n+1)^3 (line; beyond n_max the
continuation that Zcal sums), the fit window [n_start, n_max] (n_start =
fit_n_start) and the two limits for n -> inf, the fit coefficient a and the
analytical coefficient A3,

    I_n(inf) = I_n(s2_max) + T_n(s2_max),   n = 2..n_max,
    I_n(inf) = a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7,   fitted on n = fit_n_start..n_max,
    Zcal     = sum_{n > n_max} I_n(inf)
             = a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2),
    A3       = (1/16) Int_0^inf dr r^5 tr[U_int^3],   the value of a that the
               term of Born order 3 in U_int predicts.

Nothing is refitted: the stored fit is drawn, and the plot code stops with
[ABORT] if the stored Zcal is not the zeta sum of the stored coefficients.

READS   lnD_ren_<tag>.npz (the fit of stage 4 is copied there): band_n,
        I_n_inf, fit_a, fit_b, fit_c, fit_n_start, A3, n_max, Zcal.
WRITES  plot_lnD_ren_high_n_fit_vgeneral_phi_v2_<bounce>.png into --out-dir
        (default: the run's folder
        pictures/pictures_<potential>_<bounce>/computation/).
"""
import os
import sys

import numpy as np
from scipy.special import zeta

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from plot_common_vgeneral_phi_v2 import (DOTTED_LINE_WIDTH, POINT_SIZE,
                                         bounce_label, legend_outside, load_run,
                                         make_cli, save, tex_number)

#: the fit function is drawn up to N_CONTINUED * n_max: its continuation
#: beyond n_max is what Zcal sums
N_CONTINUED = 3
#: the stored Zcal must equal the zeta sum of the stored coefficients within
#: CHECK_TOL max(1, |Zcal|)
CHECK_TOL = 1e-9
# the colors of the data points, of the fit function and of A3
COLOR_DATA, COLOR_FIT, COLOR_A3 = 'tab:blue', 'tab:orange', 'tab:green'


def tail_fit(lnD_ren_npz):
    """The stored high-n fit, as the panel needs it: the waves n with their
    I_n(inf), the coefficients a, b, c, A3, the fit window, and the fit
    function times (n+1)^3 = a + b/(n+1)^2 + c/(n+1)^4 on the waves
    n_fit = fit_n_start..N_CONTINUED n_max.  Stops with [ABORT] if the stored
    Zcal is not a zeta(3, n_max+2) + b zeta(5, n_max+2) + c zeta(7, n_max+2)."""
    n = np.asarray(lnD_ren_npz['band_n'], int)
    I_n_inf = np.asarray(lnD_ren_npz['I_n_inf'], float)
    a, b, c = (float(lnD_ren_npz[k]) for k in ('fit_a', 'fit_b', 'fit_c'))
    A3, Zcal = float(lnD_ren_npz['A3']), float(lnD_ren_npz['Zcal'])
    n_max, fit_n_start = int(lnD_ren_npz['n_max']), int(lnD_ren_npz['fit_n_start'])
    # n + 1 of the first wave beyond n_max: the Hurwitz zeta sums start there
    nu_first = n_max + 2.0
    Zcal_zeta = (a * zeta(3.0, nu_first) + b * zeta(5.0, nu_first)
                 + c * zeta(7.0, nu_first))
    if abs(Zcal_zeta - Zcal) > CHECK_TOL * max(1.0, abs(Zcal)):
        raise RuntimeError(f'[ABORT] stored Zcal = {Zcal:.10g} is not the zeta '
                           f'sum of the stored coefficients, {Zcal_zeta:.10g}.')
    print(f'[plot_lnD_ren_high_n_fit] fit a/(n+1)^3 + b/(n+1)^5 + c/(n+1)^7 on '
          f'n = {fit_n_start}..{n_max}: a = {a:.6g}, b = {b:.6g}, c = {c:.6g}; '
          f'A3 = {A3:.6g} (a/A3 = {a / A3:.4f}); Zcal = {Zcal:+.6f}')
    n_fit = np.arange(fit_n_start, N_CONTINUED * n_max + 1)
    nu_fit = n_fit + 1.0
    return dict(n=n, nu=n + 1.0, I_n_inf=I_n_inf, a=a, b=b, c=c, A3=A3,
                n_max=n_max, fit_n_start=fit_n_start, n_fit=n_fit,
                scaled_fit=a + b / nu_fit**2 + c / nu_fit**4)


def signed_term(x, power):
    """' + |x|/(n+1)^power' or ' - |x|/(n+1)^power' for the fit's label."""
    sign = '+' if x >= 0.0 else '-'
    return rf' {sign} {tex_number(abs(x))}/(n+1)^{power}'


def panel(ax, fit):
    """(n+1)^3 I_n(s^2 = inf) against n: the computed waves (points), the
    scaled fit on its window and beyond (line), the window (dotted, dashed)
    and the two n -> infinity limits (horizontal lines)."""
    ax.plot(fit['n'], fit['nu']**3 * fit['I_n_inf'], 'o', color=COLOR_DATA,
            ms=POINT_SIZE, mew=0, zorder=4, label=r'$(n+1)^3\, I_n(s^2 = \infty)$')
    ax.plot(fit['n_fit'], fit['scaled_fit'], '-', color=COLOR_FIT, zorder=3,
            label=(rf'fit: ${tex_number(fit["a"])}' + signed_term(fit['b'], 2)
                   + signed_term(fit['c'], 4) + '$'))
    ax.axvline(fit['fit_n_start'], color='0.35', ls=':', lw=DOTTED_LINE_WIDTH,
               label=rf'fit window starts at: $n_{{start}} = {fit["fit_n_start"]}$')
    ax.axvline(fit['n_max'], color='0.35', ls='--', lw=DOTTED_LINE_WIDTH,
               label=rf'fit window ends at: $n_{{max}} = {fit["n_max"]}$')
    ax.axhline(fit['a'], color=COLOR_FIT, ls=':', lw=DOTTED_LINE_WIDTH, zorder=2,
               label=(r'$n \to \infty$ limit of the fit function: '
                      rf'$a = {tex_number(fit["a"])}$'))
    ax.axhline(fit['A3'], color=COLOR_A3, ls='--', zorder=2,
               label=(r'$n \to \infty$ limit, the analytical coefficient: '
                      rf'$A_3 = {tex_number(fit["A3"])}$'))
    ax.set_xlim(0, fit['n_fit'][-1])
    # the y axis holds the plateau: it runs from 1.5 % beyond the larger of
    # |a|, |A3| (away from zero) to 17 % short of it (towards zero; a ~ A3 can
    # have either sign); waves outside this window are cut
    plateau = max(fit['a'], fit['A3'], key=abs)
    ax.set_ylim(sorted([1.015 * plateau, 0.83 * plateau]))
    ax.set_xlabel(r'$n$')
    ax.set_ylabel(r'$(n+1)^3\, I_n(s^2 = \infty)$')
    ax.set_title(r'High-$n$ fit function')
    ax.grid(True, which='both')
    legend_outside(ax, 'below', below=-0.25)     # clear of the n label


def main():
    args = make_cli('vgeneral_phi_v2: the fit behind the high-n tail Zcal -- '
                    '(n+1)^3 I_n(s^2 = inf) against n, the fit and its two limits')
    run = load_run(args.data_dir, args.tag, args.bounce_npz, need=('lnD_ren',))
    fit = tail_fit(run['lnD_ren'])
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    panel(ax, fit)
    save(fig, args.out_dir,
         f'plot_lnD_ren_high_n_fit_vgeneral_phi_v2_{bounce_label(args)}.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
