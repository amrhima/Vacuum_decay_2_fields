#!/usr/bin/env python3
"""plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2.py -- the unrenormalized
projected core equation against the upper limit Lambda^2 <= s2_max of its s2
integral, with the sum over the partial waves cut at n_max:

    Jbar''(Lambda^2) - Jbar''(0) + 5 ln(m_f^2 + Lambda^2)
        = Int_0^{Lambda^2} ds2 [Gbar(s2) - Gbar^v(s2) - 1/(omega2_00 + s2)
                                - 4/(omega2_10 + s2) + 5/(m_f^2 + s2)]
          + 5 ln(m_f^2).

The integrand (core_eq_integrand), a true trace summed over the waves
n = 0..n_max (G_trace_core_eq), is formed from the partial traces of these
waves stored in the band slices of stage 1 (the band: the partial waves
n = 2..n_max at 0 < s2 <= s2_max; its slices also hold the partial traces of
n = 0, 1 at the same s2 nodes): the negative mode and the zero mode
contributions subtracted, the five fictitious modes of eigenvalue m_f^2
added.  The integral is the s2 quadrature of the pipeline
(pipeline_quadrature.I_n_from_G_partial_trace_n: Simpson's rule in ln s2 up to
Lambda^2 plus the part below the lowest node), one point at every node from
the third on.  The curve has no plateau: without renormalization it keeps changing
with Lambda^2, the UV divergence of the unrenormalized fluctuation
determinant.

READS   the band slices, lnD_ren_<tag>.npz (n_max, s2_max, omega2_00,
        omega2_10, m2_f, deg1).
WRITES  plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2_<bounce>.png into
        --out-dir (default: the run's folder
        pictures/pictures_<potential>_<bounce>/computation/).
"""
import os
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.normpath(os.path.join(_HERE, '..', 'computation'))
for _p in (_HERE, _COMP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline_quadrature_vgeneral_phi_v2 import I_n_from_G_partial_trace_n
from plot_common_vgeneral_phi_v2 import (POINT_SIZE, bounce_label,
                                         legend_outside, load_band_tables,
                                         load_run, make_cli, save)


def core_eq_integrand(args):
    """The integrand of the core equation on the s2 nodes of the band, the
    true trace G_trace_core_eq, the sum of three lines (one fictitious mode
    replaces each removed mode, so the negative and the zero mode
    contributions and the fictitious modes belong to the waves n = 0, 1):
        n = 0:         G_partial_trace_n0_core_eq = G_partial_trace_n0_minus_fv
                           - 1/(omega2_00 + s2) + 1/(m_f^2 + s2)
        n = 1:         G_partial_trace_n1_core_eq = G_partial_trace_n1_minus_fv
                           - deg1/(omega2_10 + s2) + deg1/(m_f^2 + s2)
        n = 2..n_max:  sum_n G_partial_trace_n_minus_fv,
    with G_partial_trace_n_minus_fv = Gbar_n - Gbar^v_n the partial traces
    stored in the band slices (load_band_tables), and omega2_00, omega2_10,
    deg1 = 4 and m_f^2 from lnD_ren_<tag>.npz (once the s2 integral runs to
    infinity every m_f^2 > 0 gives the same result: 5 ln(m_f^2) outside the
    integral compensates).  A partial trace of
    n = 0, 1 that is NaN (a band node exactly on a pole, det C = 0) aborts.
    Returns s2, G_trace_core_eq, n_max, s2_max, deg1 and m_f^2."""
    run = load_run(args.data_dir, args.tag, args.bounce_npz, need=('lnD_ren',))
    n_max = int(run['lnD_ren']['n_max'])
    s2_max = float(run['lnD_ren']['s2_max'])
    band_tables = load_band_tables(args.data_dir, args.tag, args.bounce_npz,
                                   n_max, s2_max)
    s2 = band_tables['s2']
    for n in (0, 1):
        on_pole = s2[~np.isfinite(band_tables[f'G_partial_trace_n{n}_minus_fv'])]
        if on_pole.size:
            raise RuntimeError(
                f'[ABORT] the partial trace of the wave n = {n} is NaN at s2 = '
                f'{", ".join(f"{v:g}" for v in on_pole)}: the band node lies '
                f'exactly on the pole (det C = 0) -- run the band with other '
                f'nodes.')
    omega2_00 = float(run['lnD_ren']['omega2_00'])
    omega2_10 = float(run['lnD_ren']['omega2_10'])
    deg1, m2_f = float(run['lnD_ren']['deg1']), float(run['lnD_ren']['m2_f'])
    G_partial_trace_n0_core_eq = (band_tables['G_partial_trace_n0_minus_fv']
                                  - 1.0 / (omega2_00 + s2) + 1.0 / (m2_f + s2))
    G_partial_trace_n1_core_eq = (band_tables['G_partial_trace_n1_minus_fv']
                                  - deg1 / (omega2_10 + s2) + deg1 / (m2_f + s2))
    G_trace_core_eq = (G_partial_trace_n0_core_eq + G_partial_trace_n1_core_eq
                       + band_tables['G_partial_trace_n_minus_fv'].sum(axis=0))
    return s2, G_trace_core_eq, n_max, s2_max, deg1, m2_f


def main():
    args = make_cli('vgeneral_phi_v2: the projected core equation -- the s^2 '
                    'integral of its integrand (summed over n = 0..n_max) '
                    'from 0 to Lambda^2 <= s2_max, plus 5 ln(m_f^2)')
    s2, G_trace_core_eq, n_max, s2_max, deg1, m2_f = core_eq_integrand(args)
    # the number of fictitious modes: one for each removed mode, 1 + 4 = 5
    n_fict = 1.0 + deg1
    # the running integral at every node Lambda^2 = s2_j: the s2 quadrature
    # of the pipeline on the nodes up to s2_j (it needs three nodes, so the
    # first point is the third node); I_n_from_G_partial_trace_n returns -Int
    Lambda2 = s2[2:]
    core_eq = np.array([-float(I_n_from_G_partial_trace_n(s2[:j + 1],
                                                          G_trace_core_eq[:j + 1]))
                        for j in range(2, len(s2))]) + n_fict * np.log(m2_f)
    if not np.all(np.isfinite(core_eq)):
        raise RuntimeError('[ABORT] the running integral of the core equation '
                           'is not finite (the integrand holds a NaN or inf).')
    print(f'[plot_core_eq_fictitious_vs_s2] core equation at Lambda^2 = s2_max = '
          f'{Lambda2[-1]:g}: {core_eq[-1]:.6f}  (of which {n_fict:g} ln(m_f^2) = '
          f'{n_fict * np.log(m2_f):.6f}); n = 0..{n_max}')

    # the legend: the right side of the core equation alone
    label = (r'$\int_0^{\Lambda^2} ds^2 \left( \overline{G}(s^2) - '
             r'\overline{G}^{\,v}(s^2) - \frac{1}{\omega^2_{0,0}+s^2}'
             rf' - \frac{{{deg1:g}}}{{\omega^2_{{1,0}}+s^2}}'
             rf' + \frac{{{n_fict:g}}}{{m_f^2+s^2}} \right)'
             rf' + {n_fict:g}\,\ln(m_f^2)$')
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(Lambda2, core_eq, '-', color='tab:blue', marker='o',
            ms=POINT_SIZE, mew=0, label=label)
    ax.set_xscale('log')
    ax.grid(True, which='both')
    ax.set_xlabel(r'$\Lambda^2$')
    # the left side of the core equation: the integral of the five fictitious
    # modes plus 5 ln(m_f^2) is 5 ln(m_f^2 + Lambda^2), so the drawn value is
    # Jbar''(Lambda^2) - Jbar''(0) + 5 ln(m_f^2 + Lambda^2)
    ax.set_ylabel(rf"$\overline{{J}}''(\Lambda^2) - \overline{{J}}''(0)"
                  rf" + {n_fict:g}\,\ln(m_f^2+\Lambda^2)$")
    ax.set_title(rf'Unrenormalized projected core equation with cutoffs: '
                 rf'$n_{{max}} = {n_max}$, $s^2_{{max}} = {s2_max:g}$')
    legend_outside(ax, 'below')
    save(fig, args.out_dir, f'plot_core_eq_fictitious_vs_s2_vgeneral_phi_v2_'
                            f'{bounce_label(args)}.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
