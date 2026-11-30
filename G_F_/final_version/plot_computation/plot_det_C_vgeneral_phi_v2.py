#!/usr/bin/env python3
"""plot_det_C_vgeneral_phi_v2.py -- the dangerous mode eigenvalues: |det C|
against s2 for the partial waves n = 0 (top panel, the negative mode) and
n = 1 (bottom panel, the zero mode), each with its zero crossing s2_z
(dashed).  C is the constant Wronskian (nu = n + 1, kappa_a^2 = m_a^2 + s2),

    C_ab(n, s2) = delta_ab + h^-_{ab}(inf)
                = delta_ab + h^-_{ab}(r_max)
                  + r_max I_nu(kappa_a r_max) K_nu(kappa_a r_max) dh^-_{ab}/dr (r_max),
    det C(n, s2_z) = 0   <=>   omega^2 = -s2_z is an eigenvalue of the
                               partial wave n.

Nothing is solved: the curves are those that stages 0a, 0b store (on a
geometric s2-grid for n = 0, a linear one across s2 = 0 for n = 1), the
dashed lines the zero crossings s2_z = -omega2_00, -omega2_10 that the mode
census of stage 0 located.  Both panels show the same linear s2 window
(s2_window).

READS   eig_n0_<tag>.npz, eig_n1_<tag>.npz: s2_scan, det_scan, omega2_00,
        omega2_10.
WRITES  plot_det_C_vgeneral_phi_v2_<bounce>.png into --out-dir (default: the
        run's folder pictures/pictures_<potential>_<bounce>/computation/).
"""
import os
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from plot_common_vgeneral_phi_v2 import (POINT_SIZE, bounce_label,
                                         legend_outside, load_run, make_cli,
                                         save, tex_number)

# the colors of the det C curve and of the zero crossing s2_z
COLOR_DET_C, COLOR_S2_Z = '#2a78d6', '#eb6834'


def s2_window(det_C_n0):
    """The s2 window of both panels, (-hi/9, hi): hi is the upper end s2_high
    of the n = 0 curve (no zero crossing lies above it) rounded up to a
    multiple of 0.5 x 10^k, 10^k <= s2_high < 10^(k+1); the part of the
    n = 1 curve below -hi/9 is cut (s2_high = 4.46 gives (-0.5, 4.5))."""
    s2_high = float(det_C_n0['s2'][-1])
    step = 0.5 * 10.0 ** np.floor(np.log10(s2_high))
    hi = step * np.ceil(s2_high / step)
    return -hi / 9.0, hi


def det_C_curve(eig_npz, n):
    """The stored curve det C(n, s2) of the partial wave n (0 or 1) and its
    zero crossing s2_z = -omega^2_{n,0}, with the title of its panel and the
    symbol of omega^2_{n,0} for the legend."""
    omega2 = float(eig_npz[f'omega2_{n}0'])
    return dict(n=n, s2=np.asarray(eig_npz['s2_scan'], float),
                det=np.asarray(eig_npz['det_scan'], float),
                omega2=omega2, s2_z=-omega2,
                title=('Negative mode eigenvalue search' if n == 0
                       else 'Zero mode eigenvalue search'),
                # omega^2_{n,r}: the partial wave n first, then r = 0
                sym=r'\omega^2_{%d,0}' % n)


def panel(ax, curve, window):
    """One partial wave n: |det C| at the s2-grid nodes of its stored curve
    and the zero crossing s2_z, on the s2 window of both panels."""
    det_C_label = rf'$|\det[C^{{(n={curve["n"]})}}_{{\alpha\beta}}(s^2)]|$'
    ax.plot(curve['s2'], np.abs(curve['det']), color=COLOR_DET_C, marker='o',
            ms=POINT_SIZE, mew=0, label=det_C_label)
    ax.axvline(curve['s2_z'], color=COLOR_S2_Z, ls='--',
               label=(rf'zero-crossing location at $s^2_z=-{curve["sym"]}'
                      rf'={tex_number(curve["s2_z"])}$'))
    ax.set_xlim(*window)
    ax.set_yscale('log')
    ax.set_xlabel(r'$s^2$')
    ax.set_ylabel(det_C_label)
    ax.set_title(curve['title'])
    ax.grid(True, which='both')
    legend_outside(ax, 'below', below=-0.25)     # clear of the s2 label


def main():
    args = make_cli('vgeneral_phi_v2: the dangerous mode eigenvalues -- '
                    '|det C| of the constant Wronskian against s2 for the '
                    'partial waves n = 0 and n = 1, zero crossings marked')

    run = load_run(args.data_dir, args.tag, args.bounce_npz,
                   need=('eig_n0', 'eig_n1'))
    det_C_n0_n1 = {n: det_C_curve(run[f'eig_n{n}'], n) for n in (0, 1)}
    for n, curve in det_C_n0_n1.items():
        print(f'[plot_det_C] n = {n}: det C at {len(curve["s2"])} s2 nodes on '
              f'[{curve["s2"][0]:g}, {curve["s2"][-1]:g}], zero crossing '
              f's2_z = {curve["s2_z"]:.12g} -> omega2_{n}0 = '
              f'{curve["omega2"]:+.12e}')

    # the negative mode on top, the zero mode right under it
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.4),
                             gridspec_kw={'hspace': 0.75})
    window = s2_window(det_C_n0_n1[0])
    for ax, n in zip(axes, (0, 1)):
        panel(ax, det_C_n0_n1[n], window)
    save(fig, args.out_dir,
         f'plot_det_C_vgeneral_phi_v2_{bounce_label(args)}.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
