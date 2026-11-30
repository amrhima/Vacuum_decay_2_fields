#!/usr/bin/env python3
"""plot_hessian_eigenvalues_vgeneral_phi_v2.py -- the eigenvalues
lambda'^(a)(r) of the Hessian in the primed field space frame along the
bounce,

    [H'(phi_b(r_k))]_ij e'^(a)_j(r_k) = lambda'^(a)(r_k) e'^(a)_i(r_k),

from hessian_eigenproblem_<tag>.npz (R, eigenvalues, m2, r_w): the curves as
the eigenproblem followed them, continuously in r from the false vacuum end,
where curve a settles on m_a^2 (the horizontal lines; curve 1 the heaviest).
Where two curves cross (decoupled fields) each label stays on its curve,
while the rotation figure keeps e'^(1) on the larger eigenvalue.  The dashed
vertical line is the bubble wall radius r_w.

WRITES  <out-dir>/plot_hessian_eigenvalues_vgeneral_phi_v2_<bounce>.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from plot_aside_common_vgeneral_phi_v2 import parse_cli, read_aside_npz
from plot_common_vgeneral_phi_v2 import (DOTTED_LINE_WIDTH, LINE_WIDTH,
                                         bounce_label, legend_outside, save)

#: line styles of the horizontal lines m_a^2, one per eigenvalue curve
FV_STYLES = ('--', ':', '-.', (0, (3, 1, 1, 1)))


def draw_eigenvalues(R, eigenvalues, m2, r_w):
    """One panel: the eigenvalue curves lambda'^(a)(r), the false vacuum
    values m_a^2 they settle on, and the bubble wall radius r_w."""
    N = eigenvalues.shape[1]
    # a picture <= 8 in wide with its legend (sizes: plot_common)
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for a in range(N):
        ax.plot(R, eigenvalues[:, a],
                label=rf"$\lambda'_{{{a + 1}}}(r)$")
    for a in range(N):
        ax.axhline(m2[a], color='k',
                   ls=FV_STYLES[a % len(FV_STYLES)],
                   # a dotted line thicker (plot_common.DOTTED_LINE_WIDTH)
                   lw=(DOTTED_LINE_WIDTH if FV_STYLES[a % len(FV_STYLES)] == ':'
                       else LINE_WIDTH),
                   label=rf"$m_{{{a + 1}}}'^{{\,2}} = {m2[a]:.4f}$")
    ax.axvline(r_w, color='crimson', ls='--',
               label=rf'$r_w = {r_w:.2f}$')
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"Eigenvalues of $[H'(\overline{\phi}^{\,b}(r))]_{ij}$")
    ax.grid(True)
    legend_outside(ax)
    return fig


def main():
    args = parse_cli('aside figure: eigenvalues of the primed Hessian along '
                    'the bounce')
    data = read_aside_npz(args, 'hessian_eigenproblem')
    R = data['R']
    eigenvalues = data['eigenvalues']
    m2 = data['m2']
    r_w = float(data['r_w'])
    bounce_pair_name = bounce_label(args)
    fig = draw_eigenvalues(R, eigenvalues, m2, r_w)
    save(fig, args.out_dir, f'plot_hessian_eigenvalues_vgeneral_phi_v2_{bounce_pair_name}.png')


if __name__ == '__main__':
    main()
