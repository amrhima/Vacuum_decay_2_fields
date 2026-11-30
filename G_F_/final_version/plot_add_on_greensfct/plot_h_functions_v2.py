#!/usr/bin/env python3
"""plot_h_functions_v2.py -- the h-basisfunctions of one partial wave n.

The fundamental matrices of the partial wave n at the spectral parameter s^2,

    phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)],
    B^-_i(r) = I_nu(kappa_i r)/r,  B^+_i(r) = K_nu(kappa_i r)/r,  nu = n + 1,

hold their deviation from the free modefunctions B^pm in the h-fundamental
matrices h^pm (row i the field component, column a the basisfunction).  The
figure draws every entry against r: left the - branch, integrated outwards
from h^- = dh^-/dr = 0 at r_start ~ 0, right the + branch, integrated inwards
from h^+ = dh^+/dr = 0 at r_max.  The legend writes the entry h^pm_{ia} as
h^{pm,alpha}_{n,i}(r), the component i of the h-basisfunction alpha = a
(both counted from 1, component 1 the heaviest).  In the false vacuum
(U_int = 0) h^pm = 0; the off-diagonal entries are nonzero only if U_int
couples the field components ([U_int]_ij != 0 for some i != j).

    python3 plot_h_functions_v2.py --s2 0.5 --n 3

READS   greensfct_off_coincident_radial_v2_<tag>_n<n>_s2<v>.npz, written by
        add_on_greensfct/greensfct_off_coincident_radial_v2.py, which solved
        h^pm (nothing is solved here): r_grid, h_minus_matrix, h_plus_matrix, n, s2
WRITES  plot_h_functions_v2_<bounce>_n<n>_s2<v>.png into the run's folder
        pictures/pictures_<potential>_<bounce>/add_on_greensfct/ (or --out-dir)
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from plot_toolbox_v2 import (add_plot_cli, load_npz, savefig,
                             s2_filetag, trim_edge, resolve_tag, bounce_label)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_plot_cli(ap, need_n=True)
    args = ap.parse_args()
    resolve_tag(args)
    h_functions_npz = load_npz(args.data_dir,
                               f'greensfct_off_coincident_radial_v2_{args.tag}_n{args.n}'
                               f'_s2{s2_filetag(args.s2)}.npz')
    r_grid = h_functions_npz['r_grid']
    h_minus_matrix = h_functions_npz['h_minus_matrix']   # (nr, N, N) each
    h_plus_matrix = h_functions_npz['h_plus_matrix']
    n = int(h_functions_npz['n'])
    N = h_minus_matrix.shape[-1]

    # drop the first ~4% of the grid, as in every figure here (the same r
    # axis); h itself stays finite there: h^- -> 0, h^+ -> C^T - 1 as r -> 0
    k0 = trim_edge(r_grid)
    r_grid, h_minus_matrix, h_plus_matrix = r_grid[k0:], h_minus_matrix[k0:], h_plus_matrix[k0:]

    # ---- the figure: every entry h^pm_{ia}(r) of both branches ------------
    # left the - branch h^-, right the + branch h^+, one color per entry
    # (i, alpha); a picture <= 8 in wide at N = 2
    fig, (axm, axp) = plt.subplots(1, 2, figsize=(7.6, 3.6), sharex=True)
    fig.subplots_adjust(wspace=0.55)     # the two panels well apart
    colors = plt.cm.tab10(np.arange(N * N) % 10)
    for i in range(N):                             # row i: field component
        for alpha in range(N):                     # column alpha: basisfunction
            c = colors[i * N + alpha]
            # the legend name h^{pm,alpha}_{n,i}(r), counted from 1 (phi'_1
            # is index 0)
            axm.plot(r_grid, h_minus_matrix[:, i, alpha], color=c,
                     label=rf'$h^{{-,{alpha + 1}}}_{{{n},{i + 1}}}(r)$')
            axp.plot(r_grid, h_plus_matrix[:, i, alpha], ls='--', color=c,
                     label=rf'$h^{{+,{alpha + 1}}}_{{{n},{i + 1}}}(r)$')
    axm.set_ylabel(r'$h^{-}(r)$-basisfunctions')
    axp.set_ylabel(r'$h^{+}(r)$-basisfunctions')
    for ax in (axm, axp):
        ax.set_xlabel(r'$r$')
        ax.grid(True)
    fig.suptitle(rf'$h^{{\pm,\alpha}}_{{n,i}}(r)$-basisfunctions at $n={n}$, '
                 rf'$s^2={float(h_functions_npz["s2"]):g}$', y=1.005)
    # one legend for both panels, below them: h^- in the upper row, h^+ in
    # the lower (the legend fills column by column, so the two branches are
    # interleaved)
    hm, lm = axm.get_legend_handles_labels()
    hp, lp = axp.get_legend_handles_labels()
    fig.legend([h for pair in zip(hm, hp) for h in pair],
               [l for pair in zip(lm, lp) for l in pair], loc='upper center',
               bbox_to_anchor=(0.5, -0.02), ncol=N * N)
    savefig(fig, args, f'plot_h_functions_v2_{bounce_label(args)}'
                 f'_n{args.n}_s2{s2_filetag(args.s2)}.png')


if __name__ == '__main__':
    main()
