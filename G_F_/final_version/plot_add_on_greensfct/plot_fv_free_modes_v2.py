#!/usr/bin/env python3
"""plot_fv_free_modes_v2.py -- the free modefunctions of one partial wave n.

    B^-_{n+1}(r) = I_nu(kappa_i r)/r   (regular at r = 0),
    B^+_{n+1}(r) = K_nu(kappa_i r)/r   (decaying at r -> inf),
    kappa_i = sqrt(m_i^2 + s2),  nu = n + 1,

the modefunctions on the false vacuum, one pair per field component i
(component 1 the heaviest; i enters only through kappa_i).  On the bounce the
fundamental matrices are phi^pm_{ia}(r) = B^pm_i(r) [delta_ia + h^pm_{ia}(r)].
The figure draws ln B^pm against r: the picture of B^pm on a logarithmic axis.

    python3 plot_fv_free_modes_v2.py --s2 0.5 --n 3

READS   greensfct_off_coincident_radial_v2_<tag>_n<n>_s2<v>.npz, written by
        add_on_greensfct/greensfct_off_coincident_radial_v2.py: r_grid,
        log_B_minus_fv = ln B^-, log_B_plus_fv = ln B^+ (stored as logarithms:
        K_nu(kappa_i r)/r overflows at small r for large nu), kappa_i, n, s2
WRITES  plot_fv_free_modes_v2_<bounce>_n<n>_s2<v>.png into the run's folder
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
    free_modes_npz = load_npz(args.data_dir,
                              f'greensfct_off_coincident_radial_v2_{args.tag}_n{args.n}'
                              f'_s2{s2_filetag(args.s2)}.npz')
    r_grid = free_modes_npz['r_grid']
    log_B_minus_fv = free_modes_npz['log_B_minus_fv']   # (nr, N)
    log_B_plus_fv = free_modes_npz['log_B_plus_fv']
    kappa_i = free_modes_npz['kappa_i']
    N = len(kappa_i)
    nu = int(free_modes_npz['n']) + 1
    print('[KAPPA] kappa_i = sqrt(m_i^2 + s^2): '
          + ',  '.join(f'kappa_{i + 1} = {k:.6f}' for i, k in enumerate(kappa_i)))

    # drop the first ~4% of the grid (the K_nu blow-up next to the engine's
    # start radius would drown the y-scale), same trim as every plot here
    k0 = trim_edge(r_grid)
    r_grid, log_B_minus_fv, log_B_plus_fv = r_grid[k0:], log_B_minus_fv[k0:], log_B_plus_fv[k0:]

    # ---- the figure: one curve per field component i and branch ----------
    fig, ax = plt.subplots(figsize=(5.6, 4.0))     # a picture <= 8 in wide
    colors = plt.cm.tab10(np.arange(N) % 10)       # one color per component
    for i in range(N):
        # the legend counts the components from 1 (phi'_1 is index 0) and
        # writes B^pm_{n+1}, which carries the component i through kappa_i
        ax.plot(r_grid, log_B_minus_fv[:, i], color=colors[i],
                label=rf'$B^-_{{{nu}}}(r) = I_{{{nu}}}(\kappa_{{{i + 1}}} r)/r$')
        ax.plot(r_grid, log_B_plus_fv[:, i], ls='--', color=colors[i],
                label=rf'$B^+_{{{nu}}}(r) = K_{{{nu}}}(\kappa_{{{i + 1}}} r)/r$')
    ax.set_xlabel(r'$r$')
    ax.set_ylabel(r'$\ln(B^{\pm}(r))$')
    ax.grid(True)
    ax.set_title(rf'Free modefunctions at $n={int(free_modes_npz["n"])}$, '
                 rf'$s^2={float(free_modes_npz["s2"]):g}$')
    # the legend outside the axes, right of them at the top
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    savefig(fig, args, f'plot_fv_free_modes_v2_{bounce_label(args)}'
                 f'_n{args.n}_s2{s2_filetag(args.s2)}.png')


if __name__ == '__main__':
    main()
