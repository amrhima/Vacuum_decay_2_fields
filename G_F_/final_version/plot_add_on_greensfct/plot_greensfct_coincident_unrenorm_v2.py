#!/usr/bin/env python3
"""plot_greensfct_coincident_unrenorm_v2.py -- the unrenormalized G(x, x, s2).

Every entry of the unrenormalized coincident Green's function in position space,

    [G(x, x, s2)]_ij = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G_n(r, r, s2)]_ij,

against r, with the sum over the partial waves cut at n_max (solid) and at
n_max/2 (dashed): the distance between the two curves shows the effect of the
UV divergence of the sum.

    python3 plot_greensfct_coincident_unrenorm_v2.py --s2 0.5

READS   greensfct_coincident_unrenorm_v2_<tag>_s2<v>.npz, written by
        add_on_greensfct/greensfct_coincident_unrenorm_v2.py: r_grid, G_unren_matrix
        (cut at n_max), G_unren_matrix_half (cut at n_half = n_max/2), n_max, n_half, s2
WRITES  plot_greensfct_coincident_unrenorm_v2_<bounce>_s2<v>.png into the run's folder
        pictures/pictures_<potential>_<bounce>/add_on_greensfct/ (or --out-dir)
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from plot_toolbox_v2 import (add_plot_cli, load_npz,
                             savefig, s2_filetag, trim_edge, resolve_tag,
                             bounce_label)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_plot_cli(ap)
    args = ap.parse_args()
    resolve_tag(args)
    coincident_unrenorm_npz = load_npz(args.data_dir,
                                       f'greensfct_coincident_unrenorm_v2_{args.tag}'
                                       f'_s2{s2_filetag(args.s2)}.npz')
    r_grid = coincident_unrenorm_npz['r_grid']
    G_unren_matrix = coincident_unrenorm_npz['G_unren_matrix']
    G_unren_matrix_half = coincident_unrenorm_npz['G_unren_matrix_half']

    k = trim_edge(r_grid)                # drop the r->0 blow-up edge
    r_grid, G_unren_matrix, G_unren_matrix_half = r_grid[k:], G_unren_matrix[k:], G_unren_matrix_half[k:]
    N = G_unren_matrix.shape[-1]

    # a picture <= 8 in wide at N = 2
    fig, axes = plt.subplots(N, N, figsize=(3.7 * N, 2.9 * N), sharex=True,
                             gridspec_kw={'hspace': 0.38})
    axes = np.atleast_2d(axes)
    for i in range(N):
        for j in range(N):
            ax = axes[i, j]
            ax.plot(r_grid, G_unren_matrix[:, i, j],
                    label=rf'$G_{{\rm unren}}$: waves $n=0$ to ${int(coincident_unrenorm_npz["n_max"])}$')
            ax.plot(r_grid, G_unren_matrix_half[:, i, j], ls='--',
                    label=rf'$G_{{\rm unren}}$: waves $n=0$ to '
                          rf'${int(coincident_unrenorm_npz["n_half"])}$')
            # the field components counted from 1 (phi'_1 is index 0)
            ax.set_title(rf'$[G(x,x)]_{{{i + 1}{j + 1}}}$')
            ax.set_xlabel(r'$r$'); ax.grid(True)
    fig.suptitle(r"Unrenormalized coincident $x$-space Green's function at "
                 rf'$s^2={float(coincident_unrenorm_npz["s2"]):g}$', y=1.0062)
    # one legend for all panels, right below the panel grid (every panel
    # draws the same two curves; the legend names the two wave ranges)
    hh, ll = axes[0, 0].get_legend_handles_labels()
    fig.legend(hh, ll, loc='upper center', bbox_to_anchor=(0.5, 0.02),
               ncol=len(ll))
    savefig(fig, args, f'plot_greensfct_coincident_unrenorm_v2_{bounce_label(args)}'
                 f'_s2{s2_filetag(args.s2)}.png')


if __name__ == '__main__':
    main()
