#!/usr/bin/env python3
"""plot_greensfct_off_coincident_radial_v2.py -- the radial G_n(r, r', s2).

Every entry of the radial off-coincident Green's function of one partial wave
n at one s^2,

    r > r':  [G_n(r, r', s2)]_ij = sum_ab phi^+_{ia}(r) [C^-1]_ba phi^-_{jb}(r')

(r < r': (r, i) and (r', j) exchanged), as a 3-D surface over (r, r').  All
entries share one color scale, up to the 99th percentile of the diagonal
entries and at least the largest off-diagonal value: the diagonal entries are
cut flat where they exceed it.

    python3 plot_greensfct_off_coincident_radial_v2.py --s2 0.5 --n 3

READS   greensfct_off_coincident_radial_v2_<tag>_n<n>_s2<v>.npz, written by
        add_on_greensfct/greensfct_off_coincident_radial_v2.py: r_grid, G_n_matrix
        (axes r, r', i, j), n, s2
WRITES  plot_greensfct_off_coincident_radial_v2_<bounce>_n<n>_s2<v>_3d_surface.png
        into the run's folder pictures/pictures_<potential>_<bounce>/
        add_on_greensfct/ (or --out-dir)
"""
import argparse

import numpy as np

from plot_toolbox_v2 import (add_plot_cli, load_npz,
                             savefig, s2_filetag, trim_edge,
                             resolve_tag, surface_grid, bounce_label)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_plot_cli(ap, need_n=True)
    args = ap.parse_args()
    resolve_tag(args)
    radial_npz = load_npz(args.data_dir,
                          f'greensfct_off_coincident_radial_v2_{args.tag}_n{args.n}'
                          f'_s2{s2_filetag(args.s2)}.npz')
    # r_grid (nr,), G_n_matrix (nr, nr, N, N) with the axes [r, r', i, j]
    r_grid, G_n_matrix = radial_npz['r_grid'], radial_npz['G_n_matrix']
    k = trim_edge(r_grid)                     # drop the r->0 blow-up edge
    r_grid, G_n_matrix = r_grid[k:], G_n_matrix[k:, k:]

    n, s2 = int(radial_npz['n']), float(radial_npz['s2'])
    figure_title = (rf"Radial off-coincident Green's function at $n={n}$, "
                    rf'$s^2={s2:g}$')
    panel_title = r"$[G_n(r,r')]_{{ij}}$"     # {ij}: the indices of the entry

    # all panels on one scale with one color bar: the 99th percentile of the
    # diagonal entries, which are then cut flat on at most 1% of the grid
    # points (their growth along r = r' towards r = 0), and at least the
    # largest off-diagonal value, so that the off-diagonal entries are never
    # cut
    N = G_n_matrix.shape[-1]
    diagonal = max(np.nanpercentile(np.abs(G_n_matrix[:, :, i, i]), 99)
                   for i in range(N))
    offdiagonal = max((np.nanmax(np.abs(G_n_matrix[:, :, i, j]))
                       for i in range(N) for j in range(N) if i != j),
                      default=0.0)
    fig = surface_grid(r_grid, r_grid, G_n_matrix, suptitle=figure_title,
                       title_fmt=panel_title, limit=max(diagonal, offdiagonal))
    savefig(fig, args, f'plot_greensfct_off_coincident_radial_v2_'
                 f'{bounce_label(args)}_n{args.n}'
                 f'_s2{s2_filetag(args.s2)}_3d_surface.png')


if __name__ == '__main__':
    main()
