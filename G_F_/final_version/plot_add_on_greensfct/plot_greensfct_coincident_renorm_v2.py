#!/usr/bin/env python3
"""plot_greensfct_coincident_renorm_v2.py -- the renormalized G(x, x, s2).

Every entry of the renormalized coincident Green's function in position space
against r, with its three terms drawn separately:

    [G_{dim-reg,MSbar}(x, x, s2)]_ij
        = 1/(2 pi^2) sum_{n=0}^{n_max} (n+1)^2 [G^(k>=2)_n(r, r, s2)]_ij
          + [G^(0)_{dim-reg,MSbar}(s2, mu^2)]_ij
          + [G^(1)_{dim-reg,MSbar}(r, s2, mu^2)]_ij,

the stored G_ren_matrix (black) = G_dyson_geq2_matrix (blue) + G0_fv_ren_addback_matrix (green) +
G1_ren_addback_matrix (orange): the partial wave sum without the two subtractionwaves
(the Dyson orders k >= 2 in U_int) and the two finite addback terms, the MSbar values
of the zeroth and the first Dyson term at the renormalization scale mu.

    python3 plot_greensfct_coincident_renorm_v2.py --s2 0.5

READS   greensfct_coincident_renorm_v2_<tag>_s2<v>.npz, written by
        add_on_greensfct/greensfct_coincident_renorm_v2.py: r_grid, G_ren_matrix,
        G0_fv_ren_addback_matrix, G1_ren_addback_matrix, G_dyson_geq2_matrix, n_max, s2, mu
WRITES  plot_greensfct_coincident_renorm_v2_<bounce>_s2<v>.png into the run's folder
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
    coincident_renorm_npz = load_npz(args.data_dir,
                                     f'greensfct_coincident_renorm_v2_{args.tag}'
                                     f'_s2{s2_filetag(args.s2)}.npz')
    r_grid = coincident_renorm_npz['r_grid']
    G_ren_matrix = coincident_renorm_npz['G_ren_matrix']
    G0_fv_ren_addback_matrix = coincident_renorm_npz['G0_fv_ren_addback_matrix']
    G1_ren_addback_matrix = coincident_renorm_npz['G1_ren_addback_matrix']
    G_dyson_geq2_matrix = coincident_renorm_npz['G_dyson_geq2_matrix']
    # drop the first ~4% of the grid, as in every figure here (the same r
    # axis); G_ren and its three terms stay finite as r -> 0
    k = trim_edge(r_grid)
    r_grid, G_ren_matrix, G1_ren_addback_matrix, G_dyson_geq2_matrix = (
        r_grid[k:], G_ren_matrix[k:], G1_ren_addback_matrix[k:], G_dyson_geq2_matrix[k:])
    N = G_ren_matrix.shape[-1]

    # the scheme subscript of the formula, dim-reg over MSbar (mathtext has
    # no \substack; \underset keeps dim-reg at the height of a subscript)
    scheme = r'\underset{\overline{MS}}{\text{dim-reg}}'
    n_max = int(coincident_renorm_npz['n_max'])

    # the rows a bit further apart than the default: the two-line scheme
    # subscript of the panel titles would touch the r label above them;
    # a picture <= 8 in wide at N = 2
    fig, axes = plt.subplots(N, N, figsize=(3.7 * N, 2.9 * N), sharex=True,
                             gridspec_kw={'hspace': 0.38})
    axes = np.atleast_2d(axes)
    for i in range(N):
        for j in range(N):
            ax = axes[i, j]
            ax.plot(r_grid, G_ren_matrix[:, i, j], color='k',
                    label=rf'$[G_{{{scheme}}}(x,x)]_{{ij}}$')
            ax.plot(r_grid, G_dyson_geq2_matrix[:, i, j],
                    color='tab:blue',
                    label=rf'$\frac{{1}}{{2\pi^2}}\sum_{{n=0}}^{{{n_max}}}'
                          rf'(n+1)^2\,[G^{{(k\geq 2)}}_n(r,r)]_{{ij}}$')
            ax.axhline(G0_fv_ren_addback_matrix[i, j], color='tab:green',
                       label=rf'$[G^{{(0)}}_{{{scheme}}}]_{{ij}}$')
            ax.plot(r_grid, G1_ren_addback_matrix[:, i, j],
                    color='tab:orange',
                    label=rf'$[G^{{(1)}}_{{{scheme}}}(r)]_{{ij}}$')
            # the field components counted from 1 (phi'_1 is index 0); the
            # title aligned at its bottom, so the MSbar under dim-reg stays
            # above the frame
            ax.set_title(rf'$[G_{{{scheme}}}(x,x)]_{{{i + 1}{j + 1}}}$',
                         va='bottom')
            ax.set_xlabel(r'$r$'); ax.grid(True)
    fig.suptitle(r"Renormalized coincident $x$-space Green's function at "
                 rf'$s^2={float(coincident_renorm_npz["s2"]):g}$, '
                 rf'$\mu^2={float(coincident_renorm_npz["mu"]) ** 2:.6g}$', y=1.0372)
    # one legend for all panels, right below the panel grid (every panel draws
    # the same four curves), read row by row in the order of the docstring
    # formula: the legend fills column by column, so the handles are
    # interleaved
    hh, ll = axes[0, 0].get_legend_handles_labels()
    order = (0, 2, 1, 3)
    fig.legend([hh[o] for o in order], [ll[o] for o in order],
               loc='upper center', bbox_to_anchor=(0.5, 0.02), ncol=2)
    savefig(fig, args, f'plot_greensfct_coincident_renorm_v2_{bounce_label(args)}'
                 f'_s2{s2_filetag(args.s2)}.png')


if __name__ == '__main__':
    main()
