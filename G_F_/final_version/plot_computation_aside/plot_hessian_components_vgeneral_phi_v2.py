#!/usr/bin/env python3
"""plot_hessian_components_vgeneral_phi_v2.py -- the entries of the Hessian in
the primed field space frame along the bounce, [H'(phi_b(r))]_ij against r,
from hessian_components_wall_<tag>.npz (R, H_b_matrix, r_w_per_field, m2, N).

Every entry is drawn with its false vacuum value m_i^2 delta_ij as a dotted
line of the same color, and the radius r_w,i of the steepest slope of every
bounce profile phi^b_i as a dashed vertical line (none for a profile the
bounce does not move).  One or two fields: all entries in one panel; three or
more: one panel per entry i <= j at its slot (i, j) of the matrix, the lower
triangle (the same entries: H' is symmetric) left empty.

WRITES  <out-dir>/plot_hessian_components_vgeneral_phi_v2_<bounce>.png
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from plot_aside_common_vgeneral_phi_v2 import parse_cli, read_aside_npz
from plot_common_vgeneral_phi_v2 import (DOTTED_LINE_WIDTH, bounce_label,
                                         legend_outside, save)

#: colors of the per-component wall lines (one per bounce component)
WALL_COLORS = ('crimson', 'darkgreen', 'purple', 'saddlebrown', 'teal')

#: the legend entry of the dotted false-vacuum lines
FV_VALUE_LABEL = r"$[H'(\phi^v)]_{ij} = \delta_{ij}\, m_i^2$"


def independent_entries_with_fv(m2):
    """The N(N+1)/2 entries i <= j of the symmetric Hessian: for each, (i, j),
    its legend label [H'(phi^b_1(r), .., phi^b_N(r))]_ij and its false vacuum
    value m_i^2 delta_ij."""
    N = len(m2)
    bounce = ', '.join(rf'\phi^b_{{{k + 1}}}(r)' for k in range(N))
    return [(i, j, rf"$[H'({bounce})]_{{{i + 1}{j + 1}}}$",
             float(m2[i]) if i == j else 0.0)
            for i in range(N) for j in range(i, N)]


def draw_entry(ax, R, entry, fv_value, label):
    """One entry against r, and its false vacuum value as a dotted line of the
    same color."""
    line, = ax.plot(R, entry, label=label)
    ax.axhline(fv_value, color=line.get_color(), ls=':', lw=DOTTED_LINE_WIDTH)
    ax.grid(True)


def draw_walls(ax, r_w_per_field, label_them):
    """A dashed vertical line at r_w,i for every bounce profile the bounce
    moves (r_w,i not NaN), with a legend label only if label_them."""
    for i, r_w_i in enumerate(r_w_per_field):
        if np.isnan(r_w_i):
            continue
        ax.axvline(r_w_i, color=WALL_COLORS[i % len(WALL_COLORS)], ls='--',
                   label=(rf"steepest slope of $\phi^b_{{{i + 1}}}$"
                          if label_them else '_nolegend_'))


def figure_one_panel(R, H_b_matrix, entries, r_w_per_field):
    """One or two fields: all entries in one panel."""
    # a picture <= 8 in wide with its legend (sizes: plot_common)
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for i, j, label, fv_value in entries:
        draw_entry(ax, R, H_b_matrix[:, i, j], fv_value, label)
    # an empty curve: only the legend entry of the dotted lines
    ax.plot([], [], color='0.4', ls=':', lw=DOTTED_LINE_WIDTH, label=FV_VALUE_LABEL)
    draw_walls(ax, r_w_per_field, label_them=True)
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"Entries of the Hessian $[H'(\overline{\phi}^{\,b}(r))]_{ij}$")
    legend_outside(ax)
    return fig


def figure_entry_grid(R, H_b_matrix, entries, r_w_per_field, N):
    """Three fields or more: one panel per entry i <= j at its slot (i, j) of
    the matrix, each with its own axes (the entries can differ by orders of
    magnitude); the panel titles name the entries, one legend beside the grid
    the dashed and dotted lines."""
    fig, axes = plt.subplots(N, N, figsize=(3.8 * N, 2.8 * N), squeeze=False)
    for ax in axes.ravel():
        ax.set_visible(False)
    for i, j, label, fv_value in entries:
        ax = axes[i, j]
        ax.set_visible(True)
        first_panel = (i == 0 and j == 0)
        draw_entry(ax, R, H_b_matrix[:, i, j], fv_value, '_nolegend_')
        draw_walls(ax, r_w_per_field, label_them=first_panel)
        ax.set_title(label)
        ax.set_xlabel('$r$')
        if i == j:
            ax.set_ylabel(r"Entry of the Hessian $[H'(\overline{\phi}^{\,b}(r))]_{ij}$")
        if first_panel:
            ax.plot([], [], color='0.4', ls=':', lw=DOTTED_LINE_WIDTH, label=FV_VALUE_LABEL)
    fig.suptitle("The Hessian is symmetric: the empty lower triangle repeats "
                 "the upper one")
    fig.tight_layout()
    # one legend for the whole grid, placed beside it so no panel is covered
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(1.0, 0.98),
               borderaxespad=0.0)
    return fig


def main():
    args = parse_cli('aside figure: all entries of H_b_matrix, the full '
                    'Hessian with the bounce inserted, with the walls marked')
    data = read_aside_npz(args, 'hessian_components_wall')
    R = data['R']
    H_b_matrix = data['H_b_matrix']
    r_w_per_field = data['r_w_per_field']
    N = int(data['N'])
    entries = independent_entries_with_fv(data['m2'])

    bounce_pair_name = bounce_label(args)
    if N <= 2:
        fig = figure_one_panel(R, H_b_matrix, entries, r_w_per_field)
    else:
        fig = figure_entry_grid(R, H_b_matrix, entries, r_w_per_field, N)
    save(fig, args.out_dir, f'plot_hessian_components_vgeneral_phi_v2_{bounce_pair_name}.png')


if __name__ == '__main__':
    main()
