#!/usr/bin/env python3
"""plot_vacua_vgeneral_phi_v2.py -- the picture of step 1 of the driver: the
vacua of the potential in the landscape, the inverted potential -V, in the
original field space frame.  Every vacuum is a dot with its label (TV = the
true vacuum, the highest point of -V; M0, M1, ... the vacua below it; FV =
the false vacuum, the lowest) and its height -V.  From this picture the user
chooses two vacua of different height, a bounce <false>_<true>.

    N = 1   the curve -V(phi_1)
    N = 2   -V(phi_1, phi_2) as a contour map over a rectangle that holds all
            vacua with a margin
    N = 3   the positions of the vacua in field space (-V cannot be drawn
            over three fields), colored by their height
    N > 3   no picture: the list of stage 0 holds the same information

The declared fields are named phi_1, phi_2, ... in their declared order, and
V is drawn without its constant term c, as in the list of stage 0.

READS   <data-dir>/vacua_vgeneral_phi_v2.npz (stage 0 without --pair):
        fields, params, vacuum_labels, vacuum_positions.
WRITES  plot_vacua_vgeneral_phi_v2.png into --out-dir (default: --data-dir).
"""
import argparse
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

from plot_common_vgeneral_phi_v2 import save
from potential_vgeneral_phi_v2 import V_numeric, params_no_const


def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2: the vacua of the potential in the '
                    'inverted potential -V, with their labels and heights '
                    '(one, two or three fields)')
    ap.add_argument('--data-dir',
                    default=os.environ.get('VGENERAL_PHI_DATA', '.'),
                    help='data directory holding vacua_vgeneral_phi_v2.npz '
                         '(default $VGENERAL_PHI_DATA, else .)')
    ap.add_argument('--out-dir', default=None,
                    help='figure folder (default: --data-dir)')
    args = ap.parse_args()

    vacua_npz = os.path.join(args.data_dir, 'vacua_vgeneral_phi_v2.npz')
    if not os.path.isfile(vacua_npz):
        raise SystemExit(f'[ABORT] {vacua_npz} not found -- run stage 0 '
                         f'without --pair first (bounce_vgeneral_phi_v2).')
    with np.load(vacua_npz) as vacua_data:
        fields = tuple(str(f) for f in vacua_data['fields'])
        # V without its constant term c, as in the list of stage 0
        params = params_no_const(vacua_data['params'], fields)
        vacuum_labels = [str(label) for label in vacua_data['vacuum_labels']]
        vacuum_positions = np.asarray(vacua_data['vacuum_positions'], float)
    N = len(fields)
    if N > 3:
        print(f'[plot_vacua] no picture of the vacua for N = {N} fields '
              f'(more than three): the list of stage 0 holds the same '
              f'information.')
        return

    # the height of every vacuum in the inverted potential
    heights = -np.asarray(V_numeric(vacuum_positions, params, fields), float)
    vacuum_texts = [f'{label}: {height:.5g}'
                    for label, height in zip(vacuum_labels, heights)]
    # the declared fields in the picture: field fields[i] is phi_{i+1}
    phi_labels = [rf'\phi_{{{i + 1}}}' for i in range(N)]
    minus_V_label = rf"-V({', '.join(phi_labels)})"
    # the box of field space that holds all vacua, widened on every side by
    # a quarter of its widest side, so that a field in which all vacua agree
    # still gets a visible axis; phi_axes[i] = the values of phi_{i+1} on it
    box_lo, box_hi = vacuum_positions.min(axis=0), vacuum_positions.max(axis=0)
    margin = 0.25 * np.max(box_hi - box_lo)
    phi_axes = [np.linspace(box_lo[i] - margin, box_hi[i] + margin, 200)
                for i in range(N)]

    if N == 1:
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        ax.plot(phi_axes[0], -V_numeric(phi_axes[0][:, None], params, fields))
        ax.plot(vacuum_positions[:, 0], heights, 'o', color='blue')
        for text, position, height in zip(vacuum_texts, vacuum_positions,
                                          heights):
            ax.annotate(text, (position[0], height),
                        textcoords='offset points', xytext=(0, 7),
                        ha='center', color='blue')
        ax.margins(y=0.15)         # room for the label above the highest vacuum
        ax.set_ylabel(f'${minus_V_label}$')
        ax.grid(True)
    elif N == 2:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        # -V on the grid of the two axes
        phi_1, phi_2 = np.meshgrid(phi_axes[0], phi_axes[1])
        minus_V_grid = -V_numeric(np.stack([phi_1, phi_2], axis=-1), params,
                                  fields)
        filled = ax.contourf(phi_1, phi_2, minus_V_grid, levels=30,
                             cmap='viridis', alpha=0.75)
        ax.contour(phi_1, phi_2, minus_V_grid, levels=30, colors='k',
                   linewidths=0.3, alpha=0.35)
        fig.colorbar(filled, ax=ax, label=f'${minus_V_label}$')
        ax.scatter(vacuum_positions[:, 0], vacuum_positions[:, 1], c='blue',
                   s=60.0, zorder=5)
        # the label right of its dot, but left of it in the right half of the
        # picture, so that the frame never cuts it
        for text, position in zip(vacuum_texts, vacuum_positions):
            right_half = position[0] > 0.5 * (box_lo[0] + box_hi[0])
            ax.annotate(text, position, textcoords='offset points',
                        xytext=(-6, 6) if right_half else (6, 6),
                        ha='right' if right_half else 'left', color='blue')
        ax.set_ylabel(f'${phi_labels[1]}$')
    else:
        fig = plt.figure(figsize=(6.8, 5.2))
        ax = fig.add_subplot(1, 1, 1, projection='3d')
        dots = ax.scatter(vacuum_positions[:, 0], vacuum_positions[:, 1],
                          vacuum_positions[:, 2], c=heights, cmap='viridis',
                          s=60.0, depthshade=False)
        fig.colorbar(dots, ax=ax, shrink=0.7, pad=0.12,
                     label=f'height ${minus_V_label}$ of the vacuum')
        for text, position in zip(vacuum_texts, vacuum_positions):
            ax.text(*position, f'  {text}', color='blue')
        ax.set_ylabel(f'${phi_labels[1]}$')
        ax.set_zlabel(f'${phi_labels[2]}$')
    ax.set_xlabel(f'${phi_labels[0]}$')
    ax.set_title(f'The vacua: label and height ${minus_V_label}$')
    fig.tight_layout()
    save(fig, args.out_dir or args.data_dir, 'plot_vacua_vgeneral_phi_v2.png')


if __name__ == '__main__':
    main()
