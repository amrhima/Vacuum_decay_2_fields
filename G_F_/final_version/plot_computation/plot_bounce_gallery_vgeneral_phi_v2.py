#!/usr/bin/env python3
"""plot_bounce_gallery_vgeneral_phi_v2.py -- the pictures of the bounce of a
run, drawn from its bounce file (the driver draws them right after stage 0,
the plot runner again with the other figures).

PROFILES picture (any number of fields N): the bounce profiles phi'_i(r) in
the primed field space frame against the Euclidean radius r.  Every
component decays to 0, the false vacuum at the origin; phi'_1 belongs to the
largest squared mass m_1^2 at the false vacuum.  The legend holds the
tree-level action S_E; for N = 1 the two vacua are drawn as dotted levels.

POTENTIAL picture (N = 2, 3), in the original field space frame, phi_i the
i-th declared field, every vacuum a blue dot with its label TV, M0, M1, ...,
FV, and V drawn without its constant term c.  N = 2: the potential surface
V(phi_1, phi_2) with the bounce path (red), next to the landscape -V as a
contour map with the same path.  N = 3: the bounce path in field space,
colored by V along it; the two vacua of the bounce are the large dots.

A bounce whose mode census did not confirm exactly one negative eigenvalue
and one zero mode eigenvalue (census_accept False: the gate of stage 0
stopped it) is drawn dashed.

READS   the bounce file (--bounce-npz, else found in --data-dir): R, phi_b,
        phi_b_orig, S_E, L_matrix, false_vac, true_vac, params, fields,
        false_index, true_index, vacuum_labels, vacuum_positions,
        census_accept, pair_name.
WRITES  plot_bounce_gallery_vgeneral_phi_v2_<bounce>_profiles.png and, for
        N = 2, 3, plot_bounce_gallery_vgeneral_phi_v2_<bounce>_potential.png
        (<bounce> = the bounce name, e.g. M1_TV) into --out-dir (default: the
        run's folder pictures/pictures_<potential>_<bounce>/bounce_gallery/).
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

from plot_common_vgeneral_phi_v2 import (DOTTED_LINE_WIDTH, bounce_label,
                                         make_cli, save)
from potential_vgeneral_phi_v2 import V_numeric, params_no_const

#: the area (points^2) of every vacuum dot in the N = 2 potential picture
VACUUM_DOT_AREA = 60.0


def plot_bounce(bounce, bounce_pair_name, out_dir):
    """The pictures of one bounce from the arrays of its bounce file: the
    profiles picture and, for N = 2, 3, the potential picture, written into
    out_dir and named after the bounce name bounce_pair_name."""
    fields = tuple(str(f) for f in bounce['fields'])
    N = len(fields)
    # V without its constant term c, as in the list of the vacua of stage 0
    params = params_no_const(bounce['params'], fields)
    R = np.asarray(bounce['R'], float)
    phi_b = np.asarray(bounce['phi_b'], float)              # primed frame
    phi_b_orig = np.asarray(bounce['phi_b_orig'], float)    # original frame
    # the vacua of the potential (original frame; TV first, FV last) and the
    # places iF, iT of the false and of the true vacuum of this bounce
    vacuum_labels = [str(label) for label in bounce['vacuum_labels']]
    vacuum_positions = np.asarray(bounce['vacuum_positions'], float)
    iF, iT = int(bounce['false_index']), int(bounce['true_index'])
    # a bounce the gate of stage 0 stopped is drawn dashed
    line_style = '-' if bool(bounce['census_accept']) else '--'
    # the declared fields in the pictures: field fields[i] is phi_{i+1}
    phi_labels = [rf'\phi_{{{i + 1}}}' for i in range(N)]
    V_label = rf"V({', '.join(phi_labels)})"

    # ---- the profiles picture, in the primed field space frame ------------
    # column i of phi_b is the primed field component phi'_{i+1}(r) of
    #     phi' = L^T (phi - phi^v),
    # L the rotationmatrix (its columns the eigenvectors of the
    # Hessian at the false vacuum phi^v, the heaviest m_i^2 first): a
    # combination of the declared fields, not the declared field of the same
    # place.  Every component decays to 0, the false vacuum.
    fig_profiles, ax1 = plt.subplots(figsize=(5.6, 4.2))
    for i in range(N):
        ax1.plot(R, phi_b[:, i], line_style, label=rf"${phi_labels[i]}'(r)$")
    ax1.axhline(0.0, color='gray', ls=':', lw=DOTTED_LINE_WIDTH)
    if N == 1:
        # the two vacua as dotted levels of the primed frame: the false vacuum
        # at 0 (the line above), the true vacuum phi^T at L^T (phi^T - phi^v)
        L_matrix = np.asarray(bounce['L_matrix'], float)
        true_vac_prime = float(((np.asarray(bounce['true_vac'], float)
                                 - np.asarray(bounce['false_vac'], float)) @ L_matrix)[0])
        ax1.axhline(true_vac_prime, color='gray', ls=':', lw=DOTTED_LINE_WIDTH)
        for level, k in ((0.0, iF), (true_vac_prime, iT)):
            ax1.annotate(vacuum_labels[k], (R[-1], level), ha='right',
                         va='bottom', color='gray')
    ax1.set_xlabel(r'$r$')
    ax1.set_ylabel(r"Bounce profiles $\overline{\phi}'(r)$")
    ax1.grid(True)
    # the layout is fixed before the legend exists, so that the legend hangs
    # outside the axes, at the top right (the saved picture grows to hold
    # it): S_E as its title, then one color per component
    fig_profiles.tight_layout()
    ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
               title=rf'$S_E$ = {float(bounce["S_E"]):.4f}',
               alignment='left', frameon=True, edgecolor='gray')
    pictures = [('profiles', fig_profiles)]

    if N == 2:
        # V on a grid over the box of field space that holds the bounce path
        # and all vacua, widened on every side by a quarter of its widest
        # side (a field in which all of them agree still gets a visible axis)
        path_and_vacua = np.vstack([phi_b_orig, vacuum_positions])
        box_lo, box_hi = path_and_vacua.min(axis=0), path_and_vacua.max(axis=0)
        margin = 0.25 * np.max(box_hi - box_lo)
        phi_1, phi_2 = np.meshgrid(
            np.linspace(box_lo[0] - margin, box_hi[0] + margin, 160),
            np.linspace(box_lo[1] - margin, box_hi[1] + margin, 160))
        V_grid = V_numeric(np.stack([phi_1, phi_2], axis=-1), params, fields)
        fig_potential = plt.figure(figsize=(8.0, 3.9))
        # -- left: the potential surface V with the bounce path (red) on it;
        #    drawn in a fixed order, not by depth: the path under the
        #    translucent surface, the vacua and their labels on top
        ax2 = fig_potential.add_subplot(1, 2, 1, projection='3d')
        ax2.computed_zorder = False
        ax2.plot_surface(phi_1, phi_2, V_grid, cmap='viridis', alpha=0.55,
                         linewidth=0, antialiased=True, zorder=2)
        V_path = np.asarray(V_numeric(phi_b_orig, params, fields), float)
        ax2.plot(phi_b_orig[:, 0], phi_b_orig[:, 1], V_path, 'r' + line_style,
                 zorder=1)
        V_vacua = np.asarray(V_numeric(vacuum_positions, params, fields), float)
        for k, (label, position) in enumerate(zip(vacuum_labels,
                                                  vacuum_positions)):
            ax2.scatter(position[0], position[1], V_vacua[k], c='blue',
                        s=VACUUM_DOT_AREA, zorder=3)
            ax2.text(position[0], position[1], V_vacua[k], f'  {label}',
                     color='blue')
        ax2.set_xlabel(f'${phi_labels[0]}$')
        ax2.set_ylabel(f'${phi_labels[1]}$')
        ax2.set_zlabel(f'${V_label}$')
        # -- right: the landscape -V (every vacuum a hilltop) as a contour
        #    map, with the same bounce path
        ax3 = fig_potential.add_subplot(1, 2, 2)
        filled = ax3.contourf(phi_1, phi_2, -V_grid, levels=30, cmap='viridis',
                              alpha=0.75)
        ax3.contour(phi_1, phi_2, -V_grid, levels=30, colors='k',
                    linewidths=0.3, alpha=0.35)
        fig_potential.colorbar(filled, ax=ax3, label=f'$-{V_label}$')
        ax3.plot(phi_b_orig[:, 0], phi_b_orig[:, 1], 'r' + line_style)
        for label, position in zip(vacuum_labels, vacuum_positions):
            ax3.scatter(*position, c='blue', s=VACUUM_DOT_AREA, zorder=5)
            ax3.annotate(label, position, textcoords='offset points',
                         xytext=(6, 6), color='blue')
        ax3.set_xlabel(f'${phi_labels[0]}$')
        ax3.set_ylabel(f'${phi_labels[1]}$')
    elif N == 3:
        # the bounce path in field space (original frame), colored by V
        # along it
        fig_potential = plt.figure(figsize=(6.8, 5.2))
        ax2 = fig_potential.add_subplot(1, 1, 1, projection='3d')
        V_path = np.asarray(V_numeric(phi_b_orig, params, fields), float)
        path_dots = ax2.scatter(phi_b_orig[:, 0], phi_b_orig[:, 1],
                                phi_b_orig[:, 2], c=V_path, cmap='viridis', s=6)
        ax2.plot(phi_b_orig[:, 0], phi_b_orig[:, 1], phi_b_orig[:, 2], line_style,
                 color='gray', lw=0.8, alpha=0.7)
        fig_potential.colorbar(path_dots, ax=ax2, shrink=0.7, pad=0.12,
                               label=f'Heatmap of ${V_label}$ along the path')
        # the two vacua of the bounce as large dots ('o'), the others small
        for k, (label, position) in enumerate(zip(vacuum_labels,
                                                  vacuum_positions)):
            ax2.scatter(*position, c='blue', marker='o' if k in (iF, iT) else '.')
            ax2.text(*position, f'  {label}', color='blue')
        ax2.set_xlabel(f'${phi_labels[0]}$')
        ax2.set_ylabel(f'${phi_labels[1]}$')
        ax2.set_zlabel(f'${phi_labels[2]}$')
    if N in (2, 3):
        fig_potential.tight_layout()
        if N == 2:
            # tight_layout leaves no room for the V label of the 3-D panel:
            # more space between the panels keeps it clear of the landscape
            fig_potential.subplots_adjust(wspace=0.58)
        pictures.append(('potential', fig_potential))

    for picture, fig in pictures:
        save(fig, out_dir, f'plot_bounce_gallery_vgeneral_phi_v2_'
                           f'{bounce_pair_name}_{picture}.png', dpi=140)
        plt.close(fig)


def main():
    args = make_cli('vgeneral_phi_v2: the pictures of the bounce of a run -- '
                    'its profiles in the primed field space frame and, for '
                    'two or three fields, its path in the original frame',
                    group='bounce_gallery')
    with np.load(args.bounce_npz) as bounce:
        plot_bounce(bounce, bounce_label(args), args.out_dir)


if __name__ == '__main__':
    main()
