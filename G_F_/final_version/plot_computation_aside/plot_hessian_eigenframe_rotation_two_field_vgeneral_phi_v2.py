#!/usr/bin/env python3
"""plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2.py -- two fields
only: the rotation of the eigenvectors of the Hessian H' = H'(phi_b(r)) in the
primed field space frame against the primed axes,

    theta'(r) = 1/2 atan2(2 [H']_12, [H']_11 - [H']_22),
    e'^(1)(r) = (cos theta', sin theta'),   e'^(2)(r) = (-sin theta', cos theta'),

the formula of the angle theta^v that diagonalizes H(phi_fv) and defines the
primed frame, with H'(phi_b(r)) in place of H(phi_fv).  atan2 makes e'^(1) the
eigenvector of the larger eigenvalue, so theta' -> 0 deep in the false vacuum
region when m_1 > m_2.  From hessian_eigenproblem_<tag>.npz (R, H_b_matrix, r_w, N).
Top: e'^(1), e'^(2) as unit arrows in the (phi'_1, phi'_2) plane at N_ARROWS
radii; bottom: theta'(r) in degrees, in [-90, 90], with the bubble wall
radius r_w.  theta' wraps between +90 and -90 degrees where [H']_12 changes
sign while [H']_11 < [H']_22 (the same axis), and jumps by 90 degrees where
the two eigenvalues cross (e'^(1) moves to the other axis, e.g. for
[H']_12 = 0: no mixing).

WRITES  <out-dir>/plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2_<bounce>.png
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
from plot_common_vgeneral_phi_v2 import bounce_label, legend_outside, save

#: arrows drawn per eigenvector, at radii spaced evenly in r over the bounce grid
N_ARROWS = 36


def draw_eigenvector_arrows(ax, R, theta):
    """TOP panel, a 3-D box (r, phi'_1, phi'_2): at N_ARROWS radii, evenly
    spaced in r, the unit arrows e'^(1) (blue) and e'^(2) (orange) rooted on
    the r axis.  Each radius takes the first grid point at or beyond it (grid
    points themselves would bunch the arrows in the wall, where the radial
    grid is dense)."""
    sample = np.unique(np.searchsorted(R, np.linspace(R[0], R[-1], N_ARROWS)))
    r, theta = R[sample], theta[sample]
    arrows = ((np.cos(theta), np.sin(theta),
               r"$e'^{(1)}(r) = (\cos\theta', \sin\theta')$"),
              (-np.sin(theta), np.cos(theta),
               r"$e'^{(2)}(r) = (-\sin\theta', \cos\theta')$"))
    for alpha, (component_1, component_2, label) in enumerate(arrows):
        color = f'C{alpha}'
        ax.quiver(r, np.zeros_like(r), np.zeros_like(r), np.zeros_like(r),
                  component_1, component_2, color=color, arrow_length_ratio=0.12)
        ax.plot([], [], color=color, label=label)
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"$\phi'_1$")
    ax.set_zlabel(r"$\phi'_2$")
    ax.set_ylim(-1.0, 1.0)
    ax.set_zlim(-1.0, 1.0)
    # the phi'_1 axis points toward the viewer: the e'^(1) arrows come out of
    # the box and the e'^(2) arrows point up, so the two do not cross
    ax.invert_yaxis()
    legend_outside(ax)


def draw_rotation_angle(ax, R, theta, r_w):
    """BOTTOM panel: theta'(r) in degrees and the bubble wall radius r_w."""
    ax.plot(R, np.degrees(theta),
            label=r"$\theta'(r) = \frac{1}{2}\,\mathrm{atan2}(2 [H']_{12},\,"
                  r" [H']_{11} - [H']_{22})$,"
                  "\n" r"$H' = H'(\overline{\phi}^{\,b}(r))$")
    ax.axvline(r_w, color='crimson', ls='--',
               label=rf'$r_w = {r_w:.2f}$')
    ax.set_xlabel('$r$')
    ax.set_ylabel(r"Rotation angle $\theta'(r)$ (degrees)")
    ax.set_ylim(-95.0, 95.0)
    ax.grid(True)
    legend_outside(ax)


def main():
    args = parse_cli('aside figure: the rotation of the primed Hessian '
                     'eigenframe along the bounce: the '
                     'eigenvectors as arrows and the rotation angle (N = 2)')
    data = read_aside_npz(args, 'hessian_eigenproblem')
    if int(data['N']) != 2:
        raise SystemExit(
            f'[ABORT] the eigenframe rotation angle exists for N = 2 only '
            f'(this run has N = {int(data["N"])}).')
    R = data['R']
    H_b_matrix = data['H_b_matrix']
    r_w = float(data['r_w'])
    # theta'(r) on the whole radial grid (H_b_matrix[:, 0, 1] = [H'(phi_b(r))]_12)
    theta = 0.5 * np.arctan2(2.0 * H_b_matrix[:, 0, 1], H_b_matrix[:, 0, 0] - H_b_matrix[:, 1, 1])
    bounce_pair_name = bounce_label(args)

    k_peak = int(np.argmax(np.abs(theta)))
    print(f"[plot] theta' = {np.degrees(theta[0]):+.3f} deg at r = 0, largest "
          f"rotation {np.degrees(theta[k_peak]):+.3f} deg at r = "
          f"{R[k_peak]:.4f}, {np.degrees(theta[-1]):+.3f} deg at r_max;  "
          f"bubble wall radius r_w = {r_w:.4f}")
    for k in np.where(np.abs(np.diff(theta)) > np.pi / 4)[0]:
        print(f"[plot] theta' jumps by "
              f"{np.degrees(abs(theta[k + 1] - theta[k])):.0f} deg at "
              f"r = {R[k]:.4f} (180: a wrap at +-90 deg, the same axis; 90: "
              f"the two eigenvalues cross)")

    fig = plt.figure(figsize=(7.7, 9.0))     # a picture <= 8 in wide
    panels = fig.add_gridspec(2, 1, height_ratios=(2.0, 1.0), hspace=0.05)
    draw_eigenvector_arrows(fig.add_subplot(panels[0], projection='3d'),
                            R, theta)
    # the lower panel narrower than the box above (60 % of the width), centered
    lower = panels[1].subgridspec(1, 3, width_ratios=(0.2, 0.6, 0.2))
    draw_rotation_angle(fig.add_subplot(lower[1]), R, theta, r_w)
    save(fig, args.out_dir,
         f'plot_hessian_eigenframe_rotation_two_field_vgeneral_phi_v2_{bounce_pair_name}.png')


if __name__ == '__main__':
    main()
