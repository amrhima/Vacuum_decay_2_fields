#!/usr/bin/env python3
"""plot_G_partial_trace_n0_vgeneral_phi_v2.py -- the negative mode
contribution: the traced Green's function of the partial wave n = 0 (a partial
trace) against s2, with and without the contribution of the negative mode,

    Gbar_{n=0}(s2)   the n = 0 term of the traced Green's function, its radial
                     integral cut at r_max (G_partial_trace_n_minus_fv
                     + G_partial_trace_n_fv of the sector file), drawn at the
                     s2 nodes of stage 2a,
    Pbar_{n=0}(s2)   = 1/(omega2_00 + s2), the negative mode contribution, a
                     pole at s2_z = -omega2_00 > 0,
    Gbar'_{n=0}(s2)  = Gbar_{n=0}(s2) - Pbar_{n=0}(s2), smooth through the
                     pole.

Nothing is solved; partial_trace_sector_common draws the three curves.

READS   sector_n0_<tag>.npz (stage 2a): s2_sector, G_partial_trace_n_minus_fv,
        G_partial_trace_n_fv, deg, omega2_00; r_max of the bounce file.
WRITES  plot_G_partial_trace_n0_vgeneral_phi_v2_<bounce>.png into --out-dir
        (default: the run's folder
        pictures/pictures_<potential>_<bounce>/computation/).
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

from partial_trace_sector_common_vgeneral_phi_v2 import (
    draw_sector_unren_curves, unrenormalized_sector_facts)
from plot_common_vgeneral_phi_v2 import (bounce_label, load_run, make_cli,
                                         save)


def main():
    args = make_cli('vgeneral_phi_v2: the negative mode contribution -- the '
                    'traced Green\'s function of the partial wave n = 0, '
                    '1/(omega2_00 + s2) and their difference against s2')

    run = load_run(args.data_dir, args.tag, args.bounce_npz,
                   need=('sector_n0',))
    sector_facts = unrenormalized_sector_facts(run['sector_n0'], 0)
    r_max = float(run['bounce']['R'][-1])
    print(f'[plot_G_partial_trace_n0] n=0: deg = {sector_facts["deg"]:g}, omega2_00 = '
          f'{sector_facts["omega2"]:+.10e} -> pole at s^2 = {sector_facts["s2_z"]:.10g}; '
          f'{sector_facts["nodes"]} nodes on [{sector_facts["s2"][0]:g}, {sector_facts["s2"][-1]:g}]; '
          f'r_max = {r_max:.6g}')

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    draw_sector_unren_curves(ax, sector_facts)
    ax.set_title('Negative mode contribution')
    save(fig, args.out_dir,
         f'plot_G_partial_trace_n0_vgeneral_phi_v2_{bounce_label(args)}.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
