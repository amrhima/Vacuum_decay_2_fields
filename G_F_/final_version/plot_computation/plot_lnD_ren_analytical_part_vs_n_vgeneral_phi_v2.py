#!/usr/bin/env python3
"""plot_lnD_ren_analytical_part_vs_n_vgeneral_phi_v2.py -- the analytical
part of lnD_ren = ln(D'_{dim-reg,MSbar}), its three contributions against the
cutoff n_c of the sums over the partial waves, one point at every integer
n_c: the high-s2 tail sum_{n=2..n_c} T_n(s2_max) (green) and
-Int_{s2_max}^inf ds2 sigma_dang(s2) (violet), whose sums end at n_max and
at n = 1 with their complete values (big dots), and the high-n tail
sum_{n=n_max+1..n_c} I_n(inf) of the fit function (orange), which runs
towards Zcal (dotted).

READS   lnD_ren_<tag>.npz, sector_n0_<tag>.npz, sector_n1_<tag>.npz, the band
        slices and the bounce file.
WRITES  plot_lnD_ren_analytical_part_vs_n_vgeneral_phi_v2_<bounce>.png into
        --out-dir (default: the run's folder
        pictures/pictures_<potential>_<bounce>/computation/).
"""
import os
import sys

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from lnD_ren_parts_common_vgeneral_phi_v2 import main


if __name__ == '__main__':
    main('n', 'analytical')
