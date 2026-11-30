#!/usr/bin/env python3
"""plot_lnD_ren_analytical_part_vs_s2_vgeneral_phi_v2.py -- the analytical
part of lnD_ren = ln(D'_{dim-reg,MSbar}), its three contributions against the
cutoff Lambda^2 of the s2 integrals: the high-s2 tail
sum_{n=2..n_max} [T_n(s2_max) - T_n(Lambda^2)] (green) and
-Int_{s2_max}^{Lambda^2} ds2 sigma_dang(s2) (violet), which start at s2_max
and run towards their complete values (dotted), and the high-n tail Zcal
(orange), which does not depend on Lambda^2, as its complete value alone
(dotted).

READS   lnD_ren_<tag>.npz, sector_n0_<tag>.npz, sector_n1_<tag>.npz, the band
        slices and the bounce file.
WRITES  plot_lnD_ren_analytical_part_vs_s2_vgeneral_phi_v2_<bounce>.png into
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
    main('s2', 'analytical')
