#!/usr/bin/env python3
"""plot_lnD_ren_numerical_part_vs_n_vgeneral_phi_v2.py -- the numerical part
of lnD_ren = ln(D'_{dim-reg,MSbar}) against the cutoff n_c of the sums over
the partial waves, up to n_max (dotted): the numerical part with the s2
integrals up to s2_max and only the waves n <= n_c, one point at every
integer n_c.

READS   lnD_ren_<tag>.npz, sector_n0_<tag>.npz, sector_n1_<tag>.npz, the band
        slices and the bounce file.
WRITES  plot_lnD_ren_numerical_part_vs_n_vgeneral_phi_v2_<bounce>.png into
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
    main('n', 'numerical')
