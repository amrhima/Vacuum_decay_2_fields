"""greensfct_toolbox_v2.py -- shared functions of the Green's-function add-on.

The add-on (run by hand, outside the driver) computes the Green's function itself.  This file
holds what its codes share: the command line, the bounce and the h-ODE engine, the branch
solve of the partial waves at one s2 and the coincident wave of the partial wave n,

    [G_n(r, r, s2)]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2 [G_matrix(r)]_ij,
    [G_matrix]_ij     = sum_ab [delta_ia + h^+_{ia}] [C^-1]_ba [delta_jb + h^-_{jb}]
                       = delta_ij + [G_matrix_born_order_1 + G_matrix_born_order_2
                                     + G_matrix_geq3]_ij,
    kappa_i = sqrt(m_i^2 + s2),  nu = n + 1,  C = 1 + h^-(inf),

with G_matrix_born_order_1, G_matrix_born_order_2, G_matrix_geq3 the parts of G_matrix of
Born order 1, 2 and >= 3 in U_int, as the engine names them.  Dyson order k of the wave is
K_nu I_nu/r^2 times Born order k of G_matrix; the add-on names its own objects by their
Dyson order (G_n_matrix_coinc_dyson_geq2).  The delta_ij gives the zeroth Dyson term of the
wave, the free wave G^v_n(r, r), and G_matrix_born_order_1 the first Dyson term, the tadpole
wave: the two subtractionwaves of the renormalized G_ren.  The h-fundamental matrices h^pm, C and
G_matrix come from the engine (GreensFunction.solve_on_grid, branch_objects), solved on the same
U_int(r) as for lnD_ren.

READS   bounce_data_<tag>.npz (load_background: R, U_int, m_i^2, mu); band_cutoffs_<tag>.npz
        of stage 1: n_max, the default cutoff of the sums over the partial waves.
WRITES  nothing; save_greensfct_npz writes the output file of every add-on code.
"""
import glob
import os
import sys

import numpy as np

# ---- make the pipeline's computation/ importable ---------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.join(os.path.dirname(_HERE), 'computation')
for _p in (_COMP, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.dont_write_bytecode = True

from greens_function_vgeneral_phi_v2 import GreensFunction
from pipeline_helpers_vgeneral_phi_v2 import (load_background,
                                              load_stage_npz, stage_paths,
                                              atomic_savez,
                                              provenance_stamp,
                                              radius_first, tag_of_bounce_npz)
from fv_analytic_toolbox_vgeneral_phi_v2 import logI_and_logK_tables
from mode_census_vgeneral_phi_v2 import constant_wronskian_and_floor


# --------------------------------------------------------------------------- #
#  The command line and the bounce file                                       #
# --------------------------------------------------------------------------- #
def add_greensfct_cli(parser, need_n=False, need_r_grid=True):
    """The options every add-on code takes: --s2, --data-dir, --bounce-npz, --tag and --n-r,
    which need_r_grid=False leaves out (a code without a radial output grid), and --n, which
    need_n=True adds (a code of one partial wave)."""
    parser.add_argument('--s2', type=float, required=True,
                        help='spectral parameter s2 (kappa_i = sqrt(m_i^2 + s2))')
    if need_n:
        parser.add_argument('--n', type=int, required=True,
                            help='partial wave n (nu = n + 1)')
    parser.add_argument('--data-dir',
                        default=os.environ.get('VGENERAL_PHI_DATA', '.'),
                        help='the data folder of the run, where its stage files are read and '
                             'the output npz is written (default $VGENERAL_PHI_DATA, else the '
                             'current folder)')
    parser.add_argument('--bounce-npz',
                        default=os.environ.get('VGENERAL_PHI_BOUNCE_NPZ'),
                        help='bounce npz (default $VGENERAL_PHI_BOUNCE_NPZ, '
                             'else the unique bounce_data_*.npz in '
                             '--data-dir)')
    parser.add_argument('--tag', default=None,
                        help='run tag in the output file name (default: from the '
                             'bounce file name bounce_data_<tag>.npz)')
    if need_r_grid:
        parser.add_argument('--n-r', type=int, default=300,
                            help='number of radial output points (default 300)')
    return parser


def resolve_bounce(args):
    """The bounce file and the run tag.  The bounce file is --bounce-npz (default
    $VGENERAL_PHI_BOUNCE_NPZ), else the one bounce_data_*.npz in --data-dir; a missing --tag
    is read from the file name bounce_data_<tag>.npz.  No bounce file, several, or a name
    without a tag abort."""
    if args.bounce_npz:
        bounce_npz = args.bounce_npz
    else:
        hits = sorted(glob.glob(os.path.join(args.data_dir,
                                             'bounce_data_*.npz')))
        if len(hits) == 1:
            bounce_npz = hits[0]
        elif not hits:
            raise SystemExit(
                '[ABORT] no --bounce-npz given, $VGENERAL_PHI_BOUNCE_NPZ '
                f'unset, and no bounce_data_*.npz in {args.data_dir!r}.')
        else:
            raise SystemExit(
                '[ABORT] --bounce-npz not given and the data dir holds '
                'several bounce files -- pass one explicitly:\n  '
                + '\n  '.join(hits))
    if args.tag is None:
        args.tag = tag_of_bounce_npz(bounce_npz)
        print(f'[TAG] auto-discovered run tag: {args.tag}')
    return bounce_npz


def read_n_max(data_dir, tag, bounce_npz):
    """The wave cutoff n_max of this run, where the add-on's wave sums stop
    unless --n-max is given: the n_max the band driver (stage 1) stores in
    band_cutoffs_<tag>.npz, read by load_stage_npz, which checks that the
    file belongs to this bounce."""
    band_cutoffs_npz = load_stage_npz(
        stage_paths(data_dir, tag)['band_cutoffs'], bounce_npz,
        'the band driver (band_adaptive_vgeneral_phi_v2) on this bounce')
    return int(band_cutoffs_npz['n_max'])


# --------------------------------------------------------------------------- #
#  The background, the engine and the radial grid                             #
# --------------------------------------------------------------------------- #
def background_and_engine(bounce_npz):
    """The background of the bounce file (load_background: R, U_int, m_i^2, mu, ...) and the
    h-ODE engine GreensFunction built on it."""
    background = load_background(bounce_npz)
    engine = GreensFunction(background['R'], background['U_int_matrix'], background['m2'])
    return background, engine


def check_cli(args, background):
    """Aborts, before any wave is solved, on a command line no add-on code can evaluate:
    --s2 must lie above -min_i m_i^2, the threshold of the continuous spectrum, so that
    every kappa_i = sqrt(m_i^2 + s2) is real and positive; --n and --n-max must not be
    negative; the renormalization scale --mu, which stands in ln(kappa_i^2/mu^2), must be
    positive."""
    s2_threshold = -background['m_min2']
    if not args.s2 > s2_threshold:
        raise SystemExit(f'[ABORT] --s2 must exceed -min_i m_i^2 = '
                         f'{s2_threshold:g} (got --s2 {args.s2:g}).')
    for option, value in (('--n', getattr(args, 'n', None)),
                          ('--n-max', getattr(args, 'n_max', None))):
        if value is not None and value < 0:
            raise SystemExit(f'[ABORT] {option} must be >= 0 (got {value}).')
    mu = getattr(args, 'mu', None)
    if mu is not None and not mu > 0:
        raise SystemExit(f'[ABORT] --mu must be positive (got --mu {mu:g}).')


def radial_grid(engine, n_r):
    """The radial grid of the outputs: n_r equally spaced radii from r_start to r_max, the
    radii where the - branch and the + branch start (the engine solves a branch only on a
    grid with these two ends).  LSODA chooses its own steps; n_r only sets where the
    solution is read out."""
    return np.linspace(engine.r_start, engine.r_max, int(n_r))


# --------------------------------------------------------------------------- #
#  The branch solve of the partial waves at one s2                            #
# --------------------------------------------------------------------------- #
def solve_waves(engine, n_values, s2, r_grid):
    """Both branches of every partial wave n of n_values at s2, solved on r_grid by the
    engine in one call per branch for all these waves (GreensFunction.solve_on_grid, as the
    band solves the waves of one s2 node) and assembled wave by wave by its branch_objects.
    Returns the list of the dicts of branch_objects, one per wave in the order of n_values
    (npts = len(r_grid)):
      h_minus_matrix, h_plus_matrix
                               (npts, N, N)  the h-fundamental matrices h^-(r), h^+(r)
      one_plus_h_minus_matrix  (npts, N, N)  delta_ia + h^-_{ia}(r)
      one_plus_h_plus_matrix   (npts, N, N)  delta_ia + h^+_{ia}(r)
      C_matrix, C_inv_matrix   (N, N)        the constant Wronskian and its inverse
      G_matrix                 (npts, N, N)  sum_ab [1 + h^+]_ia [C^-1]_ba [1 + h^-]_jb
      G_matrix_born_order_1, G_matrix_born_order_2
                               (npts, N, N)  its parts of Born order 1 and 2 in U_int
      G_matrix_geq3            (npts, N, N)  its part of Born order >= 3
      kappa_i                  (N,)          sqrt(m_i^2 + s2)
      nu                       ()            n + 1
    The stacks are [radius, field component i, basisfunction a], the parts of G_matrix
    [radius, i, j].

    GUARD CROSSING.  G_n is the full Green's function of the wave, not projected: at an
    eigenvalue omega^2 = -s2 of the wave (for n = 0, 1 the negative mode and the zero
    modes) det C = 0, C^-1 does not exist and G_n has a pole.  The solve aborts when an
    eigenvalue of C is zero within crossing_floor, the smaller of two estimates of its
    accuracy:
      * census_floor, the floor of the mode census (mode_census.constant_wronskian_and_floor),
        too large at high n, where an entry of C - 1 grows by many orders of magnitude
        while the eigenvalues of C stay near 1;
      * engine.rtol times the largest |eigenvalue| of C, at least 1 (the identity part of
        C), too large at small n when a heavier field component feeds a lighter one (the
        eigenvalues of C then spread over many orders of magnitude).
    """
    # one row per wave: (len(n_values), 8, N, N, npts)
    states_minus = engine.solve_on_grid('-', n_values, s2, r_grid)
    states_plus = engine.solve_on_grid('+', n_values, s2, r_grid)
    waves = []
    for n, state_minus, state_plus in zip(n_values, states_minus, states_plus):
        branch_objects = engine.branch_objects(n, s2, state_minus, state_plus)
        _, lam_C, census_floor = constant_wronskian_and_floor(
            engine, n, s2, branch_objects['C_matrix'])
        lam = np.abs(lam_C)
        crossing_floor = np.minimum(census_floor,
                                    engine.rtol * max(1.0, float(np.max(lam))))
        k = int(np.argmin(lam / crossing_floor))    # the eigenvalue nearest its floor
        if lam[k] <= crossing_floor[k]:
            raise RuntimeError(
                f'[ABORT CROSSING] partial wave n={n}: det C = 0 at s2={s2:g} within the '
                f'accuracy of the solve (an eigenvalue of C, {lam[k]:.2e}, is below its '
                f'accuracy floor {crossing_floor[k]:.2e}): omega^2 = -s2 is an eigenvalue '
                f'of this wave, where G_n has a pole.  Choose another s2.')
        waves.append(branch_objects)
    return waves


def solve_branches(engine, n, s2, r_grid):
    """Both branches of the one partial wave n at s2: the dict of branch_objects that
    solve_waves gives for the wave n alone."""
    return solve_waves(engine, [n], s2, r_grid)[0]


# --------------------------------------------------------------------------- #
#  The free modefunctions, the angular weight and the coincident wave         #
# --------------------------------------------------------------------------- #
def log_bessel_tables(nu, kappa_i, r_grid):
    """(ln I_nu(kappa_i r), ln K_nu(kappa_i r)), shape (N, nr) each, for every field
    component i and radius r of r_grid: logI_and_logK_tables of the Bessel toolbox (its
    large-order form takes over where scipy's scaled values leave the range of float64)."""
    return logI_and_logK_tables(nu, np.outer(kappa_i, r_grid))


def fv_weight_matrix(nu, kappa_i, r_grid, same_block_matrix):
    """The product of the free modefunctions in every coincident wave, shape (nr, N, N),
        [W(r)]_ij = B^+_i(r) B^-_j(r) = K_nu(kappa_i r) I_nu(kappa_j r)/r^2,
    so that [G_n(r, r, s2)]_ij = [W(r)]_ij [G_matrix(r)]_ij; its diagonal is the free wave
    [G^v_n(r, r, s2)]_ii.  It is formed from logarithms, because K_nu and I_nu alone can
    leave the range of float64.  For i, j in one block of U_int the exponent
        ln K_nu(kappa_i r) + ln I_nu(kappa_j r)
            = ln[I_nu K_nu](kappa_i r) + ln[I_nu(kappa_j r)/I_nu(kappa_i r)]
    stays below BESSEL_LOG_RATIO_MAX: the first term is negative, and the second is the
    ratio bounded by the engine's GUARD BESSEL-RATIO (checked at r_max, where it is
    largest, in the branch solve at this (n, s2)).  A pair in different blocks
    (engine.same_block_matrix) is not coupled: its weight is 0."""
    logI, logK = log_bessel_tables(nu, kappa_i, r_grid)      # (N, nr) each
    log_fv_weight_matrix = np.where(same_block_matrix[:, :, None],
                                    logK[:, None, :] + logI[None, :, :], -np.inf)   # (i, j, r)
    fv_weight_matrix_r = np.exp(log_fv_weight_matrix) / r_grid[None, None, :]**2
    return radius_first(fv_weight_matrix_r)            # layout: (nr, N, N)


def chebyshev_U(n_max, x):
    """U_0..U_n_max at scalar x by the stable recurrence
    U_0 = 1, U_1 = 2x, U_{n+1} = 2x U_n - U_{n-1} -- the angular weight
    (n+1) U_n(cos theta) of every position-space wave sum (U_n(1) = n+1)."""
    U = np.empty(n_max + 1)
    U[0] = 1.0
    if n_max >= 1:
        U[1] = 2.0 * x
    for n in range(1, n_max):
        U[n + 1] = 2.0 * x * U[n] - U[n - 1]
    return U


def coincident_wave(engine, branch_objects, r_grid):
    """The coincident wave of the partial wave n and its part of Dyson order >= 2 in U_int,
    shape (nr, N, N) each, from the branch_objects of the wave n (solve_waves):
        G_n_matrix_coinc            = [G_n(r, r, s2)]_ij        = [W]_ij [G_matrix]_ij,
        G_n_matrix_coinc_dyson_geq2 = [G^(k>=2)_n(r, r, s2)]_ij
                                    = [W]_ij [G_matrix_born_order_2 + G_matrix_geq3]_ij,
    [W]_ij = K_nu(kappa_i r) I_nu(kappa_j r)/r^2 (fv_weight_matrix).
    G_n_matrix_coinc_dyson_geq2 is the wave without its two subtractionwaves, the free wave
    (delta_ij) and the tadpole wave (G_matrix_born_order_1); it is formed from the Born orders
    2 and >= 3 of G_matrix, not as a difference of waves, so nothing large cancels.  The caller
    applies the weight (n+1)^2/(2 pi^2).  Traced, (n+1)^2 sum_i Int dr r^3 [.]_ii, the two are
    partial traces of the determinant (GreensFunction.G_partial_traces): G_n_matrix_coinc minus
    the free wave gives G_partial_trace_n_minus_fv(n, s2), G_n_matrix_coinc_dyson_geq2 gives
    G_partial_trace_n_born_order_2 + G_partial_trace_n_geq3."""
    fv_weight_matrix_r = fv_weight_matrix(branch_objects['nu'], branch_objects['kappa_i'],
                                          r_grid, engine.same_block_matrix)    # (nr, N, N)
    G_n_matrix_coinc = fv_weight_matrix_r * branch_objects['G_matrix']
    G_n_matrix_coinc_dyson_geq2 = fv_weight_matrix_r * (
        branch_objects['G_matrix_born_order_2'] + branch_objects['G_matrix_geq3'])
    return G_n_matrix_coinc, G_n_matrix_coinc_dyson_geq2


# --------------------------------------------------------------------------- #
#  Output                                                                      #
# --------------------------------------------------------------------------- #
def save_greensfct_npz(path, bounce_npz, background, **arrays):
    """atomic_savez with the pipeline's provenance stamp; `background` is
    the load_background dict of bounce_npz (m2, params, fields)."""
    atomic_savez(path, **arrays, **provenance_stamp(bounce_npz, background['m2'],
                                                    background['params'], background['fields']))
    print(f'[WROTE] {path}')
