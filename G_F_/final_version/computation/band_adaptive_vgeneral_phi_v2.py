#!/usr/bin/env python3
"""band_adaptive_vgeneral_phi_v2.py -- stage 1: the band.  For the partial
waves n = 2..n_max and the spectral parameter 0 < s2 <= s2_max it computes

    G_partial_trace_n_geq3(n, s2) = Gbar^(k>=3)_n(s2)
        = (n+1)^2 sum_i Int_0^inf dr r I_nu(kappa_i r) K_nu(kappa_i r)
                                     [G_matrix_geq3(r)]_ii ,   nu = n + 1,

the partial trace of the Green's function of the partial wave n of Born order
>= 3 in U_int, the integrand of
I_n(s2_max) = -Int_0^{s2_max} ds2 G_partial_trace_n_geq3(n, s2).
The stage also finds the two numerical cutoffs s2_max and n_max and the
first wave fit_n_start of the fit window [fit_n_start, n_max] of the high-n
tail.

The band in the (n, s2) plane of
    lnD_ren = Sigma_dang + sum_{n=2..n_max} [I_n(s2_max) + T_n(s2_max)]
              + Zcal + A1_fin - A2_fin/2 :
    n = 0, 1       all s2         Sigma_dang, the two dangerous partial waves
                                  (stages 2a, 2b, 7)
    n = 2..n_max   s2 <= s2_max   the band: G_partial_trace_n_geq3 in this stage, its s2
                                  integral I_n(s2_max) in stage 3
    n = 2..n_max   s2 >  s2_max   the high-s2 tail T_n(s2_max) (stage 3)
    n >  n_max     all s2         the high-n tail Zcal (stage 4)

The cutoffs are found by the run itself.  The band is computed in rounds on
a rectangle: the waves n = 2..n_max_target on the s2 grid up to s2_target
(band_s2_grid).  In each round the h-ODE engine
(greens_function_vgeneral_phi_v2, started as --jobs worker processes that
run at the same time) computes the points of the rectangle that are still
missing.  Then four watchers test on the computed band whether the two
analytical tails may take over and the part of the n = 0, 1 partial traces above
s2_max may be dropped (evaluate_watchers): S2-PLATEAU and SECTOR-CUTOFF
decide the cutoff s2_max, N-ONSET the first wave fit_n_start of the fit window,
N-TAIL-BOUND, with the test |a/A3 - 1| <= a3_tol of the fit coefficient a
(guard N-ASYMPTOTE), the cutoff n_max.  A direction (s2 or n) that has not
passed is extended and the next round follows; the rectangle of the round in
which both directions pass is the band.  Stages 3, 4 and 7 test the cutoffs
once more as guards (S2-BAACKE; N-ASYMPTOTE, N-TAIL-BOUND; SECTOR-CUTOFF).
With --pin-n-max and --pin-s2-max the rectangle is given and not extended.

READS   the bounce file (--bounce-npz): R, phi_b (for the bubble wall radius
        r_w), m_min2 = min_i m_i^2, U_int(r) and tr[U_int^3](r); the slices of
        this tag that exist already (a run that is started again keeps them
        and computes only the missing points).
WRITES  residual_band_<tag>_s2<v>.npz, one slice per node of the s2 grid,
        written by the engine workers (v = s2 with 7 significant digits,
        '.' -> 'p'): s2, n_values and, per wave, the partial traces
        G_partial_trace_n_geq3, G_partial_trace_n_minus_fv,
        G_partial_trace_n_born_order_1, G_partial_trace_n_born_order_2; also
        G_partial_trace_n0_geq3, G_partial_trace_n1_geq3 and
        G_partial_trace_n0_minus_fv, G_partial_trace_n1_minus_fv of the waves
        n = 0, 1.  Waves added to a node in a later round:
        residual_band_<tag>_s2<v>_n<lo>to<hi>.npz.
        band_manifest_<tag>.json: the slice files of the band.
        band_cutoffs_<tag>.npz:
    n_max, s2_max     ()  the two numerical cutoffs
    s2_min            ()  the lowest node of the s2 grid
    fit_n_start       ()  the first wave of the fit window
    A3, baacke_c, baacke_c_scale
                      ()  the numbers of the bounce that the watchers use
    eps_s2, eps_n, a3_tol
                      ()  the targets of the watchers that stages 3 and 4
                          test again
    and the three stamps of every stage file.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import numpy as np

sys.dont_write_bytecode = True
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from greens_function_vgeneral_phi_v2 import LSODA_ATOL, LSODA_RTOL
from pipeline_helpers_vgeneral_phi_v2 import (add_standard_cli, atomic_savez,
                                              band_s2_text, bounce_fingerprint,
                                              load_background,
                                              parse_standard_cli,
                                              provenance_stamp,
                                              read_band_tables, stage_paths,
                                              wall_radius)
from pipeline_quadrature_vgeneral_phi_v2 import (N_WINDOW_MIN_WAVES,
                                                 band_candidate_sums,
                                                 high_n_fit)
from watchers_guards_vgeneral_phi_v2 import (analytic_moments,
                               baacke_law_holds, leading_zeta_shift,
                               watch_n_onset, watch_n_max_needed,
                               watch_s2_plateau, BAACKE_MISS_TOL,
                               SECTOR_REMAINDER_TOL, sector_high_s2_remainder_bound)


# --------------------------------------------------------------------------- #
#  The s2 grid of the band                                                    #
# --------------------------------------------------------------------------- #
def band_s2_grid(s2_target, m_min2, r_w):
    """The s2 grid of the band: the nodes at which G_partial_trace_n_geq3(n, s2) is
    computed and through which stage 3 integrates I_n(s2_max).  It ends at
    the first node >= s2_target; that node is the cutoff s2_max of the grid.
        fixed nodes  from 1e-2 to 10 a geometric grid with 12 nodes per
                     decade (ratio 10^(1/12) between two neighboring nodes),
                     from 10 to 50 equally spaced nodes with the step 2.5;
                     all in units of s2_unit = max(1, m_min2/10)
        below them   the geometric grid continued down to 1/10 of the lowest
                     s2 scale of the bounce, min(m_min2, 1/r_w^2)
        above them   the geometric grid with 12 nodes per decade continued
                     up to the first node >= s2_target
    Above 50 units the 12 nodes per decade suffice as they do below 10: the
    partial traces of the waves n >= 2 are built from terms 1/(lambda + s2)
    with eigenvalues lambda > 0 (the gate admits the one negative mode in
    n = 0 only), and such a term changes over a few units of ln s2, however
    large lambda is.
    Guard S2-STEP of stage 3 tests whether the nodes are dense enough; the
    watchers decide how far up the grid must reach."""
    # the unit of s2 of the fixed nodes: 1 for m_min2 <= 10; for a heavier
    # model the fixed nodes move up with its masses
    s2_unit = max(1.0, m_min2 / 10.0)
    s2_grid = s2_unit * np.concatenate([np.geomspace(1e-2, 10.0, 37),
                                        np.arange(12.5, 50.0001, 2.5)])
    # below the fixed nodes: until the first node lies ten times below the
    # lowest s2 scale of the bounce.  G_partial_trace_n_geq3 varies on that scale, so it
    # is smooth below the first node, where stage 3 closes the strip
    # [0, first node] with the quadratic through the three lowest nodes.
    # Two nodes are added at a time: Simpson's rule of stage 3 takes the
    # nodes in pairs of intervals from the lowest node on, so the pairs of
    # the fixed nodes are the same for every bounce.
    while s2_grid[0] > 1e-1 * min(m_min2, 1.0 / r_w**2):
        s2_grid = np.concatenate([s2_grid[0] / 10**(np.array([2.0, 1.0]) / 12), s2_grid])
    # above the fixed nodes: 12 nodes per decade, as below 10, up to the
    # first node >= s2_target
    while s2_grid[-1] < s2_target:
        s2_grid = np.append(s2_grid, s2_grid[-1] * 10.0**(1.0 / 12.0))
    # every node rounded to 7 significant digits, the digits that its slice
    # file name and the command line of the engine workers carry
    # (band_s2_text); np.searchsorted gives the position of the first node
    # >= s2_target, where the grid ends
    s2_grid = np.array([float(band_s2_text(s2)) for s2 in s2_grid])
    return s2_grid[:int(np.searchsorted(s2_grid, s2_target)) + 1]


# --------------------------------------------------------------------------- #
#  The two moments of tr[U_int^3] and the rectangle of round 1                #
# --------------------------------------------------------------------------- #
# A3 and baacke_c are radial integrals of tr[U_int^3](r); A3_scale and
# baacke_c_scale are the same integrals taken with |tr[U_int^3]|.  The
# watchers compare the band with A3 and baacke_c and the high-s2 tail rests
# on tr[U_int^3], so the run stops before any band is computed when
#   - tr[U_int^3] vanishes at every radius (for N = 2 whenever tr U_int = 0
#     along the bounce: the eigenvalues of U_int are +lambda, -lambda); its
#     computed values, the moments and their scales are then round-off.  It
#     counts as vanishing when A3_scale is at most MOMENT_REL_TOL of the same
#     integral taken with ||U_int||^3, ||U_int||^2 = sum_ij [U_int]_ij^2, the
#     largest value A3_scale can have (|tr[U_int^3]| <= ||U_int||^3);
#   - a moment cancels between the two signs of tr[U_int^3] inside the
#     bubble wall: it counts as cancelled when it is at most MOMENT_REL_TOL
#     of its scale.
MOMENT_REL_TOL = 1e-6

# By the Baacke law, |baacke_c|/(s2 + m_min2) is the size of the part of the
# sum over all waves that lies above the cutoff s2.  Round 1 starts where it
# is at most START_ENVELOPE, far above the target eps_s2: round 1 is small
# and the watchers extend it.
START_ENVELOPE = 10.0


def cutoff_first_estimate(baacke_c, m_min2, r_w):
    """The rectangle of round 1, a first estimate that the watchers extend:
        s2_first = m_min2 + |baacke_c| / START_ENVELOPE,
        n_first  = max(2, ceil(r_w sqrt(s2_first + m_min2))).
    At s2_first the part of the sum over all waves above the cutoff,
    |baacke_c|/(s2_first + m_min2), is at most START_ENVELOPE, and
    s2_first > 0 for every baacke_c.  n_first: at fixed s2 the partial trace
    G_partial_trace_n_geq3(n, s2) rises with n, is largest where the centrifugal term
    nu^2/r_w^2 at the bubble wall radius is about half of s2 + m_min2, and
    falls as nu^-5 beyond (its Born order 3 in U_int is ~ nu^2 q^-7 with
    q^2 = nu^2/r^2 + m_min2 + s2, largest at nu^2/r^2 = (2/5)(m_min2 + s2));
    n_first lies on the falling side.  The band holds at least its first
    wave n = 2."""
    s2_first = m_min2 + abs(baacke_c) / START_ENVELOPE
    n_first = max(2, int(np.ceil(r_w * np.sqrt(s2_first + m_min2))))
    return s2_first, n_first


# --------------------------------------------------------------------------- #
#  The engine workers of one round                                            #
# --------------------------------------------------------------------------- #
def engine_cmd(args, s2_list, n_block_lo, n_block_hi, suffix):
    """The command line that starts one engine worker:
    greens_function_vgeneral_phi_v2 run as a program for the s2 nodes s2_list
    and the waves n_block_lo..n_block_hi.  It writes one slice file per s2
    node; `suffix` is the end of the file name ('' or _n<lo>to<hi>)."""
    return [sys.executable,
            os.path.join(_HERE, 'greens_function_vgeneral_phi_v2.py'),
            '--s2-list', ','.join(band_s2_text(s2) for s2 in s2_list),
            '--n-min', str(n_block_lo), '--n-max', str(n_block_hi),
            '--data-dir', args.data_dir, '--tag', args.tag,
            '--file-suffix', suffix]


def run_jobs(args, jobs, round_no):
    """Run the engine jobs of one round, one job after the other.  A job is
    (s2_nodes, n_block_lo, n_block_hi, suffix): one block of waves on several
    s2 nodes.  Its nodes are dealt out in turn, in ascending s2, to the
    --jobs workers, which run at the same time: neighboring nodes cost about
    the same, so every worker gets an equal share.  A worker is a process of
    its own: it reads the bounce file named by the environment variable
    VGENERAL_PHI_BOUNCE_NPZ (set here to --bounce-npz) and writes what it
    prints to band_worker<k>_<tag>.log.  The workers are waited for in turn;
    at the first one that failed, the workers of the job that still run are
    stopped and the run aborts with the last lines of its log."""
    env = dict(os.environ,
               VGENERAL_PHI_BOUNCE_NPZ=os.path.abspath(args.bounce_npz))
    n_workers = max(1, args.jobs)
    for (s2_nodes, n_block_lo, n_block_hi, suffix) in jobs:
        s2_sorted = sorted(s2_nodes)
        # worker k gets the nodes k, k + n_workers, k + 2 n_workers, ...
        s2_nodes_of_worker = [s2_sorted[k::n_workers]
                              for k in range(n_workers)]
        workers, worker_logs = [], []
        for k, worker_s2_nodes in enumerate(s2_nodes_of_worker):
            if not worker_s2_nodes:            # fewer nodes than workers
                continue
            log = os.path.join(args.data_dir, f'band_worker{k}_{args.tag}.log')
            log_file = open(log, 'a')
            log_file.write(
                f'\n===== round {round_no}: {len(worker_s2_nodes)} slices '
                f'n={n_block_lo}..{n_block_hi} suffix="{suffix}" =====\n')
            log_file.flush()
            workers.append(subprocess.Popen(
                engine_cmd(args, worker_s2_nodes, n_block_lo, n_block_hi,
                           suffix),
                stdout=log_file, stderr=subprocess.STDOUT, env=env))
            worker_logs.append((log, log_file))
        failed = None
        for worker, (log, log_file) in zip(workers, worker_logs):
            worker.wait()
            log_file.close()
            if worker.returncode != 0 and failed is None:
                failed = (worker.returncode, log)
                # stop the workers of this job that still run
                for other in workers:
                    if other.poll() is None:
                        other.terminate()
        if failed:
            exit_code, log = failed
            log_tail = ''.join(open(log).readlines()[-25:])
            raise RuntimeError(
                f'[ABORT BAND-WORKER] an engine worker failed (exit code '
                f'{exit_code}); the last lines of {log}:\n{log_tail}')


def plan_missing(tables, s2_grid, n_max_target):
    """The engine jobs that complete the rectangle of this round, the waves
    n = 2..n_max_target on every node of s2_grid; tables[s2][n] holds the
    G_partial_trace_n_geq3 that exist.  At a node the missing waves form one block
    n_block_lo..n_block_hi (a later round adds waves above the ones a node
    holds); the nodes that miss the same block form one job
    (s2_nodes, n_block_lo, n_block_hi, suffix)."""
    s2_nodes_of_block = {}
    for s2 in s2_grid:
        waves_present = tables.get(float(s2), {})
        missing_waves = [n for n in range(2, n_max_target + 1)
                         if n not in waves_present]
        if missing_waves:
            # setdefault: the node list of this block, empty at its first node
            n_block = (missing_waves[0], missing_waves[-1])
            s2_nodes_of_block.setdefault(n_block, []).append(float(s2))
    jobs = []
    for (n_block_lo, n_block_hi), s2_nodes in sorted(s2_nodes_of_block.items()):
        # a block that starts at wave 2 is the first slice file of its nodes
        # (no suffix); waves added to a node that has a slice go into a file
        # of their own next to it
        suffix = '' if n_block_lo == 2 else f'_n{n_block_lo}to{n_block_hi}'
        jobs.append((s2_nodes, n_block_lo, n_block_hi, suffix))
    return jobs


# --------------------------------------------------------------------------- #
#  The four watchers on the band of one round                                 #
# --------------------------------------------------------------------------- #
def evaluate_watchers(s2_values, tables, files, band_n, m_min2, R, U_int3_trace,
                      A3, baacke_c, baacke_c_scale, onset_tol, fit_n_start_pin):
    """The four watchers on the rectangle of one round, the waves band_n on
    the s2 nodes s2_values (`files`: its slice files).  Returns
      plateau       S2-PLATEAU (watch_s2_plateau).  With each of the last
                    nodes L2 of the s2 grid taken as cutoff, the band sum
                    sum_n I_n(L2) is fitted by a straight line in
                    1/(L2 + m_min2).  Its slope should lie near baacke_c
                    (Baacke law: sum_n I_n(L2) = const + baacke_c/(L2 +
                    m_min2), for the sum over all waves);
                    plateau['baacke_c_miss'] = |slope - baacke_c| /
                    baacke_c_scale.  A straight line in 1/(L2 + m_min2)
                    through the sum with its high-s2 tail,
                    sum_n [I_n(L2) + T_n(L2)], followed from s2_max to
                    L2 = inf, gives the predicted error of the cutoff,
                    plateau['s2_trunc_err_pred'].
      sector_remainder_bound
                    SECTOR-CUTOFF: an estimate of Int_{s2_max}^inf ds2
                    |G_partial_trace_n_geq3(n, s2)|, summed over n = 0, 1 -- the part
                    that Sigma_dang sets to zero -- from a power law in s2
                    fitted to |G_partial_trace_n_geq3| at the upper nodes
                    (sector_high_s2_remainder_bound).
      fit_n_start_onset
                    N-ONSET (watch_n_onset): the first wave from which
                    |(n+1)^3 I_n(inf)/A3 - 1| <= onset_tol for every higher
                    wave of the band; None if there is none yet.
      fit_n_start   the first wave of the fit window: fit_n_start_pin if it
                    is given (--pin-fit-n-start), else fit_n_start_onset.
      tail_fit      N-TAIL-BOUND: the fit I_n(inf) = a/nu^3 + b/nu^5 + c/nu^7
                    on the fit window [fit_n_start, n_max] (high_n_fit), as
                    dict(a, b, c, subleading_zeta_bound = |b| zeta(5, n_max+2)
                    + |c| zeta(7, n_max+2), leading_zeta_shift = |a - A3|
                    zeta(3, n_max+2)); None while the window holds fewer than
                    N_WINDOW_MIN_WAVES waves."""
    # G_partial_trace_n_geq3_table[j, k] = G_partial_trace_n_geq3(band_n[j], s2_values[k])
    G_partial_trace_n_geq3_table = np.array([[tables[s2][n] for s2 in s2_values]
                                             for n in band_n])
    # I_n(inf) = I_n(s2_max) + T_n(s2_max) of every wave, and the band sums
    # with the last nodes of the s2 grid taken as cutoff, without and with
    # the high-s2 tail (stage 3 computes them again on the final band)
    s2_cutoff_candidates, band_sum_to_cutoff, band_sum_with_high_s2_tail, per_wave_at_s2_max = band_candidate_sums(
        s2_values, G_partial_trace_n_geq3_table, band_n, m_min2, R, U_int3_trace)
    I_n_inf = per_wave_at_s2_max['I_n_inf']
    plateau = watch_s2_plateau(s2_cutoff_candidates, band_sum_with_high_s2_tail, band_sum_to_cutoff,
                               baacke_c, baacke_c_scale, m_min2)
    sector_remainder_bound = sum(
        sector_high_s2_remainder_bound(s2_values, G_partial_trace_n_geq3)[0]
        for G_partial_trace_n_geq3 in G_partial_trace_n0_n1_geq3_on_band_grid(files, s2_values))
    fit_n_start_onset = watch_n_onset(band_n, I_n_inf, A3, onset_tol)
    fit_n_start = fit_n_start_pin if fit_n_start_pin is not None else fit_n_start_onset
    tail_fit = None
    if fit_n_start is not None and band_n[-1] - fit_n_start + 1 >= N_WINDOW_MIN_WAVES:
        fit_a, fit_b, fit_c, _Zcal, subleading_zeta_bound = high_n_fit(
            band_n, I_n_inf, fit_n_start, int(band_n[-1]))
        tail_fit = dict(a=fit_a, b=fit_b, c=fit_c,
                        subleading_zeta_bound=subleading_zeta_bound,
                        leading_zeta_shift=leading_zeta_shift(
                            fit_a, A3, int(band_n[-1])))
    return plateau, sector_remainder_bound, fit_n_start_onset, fit_n_start, tail_fit


def G_partial_trace_n0_n1_geq3_on_band_grid(files, s2_values):
    """G_partial_trace_n_geq3(n, s2) of the two dangerous partial waves n = 0 and
    n = 1 on the s2 nodes s2_values, as [array of n = 0, array of n = 1].  The
    engine workers store them in the first slice file of every node (keys
    G_partial_trace_n0_geq3, G_partial_trace_n1_geq3)."""
    G_partial_trace_n0_n1_geq3_by_s2 = {}
    for slice_file in files:
        with np.load(slice_file) as slice_npz:
            if 'G_partial_trace_n0_geq3' in slice_npz.files:
                G_partial_trace_n0_n1_geq3_by_s2[float(slice_npz['s2'])] = (
                    float(slice_npz['G_partial_trace_n0_geq3']),
                    float(slice_npz['G_partial_trace_n1_geq3']))
    return [np.array([G_partial_trace_n0_n1_geq3_by_s2[s2][n] for s2 in s2_values]) for n in (0, 1)]


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description='vgeneral_phi_v2 stage 1: the band G_partial_trace_n_geq3(n, s2) of '
                    'the partial waves n = 2..n_max on the s2 grid up to '
                    's2_max; the watchers find the cutoffs s2_max, n_max '
                    'and the fit-window start fit_n_start')
    add_standard_cli(ap)
    ap.add_argument('--eps-s2', type=float, default=1e-2,
                    help='S2-PLATEAU target: predicted remaining s2-truncation '
                         'error in lnD_ren (default 1e-2)')
    ap.add_argument('--eps-n', type=float, default=1e-2,
                    help='N-TAIL-BOUND target: upper limit of |b| zeta5 + '
                         '|c| zeta7 and of |a - A3| zeta3 in the high-n '
                         'tail, zeta_k = zeta(k, n_max+2) (default 1e-2)')
    ap.add_argument('--onset-tol', type=float, default=0.2,
                    help='N-ONSET: fit_n_start is the first wave from which on '
                         'every wave has |(n+1)^3 I_n(inf)/A3 - 1| <= onset_tol '
                         '(default 0.2)')
    ap.add_argument('--a3-tol', type=float, default=0.10,
                    help='N-ASYMPTOTE: max |fitted a / A3 - 1| of the fit '
                         'window, the tolerance the stage-4 guard re-verifies '
                         '(default 0.10)')
    ap.add_argument('--jobs', type=int,
                    default=int(os.environ.get('BAND_JOBS', '2')),
                    help='parallel engine workers (default $BAND_JOBS or 2)')
    ap.add_argument('--max-rounds', type=int, default=40,
                    help='the largest number of rounds: the stage aborts '
                         'when the watchers have not passed by then '
                         '(default 40)')
    ap.add_argument('--pin-n-max', type=int, default=None,
                    help='fix n_max, to repeat a stored run: the watchers '
                         'report but do not extend the band (requires '
                         '--pin-s2-max; the guards of the later stages '
                         'still test)')
    ap.add_argument('--pin-s2-max', type=float, default=None,
                    help='fix s2_max to the first node of the s2 grid >= this '
                         'value, to repeat a stored run (requires --pin-n-max)')
    ap.add_argument('--pin-fit-n-start', type=int, default=None,
                    help='fix fit_n_start, to repeat a stored run, with or '
                         'without --pin-n-max and --pin-s2-max (default: the '
                         'wave found by the watcher N-ONSET)')
    args = parse_standard_cli(ap)
    pinned = (args.pin_n_max is not None) or (args.pin_s2_max is not None)
    if pinned and (args.pin_n_max is None or args.pin_s2_max is None):
        ap.error('--pin-n-max and --pin-s2-max must be given together')

    background = load_background(args.bounce_npz)
    R, U_int3_trace, m_min2 = (background['R'], background['U_int3_trace'],
                            background['m_min2'])
    # ---- what the watchers compare the band with: the two moments of
    # tr[U_int^3] along this bounce,
    #     A3       =  (1/16) Int_0^inf dr r^5 tr[U_int^3] ,
    #     baacke_c = -(1/48) Int_0^inf dr r^3 tr[U_int^3] ,
    # each with the same integral of |tr[U_int^3]| (A3_scale,
    # baacke_c_scale).  For n -> inf, I_n(inf) -> A3/(n+1)^3.  For a large
    # cutoff L2 of the s2 integrals,
    #     sum_n I_n(L2) = const + baacke_c/(L2 + m_min2)       (Baacke law),
    # the Born order 3 in U_int summed over all waves.  The bubble wall
    # radius r_w enters the lower end of the s2 grid (through 1/r_w^2) and
    # the waves of round 1.
    moments = analytic_moments(R, U_int3_trace)
    A3, A3_scale = moments['A3'], moments['A3_scale']
    baacke_c, baacke_c_scale = moments['baacke_c'], moments['baacke_c_scale']
    r_w = wall_radius(R, background['phi_b'])
    # a vanishing tr[U_int^3] or a cancelled moment stops the run here, with
    # or without pins.  U_int_scale = (1/16) Int_0^inf dr r^5 ||U_int||^3
    U_int_norm3 = np.sum(background['U_int_matrix']**2, axis=(1, 2))**1.5    # ||U_int(r)||^3
    U_int_scale = np.trapezoid(R**5 * U_int_norm3, R) / 16.0
    if A3_scale <= MOMENT_REL_TOL * U_int_scale:
        raise RuntimeError(
            f"[ABORT TR-U-INT3] tr[U_int^3] vanishes along this bounce: "
            f"A3_scale = (1/16) Int dr r^5 |tr[U_int^3]| = {A3_scale:.3g} is "
            f"at most MOMENT_REL_TOL = {MOMENT_REL_TOL:g} of the same integral "
            f"with ||U_int||^3, {U_int_scale:.6g} (for N = 2: tr U_int = 0 "
            f"along the bounce).  A3, baacke_c and the high-s2 tail T_n rest "
            f"on tr[U_int^3], so the cutoffs and the two analytical tails "
            f"cannot be found for this bounce (the pins do not avoid this "
            f"abort).")
    if abs(A3) <= MOMENT_REL_TOL * A3_scale:
        raise RuntimeError(
            f"[ABORT MOMENT-A3] A3 = (1/16) Int dr r^5 tr[U_int^3] = {A3:+.6g} "
            f"is at most MOMENT_REL_TOL = {MOMENT_REL_TOL:g} of the same "
            f"integral with |tr[U_int^3]|, {A3_scale:.6g}: tr[U_int^3] "
            f"changes sign along the bounce and the integral cancels.  "
            f"The watchers N-ONSET and N-TAIL-BOUND and guard N-ASYMPTOTE "
            f"compare with A3, so n_max and the fit window cannot be found "
            f"for this bounce (the pins do not avoid this abort).")
    if abs(baacke_c) <= MOMENT_REL_TOL * baacke_c_scale:
        raise RuntimeError(
            f"[ABORT MOMENT-BAACKE-C] baacke_c = -(1/48) Int dr r^3 "
            f"tr[U_int^3] = {baacke_c:+.6g} is at most MOMENT_REL_TOL = "
            f"{MOMENT_REL_TOL:g} of the same integral with |tr[U_int^3]|, "
            f"{baacke_c_scale:.6g}: tr[U_int^3] changes sign along the "
            f"bounce and the integral cancels.  Watcher S2-PLATEAU and guard "
            f"S2-BAACKE compare the band sum with baacke_c/(s2_max + m_min2), "
            f"so s2_max cannot be found for this bounce (the pins do not "
            f"avoid this abort).")
    print(f"[MOMENTS] A3={A3:+.6g} ({abs(A3)/A3_scale:.3f} of the same "
          f"integral with |tr[U_int^3]|)  baacke_c={baacke_c:+.6g} "
          f"({abs(baacke_c)/baacke_c_scale:.3f})  "
          f"m_min2={m_min2:.6g}  r_w={r_w:.4f}", flush=True)

    # ---- the rectangle of round 1: the first estimate, or the pinned
    # rectangle, which is not extended
    if pinned:
        s2_target, n_max_target = args.pin_s2_max, args.pin_n_max
        print(f"[PIN] rectangle fixed: n_max={n_max_target}, s2_max = the "
              f"first node of the s2 grid >= {s2_target:g} (the watchers "
              f"report, the guards of the later stages test)", flush=True)
    else:
        s2_target, n_max_target = cutoff_first_estimate(baacke_c, m_min2, r_w)
        print(f"[FIRST-ESTIMATE] s2_first = m_min2 + |baacke_c|/{START_ENVELOPE:g} "
              f"= {s2_target:g}, n_first = {n_max_target} (the watchers "
              f"extend from here)", flush=True)
    t_start = time.time()

    # remove the unfinished temporary files (names starting with a dot) that a
    # killed worker may have left while writing a slice (they are never read
    # as slices, but they must not pile up)
    for stale in glob.glob(os.path.join(
            args.data_dir, f'.residual_band_{args.tag}_s2*.tmp*.npz')):
        os.remove(stale)
        print(f'[BAND-DRIVER] removed stale worker temp '
              f'{os.path.basename(stale)}', flush=True)

    # what a slice of this tag must carry to be read: the fingerprint of this
    # bounce file, this potential and the LSODA tolerances of the engine
    # (read_band_tables aborts on any other slice; ** hands the four entries
    # to it as named arguments)
    expected_slice_stamps = dict(
        expect_bounce_fingerprint=bounce_fingerprint(args.bounce_npz),
        expect_tol=(LSODA_RTOL, LSODA_ATOL),
        params=background['params'], fields=background['fields'])
    # ---- the rounds: complete the rectangle, evaluate the watchers on it,
    # extend the directions that have not passed
    for round_no in range(1, args.max_rounds + 1):
        s2_grid = band_s2_grid(s2_target, m_min2, r_w)
        # the slices on disk up to the last node of this grid: their nodes
        # s2_values, tables[s2][n] = G_partial_trace_n_geq3(n, s2) and their files
        # (s2_cap: slices above that node, left by an earlier run with a
        # larger s2_max, are not read)
        s2_values, tables, files = read_band_tables(
            args.data_dir, args.tag, s2_cap=s2_grid[-1], **expected_slice_stamps)
        jobs = plan_missing(tables, s2_grid, n_max_target)
        n_missing_points = sum(len(s2_nodes) * (n_block_hi - n_block_lo + 1)
                               for s2_nodes, n_block_lo, n_block_hi, _suffix in jobs)
        print(f"[ROUND {round_no}] target: {len(s2_grid)} slices to s2={s2_grid[-1]:g}, "
              f"waves 2..{n_max_target}  ({n_missing_points} missing wave-points)", flush=True)
        if jobs:
            run_jobs(args, jobs, round_no)
            s2_values, tables, files = read_band_tables(
                args.data_dir, args.tag, s2_cap=s2_grid[-1], **expected_slice_stamps)
        # every slice must now hold every wave of the rectangle
        band_n = np.arange(2, n_max_target + 1)
        for s2 in s2_values:
            missing = [n for n in band_n if n not in tables[s2]]
            if missing:
                raise RuntimeError(
                    f'[ABORT BAND-DRIVER] the slice s2={s2:g} still lacks the '
                    f'waves {missing[:6]}... after the round: an engine '
                    f'worker did not write them, or the slice is no node of '
                    f'this s2 grid (a slice of another grid in the same data '
                    f'folder).')

        (plateau, sector_remainder_bound, fit_n_start_onset, fit_n_start,
         tail_fit) = evaluate_watchers(
            s2_values, tables, files, band_n, m_min2, R, U_int3_trace,
            A3, baacke_c, baacke_c_scale, args.onset_tol, args.pin_fit_n_start)
        print(f"[WATCH S2-PLATEAU] s2_trunc_err_pred = completed_sum_drift x envelope = "
              f"{plateau['completed_sum_drift']:.2e} x {plateau['baacke_envelope']:.3f} = "
              f"{plateau['s2_trunc_err_pred']:.2e} (target {args.eps_s2:g}); "
              f"Baacke-law miss |baacke_c_measured - baacke_c| / baacke_c_scale = "
              f"{plateau['baacke_c_miss']:.3f} (limit {BAACKE_MISS_TOL:g})", flush=True)
        print(f"[WATCH SECTOR-CUTOFF] part of the n = 0, 1 partial traces above s2_max "
              f"{sector_remainder_bound:.2e} (limit {SECTOR_REMAINDER_TOL:g})",
              flush=True)
        if fit_n_start_onset is None:
            print(f"[WATCH N-ONSET] no wave yet from which on every wave has "
                  f"|(n+1)^3 I_n(inf)/A3 - 1| <= {args.onset_tol:g} (highest "
                  f"wave n = {n_max_target})", flush=True)
        else:
            print(f"[WATCH N-ONSET] onset = {fit_n_start_onset} (fit window "
                  f"[{fit_n_start},{n_max_target}])", flush=True)
        if tail_fit:
            print(f"[WATCH N-TAIL-BOUND] |b|zeta5+|c|zeta7 = "
                  f"{tail_fit['subleading_zeta_bound']:.2e}, |a-A3|zeta3 = "
                  f"{tail_fit['leading_zeta_shift']:.2e} "
                  f"(target {args.eps_n:g} each); fitted a/A3-1 = "
                  f"{tail_fit['a']/A3-1.0:+.4f}", flush=True)

        # the s2 direction has passed when the predicted error of the cutoff
        # is inside eps_s2, the band sum follows the Baacke law and the part
        # of the n = 0, 1 partial traces above s2_max is inside SECTOR_REMAINDER_TOL.
        # Stage 3 tests the first two again (guard S2-BAACKE); stage 7 tests
        # the third on the s2 grids of stages 2a, 2b (guard SECTOR-CUTOFF),
        # where the estimate differs a little from the one made here.
        s2_ok = (plateau['s2_trunc_err_pred'] <= args.eps_s2 and baacke_law_holds(plateau)
                 and sector_remainder_bound <= SECTOR_REMAINDER_TOL)
        # the n direction has passed when the two parts of Zcal that rest on
        # the fit are inside eps_n and the fit coefficient a agrees with A3
        # within a3_tol (stage 4 tests them again: guards N-TAIL-BOUND and
        # N-ASYMPTOTE)
        n_ok = (tail_fit is not None
                and tail_fit['subleading_zeta_bound'] <= args.eps_n
                and tail_fit['leading_zeta_shift'] <= args.eps_n
                and abs(tail_fit['a'] / A3 - 1.0) <= args.a3_tol)
        # a pinned rectangle is taken as it is after its one round
        if pinned or (s2_ok and n_ok):
            break
        # extend what has not passed.  s2: by the factor 1.25 (the grid then
        # ends at the first node above).  n: when the b and c terms of the
        # present fit, |b| zeta5 + |c| zeta7, are above eps_n, to the n_max
        # at which they fall to eps_n (watch_n_max_needed; it lies above the
        # present n_max); in every other case (no fit window yet; the test
        # of |a - A3| zeta3 or of a/A3, or the Baacke law, has failed) by
        # 25 %.  A band sum off the Baacke law extends both directions: the
        # law holds for the sum over all waves up to about
        # r_w sqrt(s2_max + m_min2), so the band may hold too few waves, or
        # s2_max may still be too low
        if not s2_ok:
            s2_target = 1.25 * s2_values[-1]
        if not n_ok or not baacke_law_holds(plateau):
            if tail_fit and tail_fit['subleading_zeta_bound'] > args.eps_n:
                n_max_target = watch_n_max_needed(
                    tail_fit['b'], tail_fit['c'], args.eps_n)
            else:
                n_max_target = int(np.ceil(1.25 * n_max_target))
    else:       # the else of a for loop: no round ended with a break
        raise RuntimeError(f'[ABORT BAND-DRIVER] the watchers have not passed '
                           f'after {args.max_rounds} rounds (--max-rounds).')

    # only a pinned rectangle can arrive here without a fit window
    if tail_fit is None:
        raise RuntimeError(
            f'[ABORT BAND-DRIVER] the pinned rectangle holds no fit window: '
            f'[fit_n_start, n_max] = [{fit_n_start}, {n_max_target}] must hold at '
            f'least {N_WINDOW_MIN_WAVES} waves (fit_n_start = None: no wave agrees '
            f'with A3 within --onset-tol yet) -- raise --pin-n-max or give '
            f'a lower --pin-fit-n-start.')
    # ---- the outputs.  The manifest lists the slice files of the last round:
    # the later stages read no other slice of this tag (slices above s2_max,
    # left by an earlier run, stay on disk unread)
    paths = stage_paths(args.data_dir, args.tag)
    manifest = os.path.join(args.data_dir, f'band_manifest_{args.tag}.json')
    with open(manifest, 'w') as manifest_file:
        json.dump({'slices': sorted(os.path.basename(f)
                                    for f in files)}, manifest_file, indent=1)
    atomic_savez(paths['band_cutoffs'],
                 n_max=int(band_n[-1]), s2_max=float(s2_values[-1]),
                 s2_min=float(s2_values[0]),
                 fit_n_start=int(fit_n_start),
                 A3=A3, baacke_c=baacke_c, baacke_c_scale=baacke_c_scale,
                 eps_s2=args.eps_s2, eps_n=args.eps_n, a3_tol=args.a3_tol,
                 **provenance_stamp(args.bounce_npz, background['m2'],
                                    background['params'], background['fields']))
    print(f"[BAND-DRIVER] done after {round_no} round(s), "
          f"{time.time()-t_start:.0f}s: n_max={band_n[-1]}  s2_max={s2_values[-1]:g}  "
          f"fit_n_start..n_max=[{fit_n_start},{band_n[-1]}]")
    print(f"[OK] wrote {paths['band_cutoffs']} and {manifest}")


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as guard:
        # a guard stopped the stage ([ABORT <NAME>] ...): print its message
        # alone, without the list of Python calls that led to it
        if not str(guard).startswith('[ABORT'):
            raise                      # not a guard: keep the traceback
        raise SystemExit(str(guard))
